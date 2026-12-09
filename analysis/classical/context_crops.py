"""Context experiment: does the area around a box help to tell real from reflected?

Task: nature only (0 = real, 1 = reflected), on the v1 and v2 splits, using the
ground-truth boxes. Three crops of every box:
  tight  : the box itself
  x1.5   : the box enlarged 1.5 times around its centre
  x2     : the box enlarged 2 times around its centre
Enlarged boxes are clipped at the image border.

Two feature types, each followed by the same linear SVM (C chosen on val only):
  hog    : grey crop resized to 64 x 64, HOG (9 orientations, 8 x 8 cells, 2 x 2 blocks)
  resnet : RGB crop resized to 224 x 224, ImageNet-pretrained ResNet-18, 512-d
           pooled features (needs torch + torchvision; GPU recommended)

Features do not depend on the split, so they are computed once for all boxes and
cached; v1 and v2 then only differ in which rows are train / val / test.

Outputs (results/classical/):
  context_<split>.json   all numbers, one entry per (features, crop)
  context_tables.md      the 3-row tables, one per split and feature type

Usage (from the repository root):
  python analysis/classical/context_crops.py --features hog
  python analysis/classical/context_crops.py --features hog resnet --device cuda
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCALES = [("tight", 1.0), ("x1.5", 1.5), ("x2", 2.0)]
C_GRID = [0.01, 0.1, 1, 10]
HOG_SIZE = 64
CNN_SIZE = 224


# ---------------------------------------------------------------- HOG features
# Prefer the baseline's HOG function so both experiments use identical code.
def _local_hog(grey64):
    from skimage.feature import hog
    return hog(grey64, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


_baseline_hog = None
HOG_SOURCE = "local copy in context_crops.py"
try:
    sys.path.insert(0, os.path.join(ROOT, "baselines", "hog_svm"))
    from hog_svm import hog_descriptor as _cand  # noqa: E402
    _probe = np.random.default_rng(0).random((HOG_SIZE, HOG_SIZE)).astype(np.float32)
    if np.asarray(_cand(_probe)).ravel().shape == _local_hog(_probe).shape:
        _baseline_hog = _cand
        HOG_SOURCE = "baselines/hog_svm/hog_svm.py"
except Exception:  # baseline file not there yet, or a different interface
    pass


def hog_features(grey64):
    if _baseline_hog is not None:
        return np.asarray(_baseline_hog(grey64), dtype=np.float32).ravel()
    return _local_hog(grey64)


# ---------------------------------------------------------------- data
def load_boxes(rodd):
    """All boxes of the clean images: merged train + val files, exact repeats dropped,
    excluded images skipped (same rules as data_prep/scripts/02_merge.py)."""
    excluded = set()
    with open(os.path.join(ROOT, "data_prep", "splits", "excluded_images.csv"), newline="") as f:
        for r in csv.DictReader(f):
            excluded.add(r["file_name"])
    per_image = {}
    for name in ["instances_train2017.json", "instances_val2017.json"]:
        coco = json.load(open(os.path.join(rodd, "annotations", name), encoding="utf-8"))
        imgs = {im["id"]: im for im in coco["images"]}
        for a in coco["annotations"]:
            im = imgs[a["image_id"]]
            fn = im["file_name"]
            if fn in excluded:
                continue
            d = per_image.setdefault(fn, {"size": (im["width"], im["height"]), "boxes": set()})
            d["boxes"].add((int(a["category_id"]), tuple(float(v) for v in a["bbox"])))
    return {fn: {"size": d["size"], "boxes": sorted(d["boxes"])} for fn, d in sorted(per_image.items())}


def read_split(name):
    with open(os.path.join(ROOT, "data_prep", "splits", name, "split.csv"), newline="") as f:
        return {r["file_name"]: r["split"] for r in csv.DictReader(f)}


def enlarged_box(bbox, scale, W, H):
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    nw, nh = w * scale, h * scale
    # same rule as baselines/hog_svm: clip to the border, floor the start, ceil the end
    x0 = int(math.floor(max(0.0, cx - nw / 2)))
    y0 = int(math.floor(max(0.0, cy - nh / 2)))
    x1 = int(math.ceil(min(float(W), cx + nw / 2)))
    y1 = int(math.ceil(min(float(H), cy + nh / 2)))
    if x1 <= x0:
        x1 = min(W, x0 + 1)
    if y1 <= y0:
        y1 = min(H, y0 + 1)
    return x0, y0, x1, y1


def open_image(path, ann_size):
    """Open an image so that its pixel grid matches the annotation size.
    Phone photos may carry an EXIF rotation; turn it only if that makes the size match."""
    img = Image.open(path)
    rotated = False
    if img.size != tuple(ann_size):
        t = ImageOps.exif_transpose(img)
        if t.size == tuple(ann_size):
            img, rotated = t, True
    return img.convert("RGB"), rotated


def process_image(job):
    """Worker: one image -> HOG vectors and (optionally) 224x224 RGB crops for every box and scale."""
    path, ann_size, boxes, want_hog, want_cnn = job
    img, rotated = open_image(path, ann_size)
    W, H = img.size
    size_ok = (W, H) == tuple(ann_size)
    grey = img.convert("L")
    hogs, crops = [], []
    for _, bbox in boxes:
        for _, s in SCALES:
            b = enlarged_box(bbox, s, W, H)
            if want_hog:
                g = np.asarray(grey.crop(b).resize((HOG_SIZE, HOG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
                hogs.append(hog_features(g))
            if want_cnn:
                crops.append(np.asarray(img.crop(b).resize((CNN_SIZE, CNN_SIZE), Image.BILINEAR), dtype=np.uint8))
    return hogs, crops, rotated, size_ok


# ---------------------------------------------------------------- ResNet-18
class ResNetFeatures:
    def __init__(self, device, pretrained=True):
        import torch
        import torchvision
        self.torch = torch
        if device == "cuda" and not torch.cuda.is_available():
            print("WARNING: no GPU found, ResNet-18 runs on the CPU (slow)")
            device = "cpu"
        self.device = device
        print("ResNet-18 on", device)
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, crops_uint8):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.stack(crops_uint8)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div(255.0)
            x = (x - self.mean) / self.std
            return self.net(x).float().cpu().numpy()


# ---------------------------------------------------------------- feature extraction (cached)
def extract(rodd, data, feature_types, cache_dir, device, workers, batch, pretrained=True):
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "boxes.npz")
    todo = [ft for ft in feature_types if not os.path.exists(os.path.join(cache_dir, f"{ft}.npy"))]
    files = list(data)
    file_idx, labels = [], []
    for i, fn in enumerate(files):
        for cid, _ in data[fn]["boxes"]:
            file_idx.append(i)
            labels.append(cid)
    file_idx, labels = np.array(file_idx), np.array(labels)
    np.savez(meta_path, files=np.array(files), file_idx=file_idx, labels=labels)
    if not todo:
        print("features found in cache:", cache_dir)
        return files, file_idx, labels, {ft: np.load(os.path.join(cache_dir, f"{ft}.npy")) for ft in feature_types}

    want_hog, want_cnn = "hog" in todo, "resnet" in todo
    cnn = ResNetFeatures(device, pretrained) if want_cnn else None
    n_box = len(labels)
    hog_out = [None] * len(SCALES)
    cnn_out = [[] for _ in SCALES]
    hog_rows = [[] for _ in SCALES]
    pending = []  # (scale index, crop)
    rotated_n = mismatch_n = 0

    def flush():
        if not pending:
            return
        for k in range(0, len(pending), batch):
            part = pending[k:k + batch]
            f = cnn([c for _, c in part])
            for (si, _), row in zip(part, f):
                cnn_out[si].append(row)
        pending.clear()

    jobs = [(os.path.join(rodd, "images", fn), data[fn]["size"], data[fn]["boxes"], want_hog, want_cnn) for fn in files]
    t0 = time.time()
    with Pool(workers) as pool:
        for n, (hogs, crops, rotated, size_ok) in enumerate(pool.imap(process_image, jobs, chunksize=4), 1):
            rotated_n += rotated
            mismatch_n += not size_ok
            for j, h in enumerate(hogs):
                hog_rows[j % len(SCALES)].append(h)
            for j, c in enumerate(crops):
                pending.append((j % len(SCALES), c))
            if want_cnn and len(pending) >= 4 * batch:
                flush()
            if n % 500 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
    if want_cnn:
        flush()
    print(f"images turned by EXIF to match annotations: {rotated_n}; size still different: {mismatch_n}")

    if want_hog:
        arr = np.stack([np.stack(r) for r in hog_rows], axis=0)  # (3, n_box, d)
        assert arr.shape[1] == n_box
        np.save(os.path.join(cache_dir, "hog.npy"), arr)
    if want_cnn:
        arr = np.stack([np.stack(r) for r in cnn_out], axis=0)
        assert arr.shape[1] == n_box
        np.save(os.path.join(cache_dir, "resnet.npy"), arr)
    with open(os.path.join(cache_dir, "extract_log.json"), "w") as f:
        json.dump({"images": len(files), "boxes": int(n_box), "exif_rotated": int(rotated_n),
                   "size_mismatch": int(mismatch_n), "seconds": round(time.time() - t0)}, f, indent=2)
    return files, file_idx, labels, {ft: np.load(os.path.join(cache_dir, f"{ft}.npy")) for ft in feature_types}


# ---------------------------------------------------------------- classifier and scores
def scores(y, p):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    out = {"accuracy": float(accuracy_score(y, p)),
           "macro_f1": float(f1_score(y, p, labels=[0, 1], average="macro", zero_division=0))}
    for k, name in enumerate(["real", "reflected"]):
        out[name] = {"precision": float(pr[k]), "recall": float(rc[k]), "f1": float(f1[k]), "support": int(sup[k])}
    return out


def fit_and_score(X, y, split, select_on):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    val_scores = {}
    best = None
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(), LinearSVC(C=C, dual=False, max_iter=5000, random_state=0))
        clf.fit(X[tr], y[tr])
        s = scores(y[va], clf.predict(X[va]))[select_on]
        val_scores[str(C)] = s
        if best is None or s > best[0]:
            best = (s, C)
    C = best[1]
    clf = make_pipeline(StandardScaler(), LinearSVC(C=C, dual=False, max_iter=5000, random_state=0))
    clf.fit(X[tr], y[tr])  # refit on train only; val stays for selection
    return {"C": C, "val_" + select_on + "_per_C": val_scores,
            "val": scores(y[va], clf.predict(X[va])), "test": scores(y[te], clf.predict(X[te]))}


def table(rows, ft, split_name):
    lines = [f"### {split_name}, {ft} features, test set", "",
             "| Crop | C | Accuracy | Macro F1 | F1 real | F1 reflected |", "|---|---|---|---|---|---|"]
    for crop, r in rows:
        t = r["test"]
        lines.append(f"| {crop} | {r['C']} | {t['accuracy']:.3f} | {t['macro_f1']:.3f} | "
                     f"{t['real']['f1']:.3f} | {t['reflected']['f1']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rodd", default=os.path.join(ROOT, "RODD"))
    ap.add_argument("--splits", nargs="+", default=["v1", "v2"])
    ap.add_argument("--features", nargs="+", default=["hog"], choices=["hog", "resnet"])
    ap.add_argument("--cache", default=os.path.join(ROOT, "data_prep", "cache", "context_crops"),
                    help="feature cache (git-ignored folder)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "classical"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--select-on", default="macro_f1", choices=["macro_f1", "accuracy"],
                    help="validation score used to choose C")
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)  # offline smoke test only
    args = ap.parse_args()

    print("HOG code from:", HOG_SOURCE)
    data = load_boxes(args.rodd)
    files, file_idx, labels, feats = extract(args.rodd, data, args.features, args.cache,
                                             args.device, args.workers, args.batch,
                                             not args.no_pretrained)
    nature = labels // 10
    os.makedirs(args.out, exist_ok=True)
    md = ["# Context experiment: real vs reflected from the tight box and enlarged boxes", "",
          f"Generated by analysis/classical/context_crops.py. C chosen from {C_GRID} on val ({args.select_on}).", ""]

    for sp in args.splits:
        smap = read_split(sp)
        split = np.array([smap.get(files[i], "none") for i in file_idx])
        keep = split != "none"
        y, s = nature[keep], split[keep]
        counts = {k: dict(Counter(int(v) for v in y[s == k])) for k in ["train", "val", "test"]}
        majority = int(Counter(y[s == "train"].tolist()).most_common(1)[0][0])
        res = {"split": sp, "task": "nature (0 real, 1 reflected)", "hog_source": HOG_SOURCE,
               "boxes_per_split_and_nature": counts,
               "majority_guess": {"class": majority, "test": scores(y[s == "test"], np.full((s == "test").sum(), majority))},
               "results": {}}
        print(f"\n== {sp}: boxes per split and nature {counts}")
        for ft in args.features:
            for si, (crop, _) in enumerate(SCALES):
                t0 = time.time()
                r = fit_and_score(feats[ft][si][keep], y, s, args.select_on)
                res["results"][f"{ft}/{crop}"] = r
                print(f"  {ft:6s} {crop:5s} C={r['C']:<5} test acc {r['test']['accuracy']:.3f} "
                      f"macro F1 {r['test']['macro_f1']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        path = os.path.join(args.out, f"context_{sp}.json")
        if os.path.exists(path):  # keep results of feature types not run this time
            old = json.load(open(path))
            for k, v in old.get("results", {}).items():
                res["results"].setdefault(k, v)
        json.dump(res, open(path, "w"), indent=2)
        print("wrote", path)
        for ft in ["hog", "resnet"]:
            rows = [(crop, res["results"][f"{ft}/{crop}"]) for crop, _ in SCALES if f"{ft}/{crop}" in res["results"]]
            if rows:
                md += [table(rows, ft, sp), ""]
        mg = res["majority_guess"]["test"]
        md += [f"Majority guess on {sp} test: accuracy {mg['accuracy']:.3f}, macro F1 {mg['macro_f1']:.3f}", ""]

    with open(os.path.join(args.out, "context_tables.md"), "w") as f:
        f.write("\n".join(md))
    print("wrote", os.path.join(args.out, "context_tables.md"))


if __name__ == "__main__":
    main()
