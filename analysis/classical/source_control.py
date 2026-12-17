"""Source-controlled test: do the real/reflected classifiers look at the object, or at the photo?

In RODD the photo source almost decides the answer: phone photos (IMG_YYYYMMDD_HHMMSS) hold the
reflected objects, web images hold only real ones. The only phone photos with real objects are the
mixed photos of sess_00 (v2 val) and sess_01 (v2 train), where a real object and its reflection are
in the same picture. On those photos the source is the same for both answers, so a classifier that
reads the source can no longer be right for both.

Part 1 (file-name rule): predict "reflected" for phone photos and "real" for web images, from the
  file name alone, on the v1 and v2 test boxes and on the mixed photos.
Part 2 (hidden object, ResNet): the shortcut test of shortcut.py with ResNet-18 features instead of
  HOG: boxes painted grey, whole image resized to 224 x 224 RGB, ImageNet-pretrained ResNet-18,
  512-d features, linear SVM. Same images (one nature per image), C chosen on val, test once.
Part 3 (mixed photos): box classifiers of context_crops.py (HOG and ResNet-18, tight and x2 crops)
  trained on v2 train. C is chosen on the v2 val boxes outside the mixed photos, then the classifiers
  are scored once on v2 test and on the 1,116 mixed photos of v2 val (sess_00). A second version
  weights the training boxes so that the three (source, nature) groups count equally, which gives
  the 289 phone real boxes of sess_01 the same weight as the rest.

Features are cached in data_prep/cache/source_control/ (git-ignored).
Output: results/classical/source_control.json and source_control.md.

Run from the repository root (a GPU is optional; CPU takes about an hour):
  python analysis/classical/source_control.py --device cpu
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import context_crops as cc  # noqa: E402

C_GRID = [0.01, 0.1, 1, 10]
CROPS = [("tight", 0), ("x2", 2)]  # index into context_crops.SCALES
PHONE = re.compile(r"IMG_\d{8}_\d{6}")


def source_of(fn):
    return "phone" if PHONE.search(fn) else "web"


# ---------------------------------------------------------------- classifier
def fit(X, y, w=None, C=1.0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    clf = make_pipeline(StandardScaler(), LinearSVC(C=C, dual=False, max_iter=5000, random_state=0))
    clf.fit(X, y, linearsvc__sample_weight=w)
    return clf


def select_and_fit(Xtr, ytr, Xva, yva, wtr=None):
    from sklearn.metrics import f1_score
    best = None
    per_c = {}
    for C in C_GRID:
        clf = fit(Xtr, ytr, wtr, C)
        s = float(f1_score(yva, clf.predict(Xva), average="macro", labels=[0, 1], zero_division=0))
        per_c[str(C)] = s
        if best is None or s > best[0]:
            best = (s, C, clf)
    return best[2], best[1], per_c


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": int(len(y)), "n_real": int((y == 0).sum()), "n_reflected": int((y == 1).sum()),
           "accuracy": float((y == p).mean()) if len(y) else None}
    for k, name in ((0, "real"), (1, "reflected")):
        m = y == k
        out[f"recall_{name}"] = float((p[m] == k).mean()) if m.any() else None
    return out


# ---------------------------------------------------------------- part 2: hidden object, ResNet
def masked_rgb(job):
    path, size, boxes = job
    img, _ = cc.open_image(path, size)
    d = ImageDraw.Draw(img)
    for _, (x, y, w, h) in boxes:
        d.rectangle([x, y, x + w, y + h], fill=(128, 128, 128))
    return np.asarray(img.resize((cc.CNN_SIZE, cc.CNN_SIZE), Image.BILINEAR), dtype=np.uint8)


def hidden_features(rodd, data, files, cache_dir, device, workers, batch):
    path = os.path.join(cache_dir, "hidden_resnet.npz")
    if os.path.exists(path):
        z = np.load(path)
        if z["files"].tolist() == files:
            return z["feats"]
    net = cc.ResNetFeatures(device)
    jobs = [(os.path.join(rodd, "images", fn), data[fn]["size"], data[fn]["boxes"]) for fn in files]
    feats, pending, t0 = [], [], time.time()
    with Pool(workers) as pool:
        for n, a in enumerate(pool.imap(masked_rgb, jobs, chunksize=4), 1):
            pending.append(a)
            if len(pending) == batch:
                feats.append(net(pending))
                pending = []
            if n % 1000 == 0:
                print(f"  hidden: {n}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
    if pending:
        feats.append(net(pending))
    feats = np.concatenate(feats)
    np.savez(path, files=np.array(files), feats=feats)
    return feats


def part_hidden(rodd, data, cache_dir, device, workers, batch):
    single = {}
    for fn, d in data.items():
        nat = {cid // 10 for cid, _ in d["boxes"]}
        if len(nat) == 1:
            single[fn] = nat.pop()
    files = sorted(single)
    X = hidden_features(rodd, data, files, cache_dir, device, workers, batch)
    y = np.array([single[f] for f in files])
    src = np.array([source_of(f) for f in files])
    out = {}
    for sp in ("v1", "v2"):
        smap = cc.read_split(sp)
        s = np.array([smap.get(f, "none") for f in files])
        tr, va, te = s == "train", s == "val", s == "test"
        clf, C, per_c = select_and_fit(X[tr], y[tr], X[va], y[va])
        p = clf.predict(X[te])
        maj = int(np.bincount(y[tr]).argmax())
        out[sp] = {"C": C, "val_macro_f1_per_C": per_c,
                   "images": {k: int(m.sum()) for k, m in (("train", tr), ("val", va), ("test", te))},
                   "test": scores(y[te], p), "majority_test": scores(y[te], np.full(te.sum(), maj)),
                   "file_name_rule_test": scores(y[te], (src[te] == "phone").astype(int))}
        print(f"  hidden object, ResNet, {sp}: test acc {out[sp]['test']['accuracy']:.3f} (C={C})")
    return out


# ---------------------------------------------------------------- part 3: mixed photos
def part_mixed(files, file_idx, labels, feats):
    y = labels // 10
    fn = np.array(files)[file_idx]
    src = np.array([source_of(f) for f in fn])
    per_image = Counter()
    natures = {}
    for f, n in zip(fn, y):
        natures.setdefault(f, set()).add(int(n))
    mixed = np.array([len(natures[f]) == 2 for f in fn])
    smap = cc.read_split("v2")
    s = np.array([smap.get(f, "none") for f in fn])
    tr = s == "train"
    va_sel = (s == "val") & ~mixed          # choose C here
    te = s == "test"
    mix = (s == "val") & mixed              # sess_00
    groups = {"v2_test": te, "v2_val_mixed": mix,
              "v2_val_mixed_real": mix & (y == 0), "v2_val_mixed_reflected": mix & (y == 1)}

    # weights: each (source, nature) group of the training boxes counts equally
    cell = np.array([f"{a}_{'real' if b == 0 else 'reflected'}" for a, b in zip(src, y)])
    cnt = Counter(cell[tr].tolist())
    w_bal = np.array([len(cell[tr]) / (len(cnt) * cnt[c]) for c in cell[tr]])

    out = {"train_boxes_by_source_nature": {k: int(v) for k, v in sorted(cnt.items())},
           "boxes": {k: int(m.sum()) for k, m in groups.items()},
           "c_selection_boxes": int(va_sel.sum()),
           "file_name_rule": {k: scores(y[m], (src[m] == "phone").astype(int)) for k, m in groups.items()
                              if k in ("v2_test", "v2_val_mixed")},
           "results": {}}
    for ft in ("hog", "resnet"):
        for crop, si in CROPS:
            X = feats[ft][si]
            for wname, w in (("plain", None), ("balanced", w_bal)):
                t0 = time.time()
                clf, C, per_c = select_and_fit(X[tr], y[tr], X[va_sel], y[va_sel], w)
                r = {"C": C, "val_macro_f1_per_C": per_c}
                for g in ("v2_test", "v2_val_mixed"):
                    r[g] = scores(y[groups[g]], clf.predict(X[groups[g]]))
                out["results"][f"{ft}/{crop}/{wname}"] = r
                print(f"  mixed: {ft:6s} {crop:5s} {wname:8s} C={C:<5} v2 test acc {r['v2_test']['accuracy']:.3f}"
                      f" | mixed acc {r['v2_val_mixed']['accuracy']:.3f} real rec {r['v2_val_mixed']['recall_real']:.3f}"
                      f" refl rec {r['v2_val_mixed']['recall_reflected']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    return out


# ---------------------------------------------------------------- report
def f3(x):
    return "-" if x is None else f"{x:.3f}"


def markdown(res):
    L = ["# Source-controlled test: object or photo?", "",
         "Generated by analysis/classical/source_control.py. Accuracy of real vs reflected.", "",
         "## Hidden object (boxes painted grey), whole image, test set", "",
         "| Split | HOG + SVM (shortcut.py) | ResNet-18 + SVM | File-name rule | Majority guess |",
         "|---|---|---|---|---|"]
    for sp in ("v1", "v2"):
        h = res["hidden"][sp]
        hog = res.get("hidden_hog", {}).get(sp)
        L.append(f"| {sp} | {f3(hog)} | {f3(h['test']['accuracy'])} | "
                 f"{f3(h['file_name_rule_test']['accuracy'])} | {f3(h['majority_test']['accuracy'])} |")
    m = res["mixed"]
    L += ["", "## Box classifiers trained on v2 train", "",
          f"Mixed photos: v2 val sess_00, {m['boxes']['v2_val_mixed']} boxes "
          f"({m['boxes']['v2_val_mixed_real']} real, {m['boxes']['v2_val_mixed_reflected']} reflected), "
          "all phone photos holding a real object and its reflection.", "",
          f"Training boxes by (source, nature): {m['train_boxes_by_source_nature']}.", "",
          "| Features | Crop | Training weights | C | v2 test acc | Mixed acc | Mixed recall real | Mixed recall reflected |",
          "|---|---|---|---|---|---|---|---|"]
    fr = m["file_name_rule"]
    L.append(f"| file-name rule | - | - | - | {f3(fr['v2_test']['accuracy'])} | {f3(fr['v2_val_mixed']['accuracy'])} | "
             f"{f3(fr['v2_val_mixed']['recall_real'])} | {f3(fr['v2_val_mixed']['recall_reflected'])} |")
    for k, r in m["results"].items():
        ft, crop, w = k.split("/")
        mx = r["v2_val_mixed"]
        L.append(f"| {ft} | {crop} | {w} | {r['C']} | {f3(r['v2_test']['accuracy'])} | {f3(mx['accuracy'])} | "
                 f"{f3(mx['recall_real'])} | {f3(mx['recall_reflected'])} |")
    L += ["", "C is chosen on the v2 val boxes outside the mixed photos (macro F1); test sets are scored once.",
          "'balanced' weights the training boxes so that each (source, nature) group counts equally.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rodd", default=os.path.join(ROOT, "RODD"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "data_prep", "cache", "source_control"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "classical"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(args.cache, exist_ok=True)

    data = cc.load_boxes(args.rodd)
    print("Part 2: hidden object with ResNet-18")
    res = {"hidden": part_hidden(args.rodd, data, args.cache, args.device, args.workers, args.batch)}
    for sp in ("v1", "v2"):
        p = os.path.join(args.out, f"shortcut_test_{sp}.json")
        if os.path.exists(p):
            res.setdefault("hidden_hog", {})[sp] = json.load(open(p))["test"]["svm"]["accuracy"]
    print("Part 3: box classifiers on the mixed photos")
    files, file_idx, labels, feats = cc.extract(args.rodd, data, ["hog", "resnet"], args.cache,
                                                args.device, args.workers, args.batch)
    res["mixed"] = part_mixed(files, file_idx, labels, feats)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "source_control.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(args.out, "source_control.md"), "w") as f:
        f.write(markdown(res))
    print("wrote results/classical/source_control.{json,md}")


if __name__ == "__main__":
    main()
