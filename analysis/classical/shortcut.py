"""Shortcut test: can "real vs reflected" be guessed from the photo, without the object?

Step 1 (count): count phone photos (named IMG_YYYYMMDD_HHMMSS) and web images by nature and by
  portrait/landscape, per v2 session and per split. Writes
  results/classical/shortcut_counts_sessions.csv and shortcut_counts_splits.csv.
Step 2+3 (svm): for every image whose boxes all have one nature, paint the boxes grey (so the
  object is hidden), shrink the whole image to 64 x 64, compute HOG with the baseline settings, train a
  linear SVM (StandardScaler + LinearSVC, C chosen by macro F1 on val only) to predict the nature, and score it on test overall, for
  portrait vs landscape and for phone vs web images, next to the majority guess. Writes
  results/classical/shortcut_test_<dataset>.json.

Data loading follows data_prep/scripts/02_merge.py: both original annotation files are merged by
file name, exact repeats are dropped, the images in data_prep/splits/excluded_images.csv are
skipped, and the split comes from data_prep/splits/<v1|v2>/split.csv.

Run from the repository root:
  python analysis/classical/shortcut.py count --rodd RODD
  python analysis/classical/shortcut.py svm   --rodd RODD --datasets v1 v2
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SPLITS = os.path.join(ROOT, "data_prep", "splits")

# Same settings as the baseline (baselines/hog_svm/hog_svm.py): 64 x 64 grey, 9 directions,
# 8 x 8 pixel cells, 2 x 2 cell blocks; SVM strength C from {0.01, 0.1, 1, 10} on val.
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
C_GRID = [0.01, 0.1, 1, 10]


# ---------------------------------------------------------------- shared helpers
def image_path(rodd, file_name):
    return os.path.join(rodd, "images", file_name)


def source_of(file_name):
    return "phone" if re.search(r"IMG_\d{8}_\d{6}", file_name) else "web"


def orientation_of(img):
    if img["height"] > img["width"]:
        return "portrait"
    if img["width"] > img["height"]:
        return "landscape"
    return "square"


def hog_features(grey64):
    return hog(grey64, block_norm="L2-Hys", feature_vector=True, **HOG_PARAMS).astype(np.float32)


def train_svm(Xtr, ytr, Xva, yva):
    """Same as the baseline: StandardScaler + LinearSVC, one fit per C on train, keep the C with the
    best macro F1 on val (no refit)."""
    best, val_f1 = None, {}
    for c in C_GRID:
        m = make_pipeline(StandardScaler(),
                          LinearSVC(C=c, dual=False, max_iter=5000, random_state=0)).fit(Xtr, ytr)
        val_f1[str(c)] = float(f1_score(yva, m.predict(Xva), average="macro"))
        if best is None or val_f1[str(c)] > best[1]:
            best = (m, val_f1[str(c)], c)
    return best[0], best[2], val_f1


@lru_cache(maxsize=None)
def _merged(rodd):
    """file_name -> {width, height, boxes: [{bbox, category_id, nature}]}, like 02_merge.py."""
    excluded = set()
    with open(os.path.join(SPLITS, "excluded_images.csv"), newline="", encoding="utf-8") as f:
        excluded = {r["file_name"] for r in csv.DictReader(f)}
    imgs, seen = {}, defaultdict(set)
    for part in ("train", "val"):
        with open(os.path.join(rodd, "annotations", f"instances_{part}2017.json"), encoding="utf-8") as f:
            data = json.load(f)
        nature = {c["id"]: ("reflected" if c["name"].endswith("mi") else "real")
                  for c in data["categories"]}
        id2img = {im["id"]: im for im in data["images"]}
        for im in data["images"]:
            if im["file_name"] not in excluded:
                imgs.setdefault(im["file_name"], {"file_name": im["file_name"], "width": im["width"],
                                                  "height": im["height"], "boxes": []})
        for a in data["annotations"]:
            fn = id2img[a["image_id"]]["file_name"]
            key = (a["category_id"], tuple(a["bbox"]))
            if fn in excluded or key in seen[fn]:
                continue
            seen[fn].add(key)
            imgs[fn]["boxes"].append({"bbox": a["bbox"], "category_id": a["category_id"],
                                      "nature": nature[a["category_id"]]})
    return imgs


def load_images(rodd, ds):
    """List of images of split ds ('v1' or 'v2'), each with its 'split'."""
    merged = _merged(os.path.abspath(rodd))
    out = []
    with open(os.path.join(SPLITS, ds, "split.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            im = merged.get(r["file_name"])
            if im is not None and im["boxes"]:
                out.append({**im, "split": r["split"]})
    return out


# ---------------------------------------------------------------- step 1: count
PHONE_RE = re.compile(r"IMG_(\d{8})_(\d{6})")


def load_sessions(path):
    sessions = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            start = datetime.strptime(f"{r['date']} {r['start_time']}", "%Y-%m-%d %H:%M:%S")
            end = datetime.strptime(f"{r['date']} {r['end_time']}", "%Y-%m-%d %H:%M:%S")
            sessions.append((r["session_id"], r["unit_id"], r["split"], start, end, int(r["images"])))
    return sessions


def session_of(file_name, sessions):
    m = PHONE_RE.search(file_name)
    if not m:
        return None
    t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    for sid, _, _, start, end, _ in sessions:
        if start <= t <= end:
            return sid
    return "no_session"


def nature_counts(img):
    n = Counter(b["nature"] for b in img["boxes"])
    return n["real"], n["reflected"]


def count_main(args):

    sessions = load_sessions(os.path.join(ROOT, "data_prep", "splits", "v2", "sessions.csv"))

    # ---- per session (v2 images = all clean images) ----
    imgs = load_images(args.rodd, "v2")
    rows = defaultdict(Counter)
    for img in imgs:
        key = session_of(img["file_name"], sessions) or "web (all)"
        real, refl = nature_counts(img)
        c = rows[key]
        c["images"] += 1
        c["real_boxes"] += real
        c["reflected_boxes"] += refl
        c["images_only_real"] += int(real > 0 and refl == 0)
        c["images_only_reflected"] += int(refl > 0 and real == 0)
        c["images_both"] += int(real > 0 and refl > 0)
        c[orientation_of(img) + "_images"] += 1
        c[orientation_of(img) + "_real_boxes"] += real
        c[orientation_of(img) + "_reflected_boxes"] += refl

    info = {s[0]: s for s in sessions}
    fields = ["session_id", "unit_id", "v2_split", "images", "images_in_sessions_csv",
              "real_boxes", "reflected_boxes", "images_only_real", "images_only_reflected",
              "images_both", "portrait_images", "landscape_images", "square_images",
              "portrait_real_boxes", "portrait_reflected_boxes",
              "landscape_real_boxes", "landscape_reflected_boxes"]
    path = os.path.join(args.out, "shortcut_counts_sessions.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        order = [s[0] for s in sessions] + [k for k in rows if k not in info]
        for key in order:
            c = rows.get(key, Counter())
            s = info.get(key)
            row = {k: c.get(k, 0) for k in fields[3:]}
            row.update(session_id=key, unit_id=s[1] if s else "",
                       v2_split=s[2] if s else "", images_in_sessions_csv=s[5] if s else "")
            w.writerow(row)
    print(f"Saved {path}")

    # ---- per dataset / split / source / orientation ----
    path = os.path.join(args.out, "shortcut_counts_splits.csv")
    fields = ["dataset", "split", "source", "orientation", "images", "real_boxes",
              "reflected_boxes", "images_only_real", "images_only_reflected", "images_both"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ds in ["v1", "v2"]:
            agg = defaultdict(Counter)
            for img in load_images(args.rodd, ds):
                real, refl = nature_counts(img)
                for o in (orientation_of(img), "all"):
                    c = agg[(img["split"], source_of(img["file_name"]), o)]
                    c["images"] += 1
                    c["real_boxes"] += real
                    c["reflected_boxes"] += refl
                    c["images_only_real"] += int(real > 0 and refl == 0)
                    c["images_only_reflected"] += int(refl > 0 and real == 0)
                    c["images_both"] += int(real > 0 and refl > 0)
            for (split, src, o), c in sorted(agg.items()):
                w.writerow({"dataset": ds, "split": split, "source": src, "orientation": o,
                            **{k: c[k] for k in fields[4:]}})
    print(f"Saved {path}")

    # short printout for the notebook
    print("\nPhone sessions with real boxes (expected: only sess_00 and sess_01):")
    for key, c in rows.items():
        if key != "web (all)" and c["real_boxes"]:
            print(f"  {key}: {c['real_boxes']} real, {c['reflected_boxes']} reflected boxes")
    web = rows.get("web (all)", Counter())
    print(f"Web images: {web['images']} images, {web['real_boxes']} real, "
          f"{web['reflected_boxes']} reflected boxes (expected 0 reflected)")
    if rows.get("no_session"):
        print(f"WARNING: {rows['no_session']['images']} phone photos matched no session")



# ---------------------------------------------------------------- steps 2 and 3: svm
GREY = 128
SIZE = 64
CACHE = os.path.join(ROOT, "data_prep", "cache", "shortcut_hog.npz")


def masked_features(job):
    path, boxes = job
    with Image.open(path) as im:
        g = im.convert("L")
    d = ImageDraw.Draw(g)
    for b in boxes:
        x, y, w, h = b["bbox"]
        d.rectangle([x, y, x + w, y + h], fill=GREY)
    small = np.asarray(g.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    return hog_features(small)


def single_nature(img):
    natures = {b["nature"] for b in img["boxes"]}
    return natures.pop() if len(natures) == 1 else None


def get_features(rodd, imgs, workers):
    cache = {}
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        cache = dict(zip(z["names"].tolist(), z["feats"]))
    todo = [im for im in imgs if im["file_name"] not in cache]
    if todo:
        print(f"Computing masked HOG for {len(todo)} images ({len(cache)} cached) ...")
        jobs = [(image_path(rodd, im["file_name"]), im["boxes"]) for im in todo]
        with Pool(workers) as p:
            feats = p.map(masked_features, jobs, chunksize=64)
        for im, f in zip(todo, feats):
            cache[im["file_name"]] = f
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        names = sorted(cache)
        np.savez(CACHE, names=np.array(names), feats=np.stack([cache[n] for n in names]))
    return np.stack([cache[im["file_name"]] for im in imgs])


def scores(y, pred):
    return {"n": int(len(y)),
            "n_real": int((y == 0).sum()), "n_reflected": int((y == 1).sum()),
            "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
            "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0))
            if len(y) else None}


def run(rodd, ds, workers):
    imgs = [im for im in load_images(rodd, ds) if single_nature(im)]
    X = get_features(rodd, imgs, workers)
    y = np.array([1 if single_nature(im) == "reflected" else 0 for im in imgs])
    split = np.array([im["split"] for im in imgs])
    orient = np.array([orientation_of(im) for im in imgs])
    source = np.array([source_of(im["file_name"]) for im in imgs])

    tr, va, te = split == "train", split == "val", split == "test"
    model, best_c, val_acc = train_svm(X[tr], y[tr], X[va], y[va])
    majority = int(np.bincount(y[tr]).argmax())

    out = {"dataset": ds, "task": "nature from whole image, boxes painted grey, 64x64 HOG",
           "images_used": {s: int((split == s).sum()) for s in ("train", "val", "test")},
           "chosen_C": best_c, "val_macro_f1_per_C": val_acc,
           "majority_class": "reflected" if majority else "real"}
    for name, m in (("val", va), ("test", te)):
        pred = model.predict(X[m])
        yy = y[m]
        res = {"svm": scores(yy, pred), "majority": scores(yy, np.full_like(yy, majority))}
        for o in ("portrait", "landscape", "square"):
            k = orient[m] == o
            if k.any():
                res[o] = {"svm": scores(yy[k], pred[k]),
                          "majority": scores(yy[k], np.full_like(yy[k], majority))}
        for s in ("phone", "web"):
            for o in ("all", "portrait", "landscape"):
                k = (source[m] == s) & ((orient[m] == o) if o != "all" else True)
                if np.any(k):
                    res[f"{s}_{o}"] = {"svm": scores(yy[k], pred[k])}
        out[name] = res
    return out


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


def svm_main(args):

    for ds in args.datasets:
        r = run(args.rodd, ds, args.workers)
        path = os.path.join(args.out, f"shortcut_test_{ds}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
        t = r["test"]
        print(f"\n=== {ds} (C = {r['chosen_C']}) -> {path}")
        print(f"{'test group':<20}{'n':>7}{'real':>7}{'refl':>7}{'SVM acc':>9}{'majority':>10}")
        for g in ("all", "portrait", "landscape", "phone_all", "web_all"):
            e = t if g == "all" else t.get(g)
            if not e:
                continue
            s = e["svm"]
            maj = e.get("majority", {}).get("accuracy")
            print(f"{g:<20}{s['n']:>7}{s['n_real']:>7}{s['n_reflected']:>7}"
                  f"{fmt(s['accuracy']):>9}{fmt(maj):>10}")



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["count", "svm"])
    ap.add_argument("--rodd", default=os.path.join(ROOT, "RODD"))
    ap.add_argument("--datasets", nargs="+", default=["v1", "v2"], choices=["v1", "v2"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "classical"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    count_main(args) if args.step == "count" else svm_main(args)


if __name__ == "__main__":
    main()
