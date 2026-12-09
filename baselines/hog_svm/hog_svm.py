#!/usr/bin/env python3
"""HOG + linear SVM baseline on the ground-truth boxes of RODD.

Every ground-truth box is cut out of its image, turned grey, resized to 64 x 64 and
described with HOG (9 orientations, 8 x 8 pixel cells, 2 x 2 cell blocks). A linear SVM
is then trained for three tasks:

    category  10 classes (bowl, apple, ...), real and reflected merged
    nature     2 classes (0 = real, 1 = reflected)
    both      20 classes (the original RODD category ids 0..19)

The SVM strength C is chosen from {0.01, 0.1, 1, 10} by macro F1 on a tuning set, and the
chosen model is scored once on the evaluation set:

    v1, v2  fit on train, tune C on val, score on test
    orig    has no test set. Its val is the scoring set (as in the paper), so it is not used
            for tuning: C is tuned on 10% of the orig train images held out at random,
            then the model is refit on the whole orig train and scored on orig val.

Boxes come from the two original annotation files, with the same rules as
conversion/export_yolo.py:
    orig    train = the boxes in instances_train2017.json, val = those in instances_val2017.json
    v1, v2  the split of each image comes from data_prep/splits/<v>/split.csv; an image gets
            its boxes from both files (exact repeats dropped); images in
            data_prep/splits/excluded_images.csv are skipped.

Output: results/classical/hog_svm_<dataset>.json, with a majority-class guess next to every
SVM score as the floor.

This baseline gets the TRUE boxes; YOLO has to find them. The two are not the same task.

Usage (from the repository root):
    python baselines/hog_svm/hog_svm.py                      # orig, v1, v2, all three tasks
    python baselines/hog_svm/hog_svm.py --datasets v2 --tasks nature
    python baselines/hog_svm/hog_svm.py --limit 300          # quick smoke run

Reusable pieces for the context-crop and shortcut analyses (analysis/classical/):
    load_annotations, dataset_boxes, crop_box, enlarge_box, hog_descriptor,
    extract_features (scale=1.5 / 2.0 gives the context crops), task_labels,
    fit_select_C, evaluate, majority_floor, run_task.
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]

# ---- fixed settings -----------------------------------------------------------------------
CROP_SIZE = 64
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys")
C_GRID = [0.01, 0.1, 1.0, 10.0]
TASKS = ("category", "nature", "both")
DATASETS = ("orig", "v1", "v2")
ORIG_TUNE_FRACTION = 0.10
SEED = 0


# ---- annotations and splits ---------------------------------------------------------------
def load_annotations(ann_dir):
    """Read the two original COCO files.

    Returns (names20, boxes, sizes):
      names20  list of the 20 category names, index = category id (0..9 real "..or",
               10..19 reflected "..mi")
      boxes    {"train": {file_name: [(cid, x, y, w, h), ...]}, "val": {...}}
               exact repeats of (cid, bbox) inside one file are dropped
      sizes    {file_name: (width, height)} as written in the annotation files
    """
    ann_dir = Path(ann_dir)
    names20 = None
    boxes = {}
    sizes = {}
    for source in ("train", "val"):
        with open(ann_dir / f"instances_{source}2017.json", encoding="utf-8") as f:
            coco = json.load(f)
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        names = [cats[i] for i in range(20)]
        if names20 is None:
            names20 = names
        elif names != names20:
            raise ValueError("train and val annotation files have different categories")
        img_by_id = {im["id"]: im for im in coco["images"]}
        per_file = defaultdict(list)
        for ann in coco["annotations"]:
            im = img_by_id[ann["image_id"]]
            fn = im["file_name"]
            sizes[fn] = (im["width"], im["height"])
            box = (int(ann["category_id"]), *[float(v) for v in ann["bbox"]])
            if box not in per_file[fn]:
                per_file[fn].append(box)
        boxes[source] = dict(per_file)
    for i in range(10):
        if not (names20[i].endswith("or") and names20[i + 10].endswith("mi")
                and names20[i][:-2] == names20[i + 10][:-2]):
            raise ValueError(f"unexpected category names {names20[i]} / {names20[i + 10]}")
    return names20, boxes, sizes


def read_excluded(splits_dir):
    with open(Path(splits_dir) / "excluded_images.csv", encoding="utf-8") as f:
        return {row["file_name"] for row in csv.DictReader(f)}


def read_split(splits_dir, version):
    with open(Path(splits_dir) / version / "split.csv", encoding="utf-8") as f:
        return {row["file_name"]: row["split"] for row in csv.DictReader(f)}


def dataset_boxes(dataset, boxes, splits_dir):
    """Return {split: [(file_name, cid, x, y, w, h), ...]} for orig, v1 or v2."""
    out = defaultdict(list)
    if dataset == "orig":
        for sp in ("train", "val"):
            for fn in sorted(boxes[sp]):
                for b in boxes[sp][fn]:
                    out[sp].append((fn, *b))
        return dict(out)
    excluded = read_excluded(splits_dir)
    split = read_split(splits_dir, dataset)
    for fn in sorted(split):
        if fn in excluded:
            continue
        merged = []
        for b in boxes["train"].get(fn, []) + boxes["val"].get(fn, []):
            if b not in merged:
                merged.append(b)
        for b in merged:
            out[split[fn]].append((fn, *b))
    return dict(out)


# ---- labels -------------------------------------------------------------------------------
def task_labels(cids, task):
    """Map 20-class ids to the labels of one task."""
    cids = np.asarray(cids)
    if task == "category":
        return cids % 10
    if task == "nature":
        return cids // 10
    if task == "both":
        return cids
    raise ValueError(task)


def task_names(names20, task):
    if task == "category":
        return [n[:-2] for n in names20[:10]]
    if task == "nature":
        return ["real", "reflected"]
    return list(names20)


# ---- crops and HOG ------------------------------------------------------------------------
def enlarge_box(x, y, w, h, scale, img_w, img_h):
    """Grow a box around its centre by `scale` and clip it to the image. Returns x0, y0, x1, y1."""
    cx, cy = x + w / 2.0, y + h / 2.0
    hw, hh = w * scale / 2.0, h * scale / 2.0
    x0, y0 = max(0.0, cx - hw), max(0.0, cy - hh)
    x1, y1 = min(float(img_w), cx + hw), min(float(img_h), cy + hh)
    return x0, y0, x1, y1


def crop_box(gray, box_xyxy, size=CROP_SIZE):
    """Cut a box (x0, y0, x1, y1 in the pixel units of `gray`) out of a PIL "L" image and
    resize it to size x size. Always returns a float array in [0, 1]."""
    x0, y0, x1, y1 = box_xyxy
    l, t = int(math.floor(x0)), int(math.floor(y0))
    r, b = max(l + 1, int(math.ceil(x1))), max(t + 1, int(math.ceil(y1)))
    patch = gray.crop((l, t, r, b)).resize((size, size), Image.BILINEAR)
    return np.asarray(patch, dtype=np.float32) / 255.0


def hog_descriptor(patch):
    """HOG of one size x size grey patch (1764 numbers for 64 x 64)."""
    from skimage.feature import hog
    return hog(patch, feature_vector=True, **HOG_PARAMS).astype(np.float32)


def open_gray(path, ann_size, min_side=None):
    """Open an image as grey, in the orientation the annotation file describes.

    Returns (image, factor, note): `factor` converts annotation pixels to the returned
    image's pixels. If `min_side` is given, the JPEG is decoded at a reduced size (powers of
    two only) as long as the smallest needed crop keeps at least `min_side` pixels; this
    makes the big phone photos much faster and does not change a 64 x 64 crop noticeably.
    """
    im = Image.open(path)
    W, H = ann_size
    note = None
    if im.size != (W, H):
        if im.size == (H, W):
            im = ImageOps.exif_transpose(im)
            note = "exif_rotated"
        if im.size != (W, H):
            raise ValueError(f"{path.name}: image is {im.size}, annotation says {(W, H)}")
    if min_side and im.format == "JPEG" and note is None:
        reduce = 1
        while reduce < 8 and min_side / (reduce * 2) >= CROP_SIZE:
            reduce *= 2
        if reduce > 1:
            im.draft("L", (max(1, W // reduce), max(1, H // reduce)))
    gray = im.convert("L")
    return gray, gray.size[0] / float(W), note


def _image_job(args):
    """Worker: all crops of one image. Returns (keys, features, note)."""
    images_dir, fn, ann_size, items, scale = args
    W, H = ann_size
    rects = [enlarge_box(x, y, w, h, scale, W, H) for (x, y, w, h) in items]
    min_side = min(min(r[2] - r[0], r[3] - r[1]) for r in rects)
    gray, f, note = open_gray(Path(images_dir) / fn, ann_size, min_side=min_side)
    feats = []
    for r in rects:
        feats.append(hog_descriptor(crop_box(gray, tuple(v * f for v in r))))
    return [(fn, *it) for it in items], feats, note


def extract_features(records, images_dir, sizes, scale=1.0, cache_path=None, workers=None):
    """HOG feature for every (file_name, cid, x, y, w, h) record, in order.

    `scale` > 1 enlarges each box around its centre (clipped at the border): the context test uses 1.5 and 2.
    Features are cached by (file_name, x, y, w, h) in `cache_path` (an .npz), so the three
    datasets and later scripts share one extraction.
    """
    cache = {}
    if cache_path and Path(cache_path).exists():
        z = np.load(cache_path, allow_pickle=False)
        for k, v in zip(z["keys"], z["feats"]):
            cache[str(k)] = v

    def key(fn, x, y, w, h):
        return f"{fn}|{x:g}|{y:g}|{w:g}|{h:g}"

    todo = defaultdict(list)
    for fn, _cid, x, y, w, h in records:
        if key(fn, x, y, w, h) not in cache and (x, y, w, h) not in todo[fn]:
            todo[fn].append((x, y, w, h))
    todo = {fn: v for fn, v in todo.items() if v}

    notes = Counter()
    if todo:
        jobs = [(str(images_dir), fn, sizes[fn], items, scale) for fn, items in sorted(todo.items())]
        workers = workers or os.cpu_count() or 1
        t0 = time.time()
        print(f"  HOG (scale {scale}): {sum(len(j[3]) for j in jobs)} boxes in {len(jobs)} images, "
              f"{workers} workers", flush=True)
        done = 0
        with Pool(workers) as pool:
            for keys, feats, note in pool.imap_unordered(_image_job, jobs, chunksize=8):
                for (fn, x, y, w, h), v in zip(keys, feats):
                    cache[key(fn, x, y, w, h)] = v
                if note:
                    notes[note] += 1
                done += 1
                if done % 2000 == 0 or done == len(jobs):
                    print(f"    {done}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            ks = np.array(sorted(cache))
            tmp = str(cache_path) + ".tmp.npz"
            np.savez(tmp, keys=ks, feats=np.stack([cache[k] for k in ks]))
            os.replace(tmp, cache_path)
    if notes:
        print(f"  note: {dict(notes)} images were stored rotated and were turned by their EXIF tag")
    X = np.stack([cache[key(fn, x, y, w, h)] for fn, _c, x, y, w, h in records])
    return X, dict(notes)


# ---- SVM, metrics -------------------------------------------------------------------------
N_JOBS = -1  # one-vs-rest classifiers are trained in parallel on all CPUs


def make_svm(C, n_classes=2):
    """StandardScaler + linear SVM. With more than 2 classes the one-vs-rest SVMs (the same
    model LinearSVC builds on its own) are trained in parallel, one per CPU."""
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    svm = LinearSVC(C=C, dual=False, max_iter=5000, random_state=SEED)
    if n_classes > 2:
        svm = OneVsRestClassifier(svm, n_jobs=N_JOBS)
    return make_pipeline(StandardScaler(), svm)


def svm_converged(model):
    """False if any of the linear SVMs stopped at max_iter."""
    svm = model[-1]
    svms = getattr(svm, "estimators_", [svm])
    return all(int(np.max(e.n_iter_)) < e.max_iter for e in svms)


def fit_select_C(X_fit, y_fit, X_tune, y_tune, grid=None):
    """Fit one linear SVM per C, keep the one with the best macro F1 on the tuning set."""
    from sklearn.metrics import f1_score
    scores, best = {}, None
    for C in (grid or C_GRID):
        t0 = time.time()
        model = make_svm(C, len(np.unique(y_fit))).fit(X_fit, y_fit)
        pred = model.predict(X_tune)
        f1 = f1_score(y_tune, pred, average="macro", zero_division=0)
        converged = svm_converged(model)
        scores[str(C)] = {"macro_f1": round(float(f1), 4),
                          "accuracy": round(float(np.mean(pred == y_tune)), 4),
                          "converged": converged, "fit_seconds": round(time.time() - t0, 1)}
        print(f"    C={C:<5g} tune macro F1 {f1:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if best is None or f1 > best[1]:
            best = (C, f1, model)
    return best[0], best[2], scores


def evaluate(y_true, y_pred, task, names):
    """Accuracy, macro F1, per-class P/R/F1; for nature and both also real/reflected P/R/F1."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float(np.mean(y_true == y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "per_class": {names[i]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                 "f1": round(float(f[i]), 4), "support": int(s[i])} for i in labels},
    }
    if task in ("nature", "both"):
        nt, npred = (y_true, y_pred) if task == "nature" else (y_true // 10, y_pred // 10)
        out["nature"] = evaluate(nt, npred, "_", ["real", "reflected"])["per_class"]
        if task == "both":
            out["nature_accuracy"] = round(float(np.mean(nt == npred)), 4)
            out["category_accuracy"] = round(float(np.mean(y_true % 10 == y_pred % 10)), 4)
    return out


def majority_floor(y_train, n_eval):
    """The guess 'always the most common training class'."""
    label = Counter(np.asarray(y_train).tolist()).most_common(1)[0][0]
    return label, np.full(n_eval, label)


def run_task(task, names20, cid_fit, X_fit, cid_tune, X_tune, cid_eval, X_eval,
             refit_X=None, refit_cid=None):
    """Tune C, (optionally) refit, score the SVM and the majority guess on the eval set."""
    names = task_names(names20, task)
    y_fit, y_tune, y_eval = (task_labels(c, task) for c in (cid_fit, cid_tune, cid_eval))
    C, model, grid = fit_select_C(X_fit, y_fit, X_tune, y_tune)
    y_train_final = y_fit
    if refit_X is not None:
        y_train_final = task_labels(refit_cid, task)
        print(f"    refit with C={C:g} on {len(y_train_final)} boxes", flush=True)
        model = make_svm(C, len(np.unique(y_train_final))).fit(refit_X, y_train_final)
    pred = model.predict(X_eval)
    maj_label, maj_pred = majority_floor(y_train_final, len(y_eval))
    res = {
        "chosen_C": C,
        "C_search_on_tuning_set": grid,
        "svm": evaluate(y_eval, pred, task, names),
        "majority": dict(evaluate(y_eval, maj_pred, task, names), guess=names[maj_label]),
    }
    print(f"    eval: SVM acc {res['svm']['accuracy']:.4f} macro F1 {res['svm']['macro_f1']:.4f} | "
          f"majority acc {res['majority']['accuracy']:.4f} macro F1 {res['majority']['macro_f1']:.4f}",
          flush=True)
    return res, pred


# ---- main ---------------------------------------------------------------------------------
def split_counts(cids):
    cids = np.asarray(cids)
    return {"boxes": int(len(cids)), "real": int(np.sum(cids < 10)), "reflected": int(np.sum(cids >= 10))}


def run_dataset(dataset, names20, boxes, sizes, args):
    print(f"\n=== {dataset} ===", flush=True)
    parts = dataset_boxes(dataset, boxes, args.splits)
    if dataset == "orig":
        train_files = sorted({r[0] for r in parts["train"]})
        rng = random.Random(SEED)
        tune_files = set(rng.sample(train_files, round(ORIG_TUNE_FRACTION * len(train_files))))
        fit = [r for r in parts["train"] if r[0] not in tune_files]
        tune = [r for r in parts["train"] if r[0] in tune_files]
        evals, eval_name, refit = parts["val"], "val", parts["train"]
        protocol = (f"fit on 90% of orig train images, choose C on the other 10% (random, seed {SEED}), "
                    "refit on all of orig train with that C, score once on orig val")
    else:
        fit, tune, evals, eval_name, refit = parts["train"], parts["val"], parts["test"], "test", None
        protocol = "fit on train, choose C on val, score once on test (no refit)"

    if args.limit:  # quick smoke run: the first N images of each part
        def head(recs):
            keep = sorted({r[0] for r in recs})[:args.limit]
            keep = set(keep)
            return [r for r in recs if r[0] in keep]
        fit, tune, evals = head(fit), head(tune), head(evals)
        refit = None if refit is None else fit + tune

    all_recs = fit + tune + evals + (refit or [])
    X_all, notes = extract_features(all_recs, args.rodd / "images", sizes, scale=1.0,
                                    cache_path=args.cache, workers=args.workers)
    idx = np.cumsum([0, len(fit), len(tune), len(evals)])
    X_fit, X_tune, X_eval = X_all[idx[0]:idx[1]], X_all[idx[1]:idx[2]], X_all[idx[2]:idx[3]]
    X_refit = X_all[idx[3]:] if refit else None
    cid = lambda recs: np.array([r[1] for r in recs])

    result = {
        "dataset": dataset,
        "method": "HOG + linear SVM on ground-truth boxes (not comparable to YOLO detection scores)",
        "protocol": protocol,
        "eval_split": eval_name,
        "C_selected_by": "macro F1 on the tuning set",
        "settings": {"crop": f"tight ground-truth box, grey, resized to {CROP_SIZE}x{CROP_SIZE} "
                             "(aspect ratio not kept)",
                     "hog": {k: list(v) if isinstance(v, tuple) else v for k, v in HOG_PARAMS.items()},
                     "feature_length": int(X_all.shape[1]),
                     "svm": "sklearn LinearSVC (squared hinge, L2, dual=False; one-vs-rest for >2 classes) after StandardScaler",
                     "C_grid": list(C_GRID), "seed": SEED},
        "counts": {"fit": split_counts(cid(fit)), "tune": split_counts(cid(tune)),
                   eval_name: split_counts(cid(evals))},
        "images_turned_by_exif": notes,
        "limit": args.limit,
        "versions": versions(),
        "tasks": {},
    }
    for task in args.tasks:
        print(f"  task {task}", flush=True)
        res, _ = run_task(task, names20, cid(fit), X_fit, cid(tune), X_tune, cid(evals), X_eval,
                          refit_X=X_refit, refit_cid=cid(refit) if refit else None)
        result["tasks"][task] = res

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    path = out_dir / f"hog_svm_{dataset}{suffix}.json"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"  wrote {path}", flush=True)
    return result


def versions():
    import sklearn
    import skimage
    import PIL
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "scikit-image": skimage.__version__,
            "Pillow": PIL.__version__}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--rodd", type=Path, default=REPO / "RODD")
    ap.add_argument("--splits", type=Path, default=REPO / "data_prep" / "splits")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "classical")
    ap.add_argument("--cache", type=Path, default=REPO / "datasets" / "hog_cache" / "hog_tight_64.npz",
                    help="feature cache (datasets/ is git-ignored)")
    ap.add_argument("--workers", type=int, default=None, help="processes for HOG (default: all CPUs)")
    ap.add_argument("--c-grid", type=float, nargs="+", default=list(C_GRID),
                    help="C values to try (v2 uses 0.001 0.01 0.1, see README)")
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke run: only the first N images of each part; the JSON name gets _limitN")
    args = ap.parse_args(argv)
    C_GRID[:] = args.c_grid
    # A model that stops at max_iter is recorded as "converged": false in the JSON; the
    # liblinear warning itself would only flood the log (also in the parallel workers).
    os.environ["PYTHONWARNINGS"] = "ignore:Liblinear failed to converge"
    warnings.filterwarnings("ignore", message="Liblinear failed to converge")

    t0 = time.time()
    names20, boxes, sizes = load_annotations(args.rodd / "annotations")
    print(f"loaded {sum(len(v) for v in boxes['train'].values())} train-file and "
          f"{sum(len(v) for v in boxes['val'].values())} val-file boxes", flush=True)
    summary = {}
    for ds in args.datasets:
        r = run_dataset(ds, names20, boxes, sizes, args)
        summary[ds] = {t: (r["tasks"][t]["svm"]["accuracy"], r["tasks"][t]["majority"]["accuracy"])
                       for t in args.tasks}
    print(f"\nsummary (accuracy: SVM / majority), {time.time() - t0:.0f} s total")
    for ds, d in summary.items():
        print(f"  {ds:5s} " + "  ".join(f"{t}: {a:.3f} / {m:.3f}" for t, (a, m) in d.items()))


if __name__ == "__main__":
    sys.exit(main())
