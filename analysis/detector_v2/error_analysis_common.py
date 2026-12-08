"""
analysis/detector_v2/error_analysis_common.py: shared helpers for the error-analysis scripts.

- load_gt / load_dets: ground truth (datasets/gt/*.json) and detections (results/detector_v2/detections/)
- session_of(file_name): v2 capture session of a phone photo, from the IMG_YYYYMMDD_HHMMSS time in its name
  and the time windows in data_prep/splits/v2/sessions.csv; "web" for web-style images.
  check_sessions() verifies the mapping against the image counts in sessions.csv.
- classify(): sorts every GT box and detection above a threshold into error types (see its docstring).
"""

import collections
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
from score import compute_iou  # noqa: E402  (same IoU as score.py)

RES = ROOT / "results" / "detector_v2"
OUT = RES / "error_analysis"
SESSIONS_CSV = ROOT / "data_prep" / "splits" / "v2" / "sessions.csv"
SPLIT_CSV = ROOT / "data_prep" / "splits" / "v2" / "split.csv"
PHONE_RE = re.compile(r"IMG_(\d{8})_(\d{6})")


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def class_names(gt):
    """20 short names: 'bowl-real' ... 'book-refl'."""
    names = {}
    for c in gt["categories"]:
        base = c["name"][:-2]
        names[c["id"]] = f"{base}-{'real' if c['id'] < 10 else 'refl'}"
    return names


# ---------------- sessions ----------------
def _sessions():
    rows = list(csv.DictReader(open(SESSIONS_CSV, encoding="utf-8")))
    out = []
    for r in rows:
        d = r["date"]
        out.append((r["session_id"], datetime.fromisoformat(f"{d} {r['start_time']}"),
                    datetime.fromisoformat(f"{d} {r['end_time']}"), int(r["images"]), r["split"]))
    return out


SESSIONS = _sessions()


def session_of(file_name):
    m = PHONE_RE.search(file_name)
    if not m:
        return "web"
    t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    for sid, start, end, _, _ in SESSIONS:
        if start <= t <= end:
            return sid
    raise ValueError(f"phone photo outside every session window: {file_name}")


def check_sessions():
    """Map every image of split.csv to a session and compare image counts and split with sessions.csv."""
    counts, splits = collections.Counter(), collections.defaultdict(set)
    for r in csv.DictReader(open(SPLIT_CSV, encoding="utf-8")):
        s = session_of(r["file_name"])
        counts[s] += 1
        splits[s].add(r["split"])
    for sid, _, _, n, sp in SESSIONS:
        assert counts[sid] == n, f"{sid}: mapped {counts[sid]} images, sessions.csv says {n}"
        assert splits[sid] == {sp}, f"{sid}: splits {splits[sid]} vs {sp}"
    return counts


# ---------------- error classification ----------------
def classify(gt, dets, t):
    """
    Sort GT boxes and detections with score >= t into error types, per image:
      pass 1  'correct'        : score.py's rule (exact 20-class id, IoU >= 0.5; detections by score,
                                 each takes the unmatched GT box of its id with the highest IoU)
      pass 2  'wrong_nature'   : left-over detection with IoU >= 0.5 to a left-over GT box of the same
                                 category, other nature (best IoU among left-over GT boxes of any class)
              'wrong_category' : same, but the category differs (the nature may also differ)
      pass 3  left-over detections: 'duplicate' (IoU >= 0.5 with some GT box), 'poor_box'
                                 (best IoU in [0.1, 0.5)), 'background' (best IoU < 0.1)
              left-over GT boxes: 'missed'
    Returns (pairs, extras, missed): pairs = list of dicts (gt, det, type) for passes 1 and 2,
    extras = list of dicts (det, type, best_iou, best_gt), missed = list of GT annotation dicts.
    """
    fn_by_id = {im["id"]: im["file_name"] for im in gt["images"]}
    id_by_fn = {v: k for k, v in fn_by_id.items()}
    gt_by_img = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    det_by_img = collections.defaultdict(list)
    for d in dets:
        if d["score"] >= t:
            det_by_img[id_by_fn[d["file_name"]]].append(d)

    pairs, extras, missed = [], [], []
    for img in sorted(set(gt_by_img) | set(det_by_img)):
        gts = gt_by_img.get(img, [])
        ds = sorted(det_by_img.get(img, []), key=lambda d: d["score"], reverse=True)  # stable
        used_gt, left = set(), []
        for d in ds:  # pass 1
            best, bi = -1.0, -1
            for i, g in enumerate(gts):
                if i in used_gt or g["category_id"] != d["category_id"]:
                    continue
                iou = compute_iou(d["bbox"], g["bbox"])
                if iou > best:
                    best, bi = iou, i
            if best >= 0.5:
                used_gt.add(bi)
                pairs.append({"gt": gts[bi], "det": d, "type": "correct", "iou": best})
            else:
                left.append(d)
        left2 = []
        for d in left:  # pass 2
            best, bi = -1.0, -1
            for i, g in enumerate(gts):
                if i in used_gt:
                    continue
                iou = compute_iou(d["bbox"], g["bbox"])
                if iou > best:
                    best, bi = iou, i
            if best >= 0.5:
                used_gt.add(bi)
                same_cat = gts[bi]["category_id"] % 10 == d["category_id"] % 10
                pairs.append({"gt": gts[bi], "det": d, "type": "wrong_nature" if same_cat else "wrong_category",
                              "iou": best})
            else:
                left2.append(d)
        for d in left2:  # pass 3
            best, bi = 0.0, -1
            for i, g in enumerate(gts):
                iou = compute_iou(d["bbox"], g["bbox"])
                if iou > best:
                    best, bi = iou, i
            typ = "duplicate" if best >= 0.5 else "poor_box" if best >= 0.1 else "background"
            extras.append({"det": d, "type": typ, "best_iou": best, "best_gt": gts[bi] if bi >= 0 else None})
        missed += [g for i, g in enumerate(gts) if i not in used_gt]
    return pairs, extras, missed
