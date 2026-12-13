#!/usr/bin/env python3
"""
analysis/detector_v2/pick_m10_conf.py

Picks the confidence threshold T for one run of the 10-class model M10 (R4) on v2 VAL ONLY.
Each seed gets its own T, as for M20.

Why a separate script: evaluation/score.py --pick-conf maximises mean(real F1, reflected F1), which
needs a nature output; M10 has none, so score.py reports no precision/recall for --classes 10.

Rule (same grid and tie-break as score.py --pick-conf):
  - GT ids are replaced by id % 10 (category only); M10 detections keep their ids 0-9.
  - Matching = score.py's own compute_pr_at_threshold (imported, not copied): per image, detections
    by descending score, each matched to the unmatched GT box of the same id with the highest IoU,
    if IoU >= 0.5. With all ids < 10 every box falls in the "real" bucket, so that bucket is the
    overall TP / FP / FN.
  - T = 0.01, 0.02, ..., 0.99; keep the T with the highest overall F1, lowest T on ties.

Writes results/detector_v2/m10_threshold__<run>__v2_val.json

Usage (repo root):
  .venv/Scripts/python.exe analysis/detector_v2/pick_m10_conf.py --run r4_v2_s0_p50
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
from score import compute_pr_at_threshold  # noqa: E402  (shared matching rule)

RUNS = ["r4_v2_s0_p50", "r4_v2_s1_p50", "r4_v2_s2_p50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=str(ROOT / "datasets" / "gt" / "v2_val.json"))
    ap.add_argument("--run", choices=RUNS, required=True)
    ap.add_argument("--dets", default=None, help="default: results/detector_v2/detections/<run>__v2_val.json")
    ap.add_argument("--out", default=None, help="default: results/detector_v2/m10_threshold__<run>__v2_val.json")
    args = ap.parse_args()
    res = ROOT / "results" / "detector_v2"
    args.dets = args.dets or str(res / "detections" / f"{args.run}__v2_val.json")
    args.out = args.out or str(res / f"m10_threshold__{args.run}__v2_val.json")
    if "test" in Path(args.gt).name or "test" in Path(args.dets).name:
        raise SystemExit("This script picks the threshold on validation only; refusing a test file.")

    gt_bytes, det_bytes = Path(args.gt).read_bytes(), Path(args.dets).read_bytes()
    gt, dets = json.loads(gt_bytes), json.loads(det_bytes)
    img_id = {im["file_name"]: im["id"] for im in gt["images"]}

    gt_by_img = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append({"category_id": a["category_id"] % 10, "bbox": a["bbox"]})
    dets_by_img = collections.defaultdict(list)
    for d in dets:
        if not 0 <= d["category_id"] <= 9:
            raise ValueError(f"not a 10-class detection: {d}")
        dets_by_img[img_id[d["file_name"]]].append(d)

    sweep, best = [], None
    for step in range(1, 100):
        t = round(step * 0.01, 2)
        s = compute_pr_at_threshold(gt_by_img, dets_by_img, t)["real"]  # all boxes, see docstring
        sweep.append({"conf": t, **s})
        if best is None or s["F1"] > best["F1"]:
            best = {"conf": t, **s}

    out = {
        "run": args.run,
        "split": "v2_val",
        "rule": "max overall F1 (category match, IoU>=0.5, score>=T), T in 0.01..0.99, lowest T on ties",
        "conf": best["conf"],
        "at_conf": best,
        "n_gt_boxes": sum(len(v) for v in gt_by_img.values()),
        "n_detections": len(dets),
        "gt_sha256": hashlib.sha256(gt_bytes).hexdigest(),
        "dets_sha256": hashlib.sha256(det_bytes).hexdigest(),
        "status": "tuned_on_val",
        "sweep": sweep,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    b = best
    print(f"M10 {args.run} on v2 val: T = {b['conf']}  P={b['precision']:.4f} R={b['recall']:.4f} F1={b['F1']:.4f} "
          f"(TP={b['TP']}, FP={b['FP']}, FN={b['FN']})")
    top = sorted(sweep, key=lambda s: -s["F1"])[:5]
    print("top 5 thresholds by F1:", ", ".join(f"{s['conf']}:{s['F1']:.4f}" for s in top))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
