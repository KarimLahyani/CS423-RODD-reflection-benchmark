#!/usr/bin/env python3
"""
analysis/detector_v2/score_hand_check.py

Hand check of evaluation/score.py on a toy example small enough to score on paper:
3 images, 6 ground-truth (GT) boxes, 8 detections. The expected values below were
computed by hand (the derivation is in the comments); the script runs the real
score.py on the same toy files and compares.

Class ids (20-class): 0 = bowl real, 1 = apple real, 10 = bowl reflected.

GT (image size 100 x 100, boxes are [x, y, w, h]):
  imgA: G1 cls 0  [10,10,20,20]   G2 cls 10 [50,50,20,20]
  imgB: G3 cls 0  [10,10,40,40]   G4 cls 1  [60,10,30,30]
  imgC: G5 cls 0  [20,20,30,30]   G6 cls 10 [60,60,30,30]

Detections:
  D1 imgA cls 0  [10,10,20,20] .95  IoU(G1)=1.00                -> hit
  D2 imgA cls 0  [52,52,20,20] .60  IoU(G2)=324/476=0.68        -> right box, WRONG nature
  D3 imgB cls 0  [10,10,40,30] .90  IoU(G3)=1200/1600=0.75      -> hit
  D4 imgB cls 0  [12,12,40,40] .40  G3 already taken            -> duplicate
  D5 imgB cls 1  [60,10,30,20] .80  IoU(G4)=600/900=0.67        -> hit
  D6 imgC cls 0  [20,20,30,10] .70  IoU(G5)=300/900=0.33 < 0.5  -> poor localisation
  D7 imgC cls 10 [60,60,30,30] .85  IoU(G6)=1.00                -> hit
  D8 imgC cls 1  [ 0, 0,10,10] .30  no apple in imgC            -> false alarm

How COCO AP is computed (pycocotools, what score.py calls):
  per class, sort detections by score, walk down the list, track precision and recall;
  make precision non-increasing ("max precision at this recall or higher");
  read it at the 101 recall points 0.00, 0.01, ..., 1.00; recall levels never reached
  count as 0; AP = mean of the 101 values.

cn (20 labels), classes with GT: 0, 1, 10
  cls 0 : 3 GT. D1 TP, D3 TP, D6 FP, D2 FP, D4 FP -> recall reaches 2/3 at precision 1.
          recall points 0.00..0.66 -> 67 points at 1.0          AP = 67/101
  cls 1 : 1 GT. D5 TP, D8 FP -> recall 1 at precision 1          AP = 101/101
  cls 10: 2 GT. D7 TP        -> recall 1/2 at precision 1        AP = 51/101
  mAP50_cn = (67 + 101 + 51) / 303
c (id % 10): D2 and D7 become "bowl"
  bowl  : 5 GT (G1,G2,G3,G5,G6). order D1 T, D3 T, D7 T, D6 F, D2 T, D4 F
          recall .2 .4 .6 .6 .8 .8, precision 1 1 1 .75 .8 .667
          interpolated: 1.0 up to recall .6 (61 points), 0.8 for .61-.80 (20 points)
          AP = (61 + 20*0.8)/101 = 77/101
  apple : AP = 1
  mAP50_c = (77/101 + 1) / 2
n (id // 10): real = G1,G3,G4,G5 (4 GT); reflected = G2,G6 (2 GT)
  real  : D1 T, D3 T, D5 T, D6 F, D2 F, D4 F, D8 F -> recall .75 at precision 1
          AP = 76/101
  refl  : D7 T -> recall .5 at precision 1, AP = 51/101
  mAP50_n = (76 + 51) / 202
P/R/F1 at --conf 0.5 (score.py's own matching, exact 20-class id, IoU >= 0.5):
  kept: D1 D3 D5 D7 D6 D2.  real: TP 3 (D1 D3 D5), FP 2 (D6, D2), FN 1 (G5)
                            refl: TP 1 (D7), FP 0, FN 1 (G2)
  real P=3/5 R=3/4 F1=2/3 ; reflected P=1 R=1/2 F1=2/3

Writes:
  results/detector_v2/score_hand_check/{toy_gt.json, toy_dets.json, score_out.json}
  results/detector_v2/score_hand_check/comparison.csv and comparison.md

Run from the repository root:  .venv/Scripts/python.exe analysis/detector_v2/score_hand_check.py
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "detector_v2" / "score_hand_check"

CATS = [{"id": i, "name": n} for i, n in enumerate(
    ["bowlor", "appleor", "mouseor", "keyboardor", "bananaor", "carrotor", "cupor", "orangeor", "chairor", "bookor",
     "bowlmi", "applemi", "mousemi", "keyboardmi", "bananami", "carrotmi", "cupmi", "orangemi", "chairmi", "bookmi"])]

IMAGES = ["imgA.jpg", "imgB.jpg", "imgC.jpg"]
GT = [  # (image, class, bbox)
    ("imgA.jpg", 0, [10, 10, 20, 20]), ("imgA.jpg", 10, [50, 50, 20, 20]),
    ("imgB.jpg", 0, [10, 10, 40, 40]), ("imgB.jpg", 1, [60, 10, 30, 30]),
    ("imgC.jpg", 0, [20, 20, 30, 30]), ("imgC.jpg", 10, [60, 60, 30, 30]),
]
DETS = [  # (name, image, class, bbox, score)
    ("D1", "imgA.jpg", 0, [10, 10, 20, 20], 0.95),
    ("D2", "imgA.jpg", 0, [52, 52, 20, 20], 0.60),
    ("D3", "imgB.jpg", 0, [10, 10, 40, 30], 0.90),
    ("D4", "imgB.jpg", 0, [12, 12, 40, 40], 0.40),
    ("D5", "imgB.jpg", 1, [60, 10, 30, 20], 0.80),
    ("D6", "imgC.jpg", 0, [20, 20, 30, 10], 0.70),
    ("D7", "imgC.jpg", 10, [60, 60, 30, 30], 0.85),
    ("D8", "imgC.jpg", 1, [0, 0, 10, 10], 0.30),
]

# Hand-computed expected values (see the docstring for the derivation)
EXPECTED = {
    "cn.per_class_AP50.0": 67 / 101,
    "cn.per_class_AP50.1": 101 / 101,
    "cn.per_class_AP50.10": 51 / 101,
    "cn.AP50": (67 + 101 + 51) / 303,
    "c.per_class_AP50.0": 77 / 101,
    "c.per_class_AP50.1": 1.0,
    "c.AP50": (77 / 101 + 1.0) / 2,
    "n.per_class_AP50.0": 76 / 101,
    "n.per_class_AP50.1": 51 / 101,
    "n.AP50": (76 + 51) / 202,
    "pr.real.TP": 3, "pr.real.FP": 2, "pr.real.FN": 1,
    "pr.real.precision": 3 / 5, "pr.real.recall": 3 / 4, "pr.real.F1": 2 / 3,
    "pr.reflected.TP": 1, "pr.reflected.FP": 0, "pr.reflected.FN": 1,
    "pr.reflected.precision": 1.0, "pr.reflected.recall": 1 / 2, "pr.reflected.F1": 2 / 3,
}


def write_toy_files():
    OUT.mkdir(parents=True, exist_ok=True)
    images = [{"id": i, "file_name": fn, "width": 100, "height": 100} for i, fn in enumerate(IMAGES)]
    img_id = {fn: i for i, fn in enumerate(IMAGES)}
    anns = [{"id": k, "image_id": img_id[fn], "category_id": c, "bbox": b, "area": b[2] * b[3], "iscrowd": 0}
            for k, (fn, c, b) in enumerate(GT, 1)]
    (OUT / "toy_gt.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": CATS}, indent=1))
    dets = [{"file_name": fn, "category_id": c, "bbox": b, "score": s} for _, fn, c, b, s in DETS]
    (OUT / "toy_dets.json").write_text(json.dumps(dets, indent=1))


def lookup(score, key):
    parts = key.split(".")
    if parts[0] == "pr":
        node = score["pr"]
    else:
        node = score["metrics"][parts[0]]
    for p in parts[1:]:
        node = node[p]
    return node


def main():
    write_toy_files()
    cmd = [sys.executable, str(ROOT / "evaluation" / "score.py"),
           "--gt", str(OUT / "toy_gt.json"), "--dets", str(OUT / "toy_dets.json"),
           "--classes", "20", "--conf", "0.5", "--out", str(OUT / "score_out.json")]
    subprocess.run(cmd, check=True, cwd=ROOT)
    score = json.loads((OUT / "score_out.json").read_text())

    rows, all_ok = [], True
    for key, exp in EXPECTED.items():
        got = lookup(score, key)
        ok = abs(got - exp) < 1e-9
        all_ok &= ok
        rows.append({"quantity": key, "by_hand": round(exp, 6), "score_py": round(got, 6), "match": ok})

    with open(OUT / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Hand check of evaluation/score.py", "",
             "Written by analysis/detector_v2/score_hand_check.py. Toy example: 3 images, 6 GT boxes, 8 detections.", "",
             "| quantity | by hand | score.py | match |", "|---|---|---|---|"]
    lines += [f"| {r['quantity']} | {r['by_hand']:.6f} | {r['score_py']:.6f} | {'yes' if r['match'] else 'NO'} |"
              for r in rows]
    lines += ["", f"**Result: {'PASS' if all_ok else 'FAIL'}** ({sum(r['match'] for r in rows)}/{len(rows)} quantities match)"]
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in rows:
        print(f"{r['quantity']:26s} hand={r['by_hand']:.6f}  score.py={r['score_py']:.6f}  {'OK' if r['match'] else 'MISMATCH'}")
    print("Hand check:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
