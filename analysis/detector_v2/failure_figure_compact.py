#!/usr/bin/env python3
"""
analysis/detector_v2/failure_figure_compact.py

Draws a one-row figure with four typical failures of R3 seed 0 (r3_v2_s0_p50) on v2 test, for the report.
Boxes and error types come from classify() in error_analysis_common.py at the threshold fixed on v2 val;
nothing is rescored. Blue solid: ground truth. Orange dashed: R3 detection.

Reads   datasets/gt/v2_test.json, results/detector_v2/detections/r3_v2_s0_p50__v2_test.json,
        results/detector_v2/scores/r3_v2_s0_p50__v2_val.json (threshold), RODD/images/,
        results/detector_v2/error_analysis/failures_to_tag/tagging_sheet.csv (hand tags of the four images)
Writes  figures/detector_v2/failure_examples_compact.png
        results/detector_v2/report/f4_failure_examples_compact_data.md (+ .csv): what each panel shows

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/failure_figure_compact.py
"""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from error_analysis_common import ROOT, class_names, classify, load_json, session_of  # noqa: E402

RUN = "r3_v2_s0_p50"
# file name, title, error types whose detections are drawn
PANELS = [
    ("4bfd83fb-IMG_20240228_154123_3.jpg", "(a) Wrong nature", {"wrong_nature"}),
    ("5987b1d2-IMG_20240917_150837.jpg", "(b) Wrong category", {"wrong_category"}),
    ("416d5d2f-IMG_20240917_151135_3.jpg", "(c) Missed", set()),
    ("b67a274e-ange624.jpg", "(d) Extra detections", {"poor_box", "background", "duplicate"}),
]
GT_COLOR, DET_COLOR = "#2a7de1", "#ff7a1a"


def main():
    gt = load_json(ROOT / "datasets" / "gt" / "v2_test.json")
    dets = load_json(ROOT / "results" / "detector_v2" / "detections" / f"{RUN}__v2_test.json")
    conf = load_json(ROOT / "results" / "detector_v2" / "scores" / f"{RUN}__v2_val.json")["conf"]
    names = class_names(gt)
    ids = {im["file_name"]: im["id"] for im in gt["images"]}
    pairs, extras, missed = classify(gt, dets, conf)
    tags = {r["file_name"]: r for r in csv.DictReader(open(ROOT / "results" / "detector_v2" / "error_analysis"
                                                           / "failures_to_tag" / "tagging_sheet.csv", encoding="utf-8"))}
    rows = []

    images = [ImageOps.exif_transpose(Image.open(ROOT / "RODD" / "images" / p[0])).convert("RGB") for p in PANELS]
    ratios = [im.width / im.height for im in images]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 7.16 / sum(ratios) + 0.22),
                             gridspec_kw={"width_ratios": ratios, "wspace": 0.03})
    for ax, (fn, title, types), im in zip(axes, PANELS, images):
        iid = ids[fn]
        ax.imshow(im)
        for a in gt["annotations"]:
            if a["image_id"] == iid:
                x, y, w, h = a["bbox"]
                ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=GT_COLOR, lw=1.6))
        drawn = [q for q in pairs if q["gt"]["image_id"] == iid and q["type"] in types]
        drawn += [q for q in extras if q["det"]["file_name"] == fn and q["type"] in types]
        for q in drawn:
            x, y, w, h = q["det"]["bbox"]
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=DET_COLOR, lw=1.3, ls=(0, (3, 1.5))))
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_xlim(0, im.width)
        ax.set_ylim(im.height, 0)
        ax.axis("off")
        n_missed = sum(a["image_id"] == iid for a in missed)
        shown = [(q["type"], names[q["det"]["category_id"]], round(q["det"]["score"], 2)) for q in drawn]
        print(fn, "| drawn:", shown, "| missed GT:", n_missed)
        gt_classes = sorted(names[a["category_id"]] for a in gt["annotations"] if a["image_id"] == iid)
        t = tags[fn]
        rows.append([title, fn, session_of(fn), t["id"], " ".join(gt_classes),
                     "; ".join(f"{c} {sc:.2f} ({ty})" for ty, c, sc in shown) or "none", n_missed,
                     t["tag"], t["note"].replace("|", "/")])
    fig.subplots_adjust(left=0.002, right=0.998, bottom=0.005, top=0.89)
    out = ROOT / "figures" / "detector_v2" / "failure_examples_compact.png"
    fig.savefig(out, dpi=250)
    print("wrote", out)
    write_data(rows, conf)


def write_data(rows, conf):
    header = ["panel", "file_name", "session", "tagged_id", "gt_boxes", "detections_drawn",
              "missed_gt_boxes", "hand_tag", "hand_note"]
    rep = ROOT / "results" / "detector_v2" / "report"
    with open(rep / "f4_failure_examples_compact_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    md = ["# Data of figures/detector_v2/failure_examples_compact.png", "",
          "Written by `analysis/detector_v2/failure_figure_compact.py` from `results/detector_v2/`.", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    md += ["", f"- Model {RUN} (M20, seed 0) on v2 test; threshold T from v2 val: {conf}. Nothing is rescored.",
           "- Four of the 30 tagged failures (tagged_id = id in error_analysis/failures_to_tag/tagging_sheet.csv), "
           "chosen by hand as clear examples of each error type.",
           "- Detection format: class, score, (error type). Missed boxes are ground-truth boxes with no detection.",
           "- hand_tag and hand_note are copied from the tagging sheet; colours in a note refer to the tagging "
           "images, not to this figure (blue = ground truth, orange = detection)."]
    (rep / "f4_failure_examples_compact_data.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", rep / "f4_failure_examples_compact_data.md")


if __name__ == "__main__":
    main()
