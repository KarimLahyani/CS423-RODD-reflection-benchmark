#!/usr/bin/env python3
"""
analysis/detector_v2/error_analysis_failures_to_tag.py

Draws a random sample of 30 failures of r3_v2_s0_p50 on v2 TEST (at its val threshold) and writes a
tagging sheet. The tags themselves are filled in BY HAND (Ahmad), not by this script.

Sample (fixed random seed 0, at most one failure per image), from error_analysis_common.classify:
  8 wrong_nature, 6 wrong_category, 10 missed, 6 extra (poor_box or background)

Each image shows: GREEN = the ground-truth box of the failure, RED = the detection of the failure
(label and score), thin GREY = the other GT boxes of the image. Images are shrunk to at most 900 px.

Writes results/detector_v2/error_analysis/failures_to_tag/:
  fNN_<type>.jpg       30 images
  tagging_sheet.csv    one row per failure; fill in the columns tag, second_tag, note
  README.md            the allowed tags

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/error_analysis_failures_to_tag.py
Re-running refuses to overwrite a sheet that already has tags in it.
"""

import csv
import random

from PIL import Image, ImageDraw, ImageFont

from error_analysis_common import OUT, RES, ROOT, class_names, classify, load_json, session_of

RUN = "r3_v2_s0_p50"
QUOTA = [("wrong_nature", 8), ("wrong_category", 6), ("missed", 10), ("extra", 6)]
TAGS = ["mirror", "glass_or_window", "water", "curved_surface", "identical_objects", "small_object", "other"]
DIR = OUT / "failures_to_tag"


def main():
    sheet = DIR / "tagging_sheet.csv"
    if sheet.exists() and any(r.get("tag") for r in csv.DictReader(open(sheet, encoding="utf-8"))):
        raise SystemExit(f"{sheet} already has tags; not overwriting")
    gt = load_json(ROOT / "datasets" / "gt" / "v2_test.json")
    names = class_names(gt)
    fn_of = {im["id"]: im["file_name"] for im in gt["images"]}
    T = load_json(RES / "scores" / f"{RUN}__v2_val.json")["conf"]
    pairs, extras, missed = classify(gt, load_json(RES / "detections" / f"{RUN}__v2_test.json"), T)

    pools = {
        "wrong_nature": [{"type": "wrong_nature", "gt": p["gt"], "det": p["det"], "iou": p["iou"]}
                         for p in pairs if p["type"] == "wrong_nature"],
        "wrong_category": [{"type": "wrong_category", "gt": p["gt"], "det": p["det"], "iou": p["iou"]}
                           for p in pairs if p["type"] == "wrong_category"],
        "missed": [{"type": "missed", "gt": g, "det": None, "iou": None} for g in missed],
        "extra": [{"type": e["type"], "gt": None, "det": e["det"], "iou": e["best_iou"]}
                  for e in extras if e["type"] in ("poor_box", "background")],
    }
    rng = random.Random(0)
    used_images, chosen = set(), []
    for key, n in QUOTA:
        pool = sorted(pools[key], key=lambda f: (f["gt"] or f["det"]).get("file_name") or fn_of[f["gt"]["image_id"]])
        rng.shuffle(pool)
        k = 0
        for f in pool:
            fn = f["det"]["file_name"] if f["det"] else fn_of[f["gt"]["image_id"]]
            if fn in used_images:
                continue
            used_images.add(fn)
            f["file_name"] = fn
            chosen.append(f)
            k += 1
            if k == n:
                break

    DIR.mkdir(parents=True, exist_ok=True)
    gt_by_fn = {}
    for a in gt["annotations"]:
        gt_by_fn.setdefault(fn_of[a["image_id"]], []).append(a)
    rows = []
    for i, f in enumerate(chosen, 1):
        im = Image.open(ROOT / "RODD" / "images" / f["file_name"]).convert("RGB")
        orig_w, orig_h = im.size
        lw = max(2, im.width // 200)
        dr = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=max(16, orig_w // 35))

        def label(xy, text, color):
            l, t, r, b = dr.textbbox(xy, text, font=font)
            dr.rectangle([l - 3, t - 3, r + 3, b + 3], fill=color)
            dr.text(xy, text, fill=(0, 0, 0), font=font)
        for a in gt_by_fn.get(f["file_name"], []):
            x, y, w, h = a["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline=(160, 160, 160), width=max(1, lw // 2))
        if f["gt"]:
            x, y, w, h = f["gt"]["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline=(0, 230, 0), width=lw)
            label((x + 4, max(0, y - font.size - 6)), "GT " + names[f["gt"]["category_id"]], (0, 230, 0))
        if f["det"]:
            x, y, w, h = f["det"]["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=lw)
            label((x + 4, min(orig_h - font.size - 6, y + h + 6)), f"{names[f['det']['category_id']]} {f['det']['score']:.2f}", (255, 80, 80))
        im.thumbnail((900, 900))
        out_name = f"f{i:02d}_{f['type']}.jpg"
        im.save(DIR / out_name, quality=85)
        gb = f["gt"]["bbox"] if f["gt"] else None
        rows.append({
            "id": f"f{i:02d}", "image": out_name, "file_name": f["file_name"], "session": session_of(f["file_name"]),
            "error_type": f["type"],
            "gt_class": names[f["gt"]["category_id"]] if f["gt"] else "",
            "det_class": names[f["det"]["category_id"]] if f["det"] else "",
            "det_score": f"{f['det']['score']:.3f}" if f["det"] else "",
            "iou": f"{f['iou']:.2f}" if f["iou"] is not None else "",
            "gt_box_area_share": f"{gb[2] * gb[3] / (orig_w * orig_h):.4f}" if gb else "",
            "tag": "", "second_tag": "", "note": "",
        })
    with open(sheet, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (DIR / "README.md").write_text(
        "# Failures to tag (error analysis)\n\n"
        f"30 failures of {RUN} on v2 test at T = {T}, sampled by `analysis/detector_v2/error_analysis_failures_to_tag.py`.\n"
        "GREEN = ground-truth box of the failure, RED = detection (class, score), GREY = other GT boxes.\n\n"
        "Fill in `tagging_sheet.csv`: `tag` (required) and `second_tag` (optional), one of:\n\n"
        + "\n".join(f"- `{t}`" for t in TAGS)
        + "\n\nUse `note` for anything else (for example a suspected label error).\n", encoding="utf-8")
    for r in rows:
        print(f"{r['id']} {r['error_type']:14s} gt={r['gt_class']:11s} det={r['det_class']:11s} "
              f"{r['session']:8s} {r['file_name']}")
    print(f"wrote {len(rows)} images and {sheet}")


if __name__ == "__main__":
    main()
