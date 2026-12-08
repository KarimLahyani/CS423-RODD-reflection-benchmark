#!/usr/bin/env python3
"""
analysis/detector_v2/m20_vs_m10.py

What the real/reflected output costs and buys, on v2 TEST (scored once, thresholds fixed on v2 val).

Part 1, cost: mAP_c (category only, IoU 0.50:0.95) and AP50_c of M20 (R3, 3 seeds) against M10 (R4, seed 0),
  overall and per category. Read from the score.py JSONs in results/detector_v2/scores/.
  M10 has one seed, so M20 is shown both as mean +- SD over seeds 0-2 and as seed 0 alone.

Part 2, buy: share of GT boxes that a model DETECTS AS AN OBJECT (right category, IoU >= 0.5,
  score >= T), split by the GT box's nature (real / reflected).
  - M10 at T = its val threshold (results/detector_v2/m10_threshold__r4_v2_s0_p50__v2_val.json).
    Its reflected share = how often a system without a nature output reports a reflection as an object.
  - M20 seeds 0-2 at their val thresholds (score JSON 'conf'), detections collapsed to id % 10, for
    comparison; for M20 we also count how many of those detected reflected boxes carry the
    'reflected' label (i.e. the nature output would let a user drop them).
  Matching rule = evaluation/score.py compute_pr_at_threshold (per image, detections by descending
  score, stable sort; each takes the unmatched GT box of the same id with the highest IoU, if >= 0.5),
  re-implemented here only to know WHICH GT box was matched. The script asserts that its TP/FP/FN
  totals equal those of score.py's own function on the same input.

Writes results/detector_v2/m20_vs_m10/:
  map_c.csv                 overall mAP_c / AP50_c per model
  map_c_per_category.csv    per-category mAP_c: M20 mean, SD, seed 0, M10, difference
  detected_share.csv        per model: GT boxes detected as objects, real and reflected
  detected_share_per_category.csv   same per category (M10 and M20 seed 0)
  m20_vs_m10.json                   everything above plus thresholds and input hashes

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/m20_vs_m10.py
"""

import collections
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evaluation"))
from score import compute_iou, compute_pr_at_threshold, evaluate_coco  # noqa: E402

RES = ROOT / "results" / "detector_v2"
OUT = RES / "m20_vs_m10"
GT_PATH = ROOT / "datasets" / "gt" / "v2_test.json"
M20 = ["r3_v2_s0_p50", "r3_v2_s1_p50", "r3_v2_s2_p50"]
M10 = "r4_v2_s0_p50"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def match(gt_by_img, dets_by_img, t):
    """score.py's matching rule; returns the set of matched GT (image_id, index) and TP/FP totals."""
    matched, tp, fp = set(), 0, 0
    for img in sorted(set(gt_by_img) | set(dets_by_img)):
        gts = gt_by_img.get(img, [])
        used = set()
        ds = [d for d in dets_by_img.get(img, []) if d["score"] >= t]
        ds.sort(key=lambda d: d["score"], reverse=True)
        for d in ds:
            best_iou, best = -1.0, -1
            for i, g in enumerate(gts):
                if i in used or g["category_id"] != d["category_id"]:
                    continue
                iou = compute_iou(d["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou, best = iou, i
            if best_iou >= 0.5:
                used.add(best)
                matched.add((img, best, d["nature_label"]))
                tp += 1
            else:
                fp += 1
    return matched, tp, fp


def detected_share(gt, dets, t, cat_names):
    """GT ids collapsed to id % 10; detections collapsed to id % 10 (M10 ids are already 0-9)."""
    img_id = {im["file_name"]: im["id"] for im in gt["images"]}
    gt_by_img = collections.defaultdict(list)
    gt_nature = {}
    for a in gt["annotations"]:
        lst = gt_by_img[a["image_id"]]
        gt_nature[(a["image_id"], len(lst))] = a["category_id"] // 10
        lst.append({"category_id": a["category_id"] % 10, "bbox": a["bbox"], "cat": a["category_id"] % 10})
    dets_by_img = collections.defaultdict(list)
    for d in dets:
        dets_by_img[img_id[d["file_name"]]].append({
            "category_id": d["category_id"] % 10, "bbox": d["bbox"], "score": d["score"],
            "nature_label": d["category_id"] // 10})

    matched, tp, fp = match(gt_by_img, dets_by_img, t)
    # check against score.py's own function (all ids < 10 -> everything in its "real" bucket)
    ref = compute_pr_at_threshold(gt_by_img, dets_by_img, t)["real"]
    n_gt = sum(len(v) for v in gt_by_img.values())
    assert (ref["TP"], ref["FP"], ref["FN"]) == (tp, fp, n_gt - tp), (ref, tp, fp)

    tot = collections.Counter()
    det = collections.Counter()
    det_labelled_refl = collections.Counter()
    for (img, i), nat in gt_nature.items():
        c = gt_by_img[img][i]["cat"]
        tot[nat] += 1
        tot[(nat, c)] += 1
    for img, i, label in matched:
        nat = gt_nature[(img, i)]
        c = gt_by_img[img][i]["cat"]
        det[nat] += 1
        det[(nat, c)] += 1
        if label == 1:
            det_labelled_refl[nat] += 1
    return {"tot": tot, "det": det, "det_labelled_refl": det_labelled_refl, "TP": tp, "FP": fp}


def map_c(gt, dets):
    """mAP_c exactly as score.py computes it (GT and detection ids % 10, evaluate_coco from score.py)."""
    img_id = {im["file_name"]: im["id"] for im in gt["images"]}
    anns = [dict(a, category_id=a["category_id"] % 10) for a in gt["annotations"]]
    dt = [{"bbox": d["bbox"], "category_id": d["category_id"] % 10, "file_name": d["file_name"],
           "image_id": img_id[d["file_name"]], "score": float(d["score"])} for d in dets]
    cats = [{"id": i, "name": f"cat_{i}"} for i in range(10)]
    return evaluate_coco(gt["images"], anns, dt, cats, sorted({a["category_id"] for a in anns}))


def drop_collapsed(dets):
    """Per photo and category (id % 10), detections by descending score: drop a detection whose box has
    IoU > 0.7 with an already kept detection of the same category and the OTHER nature (score.py's
    'collapsed pair' definition). Same-nature overlaps are left alone (M10 has those too)."""
    groups = collections.defaultdict(list)
    for d in dets:
        groups[(d["file_name"], d["category_id"] % 10)].append(d)
    keep, dropped = [], 0
    for lst in groups.values():
        kept = []
        for d in sorted(lst, key=lambda x: x["score"], reverse=True):
            if any(k["category_id"] // 10 != d["category_id"] // 10 and compute_iou(k["bbox"], d["bbox"]) > 0.7
                   for k in kept):
                dropped += 1
            else:
                kept.append(d)
        keep += kept
    return keep, dropped


def collapsed_pair_diagnostic(gt, sc, m10_map):
    """mAP_c of each M20 seed with and without the lower-scoring member of each collapsed pair.
    DIAGNOSTIC ONLY: not an official score; the official test scores stay those of score.py."""
    rows = []
    for r in M20:
        dets = load_json(RES / "detections" / f"{r}__v2_test.json")
        assert sha(RES / "detections" / f"{r}__v2_test.json") == sc[r]["dets_sha256"]
        base = map_c(gt, dets)
        official = sc[r]["metrics"]["c"]["mAP"]
        assert abs(base["mAP"] - official) < 1e-12, f"{r}: recomputed mAP_c {base['mAP']} != score.py {official}"
        kept, dropped = drop_collapsed(dets)
        new = map_c(gt, kept)
        gain = new["mAP"] - official
        gap = m10_map - official
        cp = sc[r]["collapsed_pairs"]
        rows.append({"run": r, "pairs_all_scores": cp["all"]["pairs"], "images_with_pairs": cp["all"]["images_with_pairs"],
                     "pairs_at_conf": cp["at_conf"]["pairs"], "detections": len(dets), "detections_dropped": dropped,
                     "mAP_c_official": official, "mAP_c_without_collapsed": new["mAP"], "gain": gain,
                     "AP50_c_official": sc[r]["metrics"]["c"]["AP50"], "AP50_c_without_collapsed": new["AP50"],
                     "gap_M10_minus_run": gap, "share_of_gap_from_collapsed": gain / gap if gap > 0 else ""})
    g = [x["gain"] for x in rows]
    gaps = [x["gap_M10_minus_run"] for x in rows]
    rows.append({"run": "mean of 3 seeds", "pairs_all_scores": "", "images_with_pairs": "", "pairs_at_conf": "",
                 "detections": "", "detections_dropped": "", "mAP_c_official": statistics.mean(x["mAP_c_official"] for x in rows),
                 "mAP_c_without_collapsed": statistics.mean(x["mAP_c_without_collapsed"] for x in rows),
                 "gain": statistics.mean(g), "AP50_c_official": "", "AP50_c_without_collapsed": "",
                 "gap_M10_minus_run": statistics.mean(gaps), "share_of_gap_from_collapsed": statistics.mean(g) / statistics.mean(gaps)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_json(GT_PATH)
    cat_names = {c["id"]: c["name"][:-2] for c in gt["categories"] if c["id"] < 10}  # 'bowlor' -> 'bowl'

    # ---------- Part 1: mAP_c ----------
    sc = {r: load_json(RES / "scores" / f"{r}__v2_test.json") for r in M20 + [M10]}
    for r, s in sc.items():
        assert s["options"]["gt"] == "v2_test.json", r
    m20_map = [sc[r]["metrics"]["c"]["mAP"] for r in M20]
    m20_ap50 = [sc[r]["metrics"]["c"]["AP50"] for r in M20]
    m10_c = sc[M10]["metrics"]["c"]
    overall = [
        {"model": "M20 (R3) mean of 3 seeds", "mAP_c": statistics.mean(m20_map), "mAP_c_sd": statistics.stdev(m20_map),
         "AP50_c": statistics.mean(m20_ap50), "AP50_c_sd": statistics.stdev(m20_ap50)},
        {"model": "M20 (R3) seed 0", "mAP_c": m20_map[0], "mAP_c_sd": "", "AP50_c": m20_ap50[0], "AP50_c_sd": ""},
        {"model": "M10 (R4) seed 0", "mAP_c": m10_c["mAP"], "mAP_c_sd": "", "AP50_c": m10_c["AP50"], "AP50_c_sd": ""},
    ]
    diff_mean = m10_c["mAP"] - statistics.mean(m20_map)
    diff_s0 = m10_c["mAP"] - m20_map[0]

    per_cat = []
    for c in range(10):
        v = [sc[r]["metrics"]["c"]["per_class_mAP"][str(c)] for r in M20]
        m10v = m10_c["per_class_mAP"][str(c)]
        per_cat.append({"category": cat_names[c], "M20_mean": statistics.mean(v), "M20_sd": statistics.stdev(v),
                        "M20_seed0": v[0], "M10": m10v, "M10_minus_M20_mean": m10v - statistics.mean(v),
                        "M10_minus_M20_seed0": m10v - v[0]})

    # ---------- Part 1b: how much of the gap could come from collapsed pairs (diagnostic) ----------
    collapsed = collapsed_pair_diagnostic(gt, sc, m10_c["mAP"])

    # ---------- Part 2: detected share ----------
    thr = {r: sc[r]["conf"] for r in M20}
    thr_file = RES / f"m10_threshold__{M10}__v2_val.json"
    thr[M10] = load_json(thr_file)["conf"]
    shares, shares_cat, hashes = [], [], {"gt": sha(GT_PATH)}
    for r in [M10] + M20:
        dpath = RES / "detections" / f"{r}__v2_test.json"
        hashes[r] = sha(dpath)
        assert hashes[r] == sc[r]["dets_sha256"], f"{r}: detections changed since scoring"
        res = detected_share(gt, load_json(dpath), thr[r], cat_names)
        tot, det, lab = res["tot"], res["det"], res["det_labelled_refl"]
        row = {"model": ("M10 (R4)" if r == M10 else "M20 (R3)"), "run": r, "conf": thr[r],
               "real_gt": tot[0], "real_detected": det[0], "real_share": det[0] / tot[0],
               "reflected_gt": tot[1], "reflected_detected": det[1], "reflected_share": det[1] / tot[1]}
        if r != M10:
            row["reflected_detected_labelled_reflected"] = lab[1]
            row["reflected_share_labelled_reflected"] = lab[1] / tot[1]
            row["real_detected_labelled_reflected"] = lab[0]
        else:
            row["reflected_detected_labelled_reflected"] = ""
            row["reflected_share_labelled_reflected"] = ""
            row["real_detected_labelled_reflected"] = ""
        shares.append(row)
        if r in (M10, M20[0]):
            for c in range(10):
                shares_cat.append({"run": r, "category": cat_names[c],
                                   "real_gt": tot[(0, c)], "real_detected": det[(0, c)],
                                   "real_share": det[(0, c)] / tot[(0, c)] if tot[(0, c)] else "",
                                   "reflected_gt": tot[(1, c)], "reflected_detected": det[(1, c)],
                                   "reflected_share": det[(1, c)] / tot[(1, c)] if tot[(1, c)] else ""})

    def write_csv(name, rows):
        with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    write_csv("map_c.csv", overall)
    write_csv("map_c_per_category.csv", per_cat)
    write_csv("collapsed_pairs_diagnostic.csv", collapsed)
    write_csv("detected_share.csv", shares)
    write_csv("detected_share_per_category.csv", shares_cat)
    (OUT / "m20_vs_m10.json").write_text(json.dumps({
        "split": "v2_test", "note": "test scored once; thresholds fixed on v2 val",
        "thresholds": thr, "map_c": overall, "M10_minus_M20_mean_mAP_c": diff_mean,
        "M10_minus_M20_seed0_mAP_c": diff_s0, "map_c_per_category": per_cat,
        "detected_share": shares, "detected_share_per_category": shares_cat, "sha256": hashes,
        "collapsed_pairs_diagnostic": collapsed,
        "collapsed_pairs_note": ("Diagnostic, not an official score: mAP_c recomputed with score.py's evaluate_coco "
                                 "after dropping the lower-scoring detection of each collapsed pair (same category, "
                                 "other nature, IoU > 0.7). score.py and the official test scores are unchanged."),
    }, indent=2), encoding="utf-8")

    # ---------- print ----------
    for o in overall:
        sd = f" +- {o['mAP_c_sd']:.4f}" if o["mAP_c_sd"] != "" else ""
        print(f"{o['model']:26s} mAP_c={o['mAP_c']:.4f}{sd}  AP50_c={o['AP50_c']:.4f}")
    print(f"M10 - M20(mean) = {diff_mean:+.4f}   M10 - M20(seed 0) = {diff_s0:+.4f}")
    print("per category mAP_c (M20 mean / M10 / diff):")
    for p in per_cat:
        print(f"  {p['category']:9s} {p['M20_mean']:.3f}+-{p['M20_sd']:.3f}  {p['M10']:.3f}  {p['M10_minus_M20_mean']:+.3f}")
    print("GT boxes detected as objects (right category, IoU>=0.5, score>=T):")
    for s in shares:
        extra = (f"; of those labelled reflected: {s['reflected_detected_labelled_reflected']}"
                 f" ({s['reflected_share_labelled_reflected']:.3f} of all reflected GT)") if s["run"] != M10 else ""
        print(f"  {s['run']:14s} T={s['conf']}: real {s['real_detected']}/{s['real_gt']}={s['real_share']:.3f}  "
              f"reflected {s['reflected_detected']}/{s['reflected_gt']}={s['reflected_share']:.3f}{extra}")
    print("M10 per category, reflected detected share:")
    for s in shares_cat:
        if s["run"] == M10 and s["reflected_gt"]:
            print(f"  {s['category']:9s} {s['reflected_detected']}/{s['reflected_gt']} = {s['reflected_share']:.3f}")
    # ---------- written summary (summary.md) ----------
    s0 = per_cat
    m = collapsed[-1]
    c0 = collapsed[0]
    m10_share = shares[0]
    lines = [
        "# M20 vs M10: what the real/reflected output costs and buys (v2 test)",
        "",
        "Written by `analysis/detector_v2/m20_vs_m10.py`. v2 test scored once; thresholds fixed on v2 val.",
        "",
        "## Cost: category detection (mAP_c, IoU 0.50:0.95)",
        "",
        "| model | mAP_c | AP50_c |", "|---|---|---|",
        f"| M20 (R3), mean +- SD of seeds 0-2 | {overall[0]['mAP_c']:.4f} +- {overall[0]['mAP_c_sd']:.4f} | "
        f"{overall[0]['AP50_c']:.4f} +- {overall[0]['AP50_c_sd']:.4f} |",
        f"| M20 (R3), seed 0 | {overall[1]['mAP_c']:.4f} | {overall[1]['AP50_c']:.4f} |",
        f"| M10 (R4), seed 0 | {overall[2]['mAP_c']:.4f} | {overall[2]['AP50_c']:.4f} |",
        "",
        f"- M10 minus M20 mean of 3 seeds: {diff_mean:+.4f}.",
        f"- M10 minus M20 seed 0 (same seed, the like-for-like single-seed comparison, since M10 has one seed): "
        f"{diff_s0:+.4f}.",
        f"- Per category, M10 is higher than M20 seed 0 in "
        f"{sum(p['M10_minus_M20_seed0'] > 0 for p in s0)} of 10 categories and higher than the M20 mean in "
        f"{sum(p['M10_minus_M20_mean'] > 0 for p in s0)} of 10 (map_c_per_category.csv).",
        "- M10 has a single seed, so the gap has no error bar of its own; the M20 seed SD is the only spread measured.",
        "",
        "## How much of the gap could come from collapsed pairs (diagnostic)",
        "",
        "A collapsed pair is a real and a reflected M20 detection of the same category on the same object "
        "(IoU > 0.7). After `id % 10` they are two same-class boxes, and the lower-scoring one counts as a false "
        "positive in mAP_c. M10 cannot produce such pairs. Diagnostic: drop the lower-scoring detection of each "
        "pair and recompute mAP_c with score.py's own `evaluate_coco` (the unchanged detections reproduce the "
        "official mAP_c exactly, checked by the script). This is not an official score; score.py and the official "
        "test scores are unchanged.",
        "",
        "| run | pairs (all scores) | detections dropped | mAP_c official | mAP_c without pairs | gain | gap M10-run | share of gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in collapsed:
        sh = f"{x['share_of_gap_from_collapsed']:.1%}" if x["share_of_gap_from_collapsed"] != "" else ""
        lines.append(f"| {x['run']} | {x['pairs_all_scores']} | {x['detections_dropped']} | {x['mAP_c_official']:.4f} | "
                     f"{x['mAP_c_without_collapsed']:.4f} | {x['gain']:+.4f} | {x['gap_M10_minus_run']:+.4f} | {sh} |")
    lines += [
        "",
        f"- Removing collapsed pairs would raise M20's mAP_c by {m['gain']:+.4f} on average "
        f"({c0['gain']:+.4f} for seed 0): about {m['share_of_gap_from_collapsed']:.0%} of the mean gap to M10 "
        f"({c0['share_of_gap_from_collapsed']:.0%} for seed 0). The rest of the gap is not explained by duplicates.",
        "",
        "## Buy: reflected boxes that a system without a nature output reports as objects",
        "",
        f"- M10 at T = {m10_share['conf']} (fixed on v2 val) detects {m10_share['reflected_detected']} of "
        f"{m10_share['reflected_gt']} reflected GT boxes ({m10_share['reflected_share']:.1%}) as ordinary objects "
        f"(right category, IoU >= 0.5), against {m10_share['real_share']:.1%} of real boxes (detected_share.csv).",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nper category M10 - M20 seed 0:", ", ".join(f"{p['category']} {p['M10_minus_M20_seed0']:+.3f}" for p in per_cat))
    print("collapsed-pair diagnostic:")
    for x in collapsed:
        print(f"  {x['run']:16s} dropped={x['detections_dropped']!s:>5} official={x['mAP_c_official']:.4f} "
              f"without={x['mAP_c_without_collapsed']:.4f} gain={x['gain']:+.4f} gap={x['gap_M10_minus_run']:+.4f} "
              f"share={x['share_of_gap_from_collapsed']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
