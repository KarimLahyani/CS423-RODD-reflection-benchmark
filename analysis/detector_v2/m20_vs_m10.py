#!/usr/bin/env python3
"""
analysis/detector_v2/m20_vs_m10.py

Compares M20 (category + real/reflected output) with M10 (category only) on v2 TEST (each run scored
once, thresholds fixed on v2 val).

Part 1, category detection: mAP_c (category only, IoU 0.50:0.95) and AP50_c of M20 (R3) against M10 (R4),
  overall and per category. Read from the score.py JSONs in results/detector_v2/scores/.
  Both models have seeds 0-2: mean +- sample SD, every seed on its own, and the difference per seed.
  M10 seeds 1 and 2 were added after the first test results were known; all seeds are reported.

Part 2, reflected objects: share of GT boxes that a model DETECTS AS AN OBJECT (right category, IoU >= 0.5,
  score >= T), split by the GT box's nature (real / reflected).
  - M10 seeds 0-2, each at its own val threshold (results/detector_v2/m10_threshold__<run>__v2_val.json).
    Its reflected share = how often a system without a nature output reports a reflection as an object.
  - M20 seeds 0-2 at their val thresholds (score JSON 'conf'), detections collapsed to id % 10, for
    comparison; for M20 we also count how many of those detected reflected boxes carry the
    'reflected' label (i.e. the nature output would let a user drop them).
  Matching rule = evaluation/score.py compute_pr_at_threshold (per image, detections by descending
  score, stable sort; each takes the unmatched GT box of the same id with the highest IoU, if >= 0.5),
  re-implemented here only to know WHICH GT box was matched. The script asserts that its TP/FP/FN
  totals equal those of score.py's own function on the same input.

Writes results/detector_v2/m20_vs_m10/:
  map_c.csv                 overall mAP_c / AP50_c: mean and SD per model, then every seed
  map_c_per_category.csv    per-category mAP_c: mean and SD of M20 and M10, difference of the means
  collapsed_pairs_diagnostic.csv   mAP_c of M20 with and without collapsed pairs
  detected_share.csv        per model: GT boxes detected as objects, real and reflected
  detected_share_per_category.csv   same per category, every run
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
M10 = ["r4_v2_s0_p50", "r4_v2_s1_p50", "r4_v2_s2_p50"]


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


def collapsed_pair_diagnostic(gt, sc):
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
        cp = sc[r]["collapsed_pairs"]
        rows.append({"run": r, "pairs_all_scores": cp["all"]["pairs"], "images_with_pairs": cp["all"]["images_with_pairs"],
                     "pairs_at_conf": cp["at_conf"]["pairs"], "detections": len(dets), "detections_dropped": dropped,
                     "mAP_c_official": official, "mAP_c_without_collapsed": new["mAP"], "gain": gain,
                     "AP50_c_official": sc[r]["metrics"]["c"]["AP50"], "AP50_c_without_collapsed": new["AP50"]})
    g = [x["gain"] for x in rows]
    rows.append({"run": "mean of 3 seeds", "pairs_all_scores": "", "images_with_pairs": "", "pairs_at_conf": "",
                 "detections": "", "detections_dropped": "", "mAP_c_official": statistics.mean(x["mAP_c_official"] for x in rows),
                 "mAP_c_without_collapsed": statistics.mean(x["mAP_c_without_collapsed"] for x in rows),
                 "gain": statistics.mean(g), "AP50_c_official": "", "AP50_c_without_collapsed": ""})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_json(GT_PATH)
    cat_names = {c["id"]: c["name"][:-2] for c in gt["categories"] if c["id"] < 10}  # 'bowlor' -> 'bowl'

    # ---------- Part 1: mAP_c ----------
    sc = {r: load_json(RES / "scores" / f"{r}__v2_test.json") for r in M20 + M10}
    for r, s in sc.items():
        assert s["options"]["gt"] == "v2_test.json", r
    ms = statistics.mean, statistics.stdev
    maps = {"M20 (R3)": [sc[r]["metrics"]["c"]["mAP"] for r in M20], "M10 (R4)": [sc[r]["metrics"]["c"]["mAP"] for r in M10]}
    ap50 = {"M20 (R3)": [sc[r]["metrics"]["c"]["AP50"] for r in M20], "M10 (R4)": [sc[r]["metrics"]["c"]["AP50"] for r in M10]}
    overall = [{"model": k, "seed": "mean of 3", "mAP_c": ms[0](maps[k]), "mAP_c_sd": ms[1](maps[k]),
                "AP50_c": ms[0](ap50[k]), "AP50_c_sd": ms[1](ap50[k])} for k in maps]
    overall += [{"model": k, "seed": i, "mAP_c": maps[k][i], "mAP_c_sd": "", "AP50_c": ap50[k][i], "AP50_c_sd": ""}
                for k in maps for i in range(3)]
    m20_mean, m10_mean = overall[0], overall[1]
    diff_mean = m10_mean["mAP_c"] - m20_mean["mAP_c"]
    diff_seed = [b - a for a, b in zip(maps["M20 (R3)"], maps["M10 (R4)"])]

    per_cat = []
    for c in range(10):
        a, b = ([sc[r]["metrics"]["c"]["per_class_mAP"][str(c)] for r in runs] for runs in (M20, M10))
        per_cat.append({"category": cat_names[c], "M20_mean": ms[0](a), "M20_sd": ms[1](a),
                        "M10_mean": ms[0](b), "M10_sd": ms[1](b), "M10_minus_M20_mean": ms[0](b) - ms[0](a)})

    # ---------- Part 1b: collapsed pairs in M20 (diagnostic) ----------
    collapsed = collapsed_pair_diagnostic(gt, sc)

    # ---------- Part 2: detected share ----------
    thr = {r: sc[r]["conf"] for r in M20}
    for r in M10:
        t = load_json(RES / f"m10_threshold__{r}__v2_val.json")
        assert t["run"] == r and t["split"] == "v2_val", r
        thr[r] = t["conf"]
    shares, shares_cat, hashes = [], [], {"gt": sha(GT_PATH)}
    for r in M10 + M20:
        dpath = RES / "detections" / f"{r}__v2_test.json"
        hashes[r] = sha(dpath)
        assert hashes[r] == sc[r]["dets_sha256"], f"{r}: detections changed since scoring"
        res = detected_share(gt, load_json(dpath), thr[r], cat_names)
        tot, det, lab = res["tot"], res["det"], res["det_labelled_refl"]
        row = {"model": ("M10 (R4)" if r in M10 else "M20 (R3)"), "run": r, "conf": thr[r],
               "real_gt": tot[0], "real_detected": det[0], "real_share": det[0] / tot[0],
               "reflected_gt": tot[1], "reflected_detected": det[1], "reflected_share": det[1] / tot[1]}
        if r not in M10:
            row["reflected_detected_labelled_reflected"] = lab[1]
            row["reflected_share_labelled_reflected"] = lab[1] / tot[1]
            row["real_detected_labelled_reflected"] = lab[0]
        else:
            row["reflected_detected_labelled_reflected"] = ""
            row["reflected_share_labelled_reflected"] = ""
            row["real_detected_labelled_reflected"] = ""
        shares.append(row)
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
        "split": "v2_test", "note": ("each run scored once on test; thresholds fixed on v2 val; M10 seeds 1 and 2 were added "
                                      "after the first test results were known, and all three M10 seeds are reported"),
        "thresholds": thr, "map_c": overall, "M10_minus_M20_mean_mAP_c": diff_mean,
        "M10_minus_M20_mAP_c_by_seed": diff_seed, "map_c_per_category": per_cat,
        "detected_share": shares, "detected_share_per_category": shares_cat, "sha256": hashes,
        "collapsed_pairs_diagnostic": collapsed,
        "collapsed_pairs_note": ("Diagnostic, not an official score: mAP_c recomputed with score.py's evaluate_coco "
                                 "after dropping the lower-scoring detection of each collapsed pair (same category, "
                                 "other nature, IoU > 0.7). score.py and the official test scores are unchanged."),
    }, indent=2), encoding="utf-8")

    # ---------- print ----------
    for o in overall:
        sd = f" +- {o['mAP_c_sd']:.4f}" if o["mAP_c_sd"] != "" else ""
        print(f"{o['model']} {o['seed']!s:9s} mAP_c={o['mAP_c']:.4f}{sd}  AP50_c={o['AP50_c']:.4f}")
    print(f"M10 - M20 (means) = {diff_mean:+.4f}; by seed: " + ", ".join(f"{d:+.4f}" for d in diff_seed))
    for q in per_cat:
        print(f"  {q['category']:9s} M20 {q['M20_mean']:.3f}+-{q['M20_sd']:.3f}  M10 {q['M10_mean']:.3f}+-{q['M10_sd']:.3f}"
              f"  {q['M10_minus_M20_mean']:+.3f}")
    for x in shares:
        print(f"  {x['run']:14s} T={x['conf']}: real {x['real_share']:.3f}  reflected {x['reflected_share']:.3f}")

    # ---------- written summary (summary.md) ----------
    curves = {r["run"]: r for r in csv.DictReader(open(RES / "val_curve_summary.csv", encoding="utf-8"))}
    cv = [curves[r] for r in M10]

    def rng(key):
        v = [float(c[key]) for c in cv]
        return f"{min(v):.3f}-{max(v):.3f}"

    def pm(v):
        return f"{ms[0](v):.1%} +- {ms[1](v):.1%}"

    wins = sum(d > 0 for d in diff_seed)
    smaller = abs(diff_mean) < m10_mean["mAP_c_sd"]
    m10s, m20s = shares[:3], shares[3:]
    lines = [
        "# M20 vs M10 on v2 test",
        "",
        "Written by `analysis/detector_v2/m20_vs_m10.py`. Each run scored once on v2 test; thresholds fixed on v2 val.",
        "",
        "M20 has a category and a real/reflected output (20 classes); M10 has the category only (10 classes).",
        "",
        "## Conclusion",
        "",
        (f"- With 3 seeds each, M20 and M10 have about the same mAP_c: {m20_mean['mAP_c']:.3f} +- {m20_mean['mAP_c_sd']:.3f} "
         f"against {m10_mean['mAP_c']:.3f} +- {m10_mean['mAP_c_sd']:.3f}. These runs show no measurable cost of the "
         "real/reflected output for category detection." if smaller else
         f"- mAP_c: M20 {m20_mean['mAP_c']:.3f} +- {m20_mean['mAP_c_sd']:.3f}, M10 {m10_mean['mAP_c']:.3f} +- "
         f"{m10_mean['mAP_c_sd']:.3f}."),
        f"- Seed 0 alone is not representative: there M10 is {diff_seed[0]:+.3f} against M20, while for seeds 1 and 2 the "
        f"difference is {diff_seed[1]:+.3f} and {diff_seed[2]:+.3f}.",
        "- Three seeds per model is few: not finding a difference does not prove that there is none.",
        "",
        "## Category detection (mAP_c, IoU 0.50:0.95)",
        "",
        "| model | mAP_c | AP50_c |", "|---|---|---|",
    ]
    for o in overall:
        if o["mAP_c_sd"] != "":
            lines.append(f"| {o['model']}, mean +- SD of seeds 0-2 | {o['mAP_c']:.4f} +- {o['mAP_c_sd']:.4f} | "
                         f"{o['AP50_c']:.4f} +- {o['AP50_c_sd']:.4f} |")
        else:
            lines.append(f"| {o['model']}, seed {o['seed']} | {o['mAP_c']:.4f} | {o['AP50_c']:.4f} |")
    lines += [
        "",
        f"- Difference of the means (M10 minus M20): {diff_mean:+.4f}. This is {'smaller' if smaller else 'larger'} than the SD of the "
        f"M10 seeds ({m10_mean['mAP_c_sd']:.4f})"
        + (", so these runs do not show a difference in mAP_c between the two models." if smaller else "."),
        "- By seed (M10 minus M20): " + ", ".join(f"seed {i} only {d:+.4f}" for i, d in enumerate(diff_seed))
        + f". M10 is higher for {wins} of 3 seeds, M20 for {3 - wins} of 3.",
        f"- Per category (means of 3 seeds), M10 is higher in {sum(q['M10_minus_M20_mean'] > 0 for q in per_cat)} and M20 in "
        f"{sum(q['M10_minus_M20_mean'] < 0 for q in per_cat)} of 10 categories (map_c_per_category.csv).",
        "",
        "## About the M10 seeds",
        "",
        "- Seeds 1 and 2 were trained and scored after the first test results (M20 seeds 0-2 and M10 seed 0) were known. "
        "Settings, checkpoint rule (best.pt) and threshold rule are the same, the thresholds were fixed on v2 val before "
        "their test scoring, and all three M10 seeds are reported.",
    ]
    lines += [f"- {c['run']}: best.pt is the epoch-1 model (val mAP50-95 {float(c['best']):.3f}). It was kept because every "
              "run uses best.pt." for c in cv if c["best_epoch"] == "1"]
    lines += [
        f"- For M10, epoch 1 is already close to the best epoch on v2 val (mAP50-95, Ultralytics; ranges over the 3 seeds): "
        f"{rng('epoch_1')} at epoch 1 against {rng('best')} at the best epoch. In between it drops to {rng('lowest')} "
        f"(epochs {min(int(c['lowest_epoch']) for c in cv)}-{max(int(c['lowest_epoch']) for c in cv)}) and recovers; from "
        f"epoch 20 on it stays between {min(float(c['min_epoch_20_on']) for c in cv):.3f} and "
        f"{max(float(c['max_epoch_20_on']) for c in cv):.3f}. Small val differences therefore decide which epoch becomes "
        "best.pt (val_curve_summary.csv).",
        "",
        "## Collapsed pairs in M20 (diagnostic)",
        "",
        "A collapsed pair is a real and a reflected M20 detection of the same category on the same object "
        "(IoU > 0.7). After `id % 10` they are two same-class boxes, and the lower-scoring one counts as a false "
        "positive in mAP_c. M10 cannot produce such pairs. Diagnostic: drop the lower-scoring detection of each "
        "pair and recompute mAP_c with score.py's own `evaluate_coco` (the unchanged detections reproduce the "
        "official mAP_c exactly, checked by the script). This is not an official score; score.py and the official "
        "test scores are unchanged.",
        "",
        "| run | pairs (all scores) | detections dropped | mAP_c official | mAP_c without pairs | gain |",
        "|---|---|---|---|---|---|",
    ]
    for x in collapsed:
        lines.append(f"| {x['run']} | {x['pairs_all_scores']} | {x['detections_dropped']} | {x['mAP_c_official']:.4f} | "
                     f"{x['mAP_c_without_collapsed']:.4f} | {x['gain']:+.4f} |")
    lines += [
        "",
        f"- Without collapsed pairs, M20's mAP_c would change by {collapsed[-1]['gain']:+.4f} on average, against an SD of "
        f"{m20_mean['mAP_c_sd']:.4f} between its seeds: the duplicates hardly affect mAP_c.",
        "",
        "## Reflected objects: detected, and labelled as reflected",
        "",
        "Share of GT boxes detected as objects (right category, IoU >= 0.5, score >= the run's T from v2 val):",
        "",
        "| run | T | real | reflected | reflected and labelled 'reflected' |", "|---|---|---|---|---|",
    ]
    for x in shares:
        lab = x["reflected_share_labelled_reflected"]
        lines.append(f"| {x['run']} | {x['conf']} | {x['real_share']:.1%} | {x['reflected_share']:.1%} | "
                     f"{'no nature output' if lab == '' else f'{lab:.1%}'} |")
    for name, grp in (("M10", m10s), ("M20", m20s)):
        lab = pm([x["reflected_share_labelled_reflected"] for x in grp]) if name == "M20" else "no nature output"
        lines.append(f"| {name} mean +- SD | | {pm([x['real_share'] for x in grp])} | "
                     f"{pm([x['reflected_share'] for x in grp])} | {lab} |")
    refl_det = sum(x["reflected_detected"] for x in m20s)
    refl_lab = sum(x["reflected_detected_labelled_reflected"] for x in m20s)
    lines += [
        "",
        "- M10 reports every reflected object it detects as an ordinary object, because it has no real/reflected output.",
        f"- M20 also labels its detections: {refl_lab / refl_det:.0%} of the reflected objects it detects are labelled "
        f"reflected (3 seeds together, {refl_lab} of {refl_det}); the rest are labelled real.",
        "- v2 test has no image with both a real and a reflected object, and no phone photo with a real object, so this "
        "does not show that M20 recognises reflections as such.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
