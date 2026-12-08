#!/usr/bin/env python3
"""
analysis/detector_v2/error_analysis.py

Error analysis of R3 (M20) on v2 TEST, seed 0 (r3_v2_s0_p50), at its threshold T fixed on v2 val,
plus two checks on v2 VAL (labelled as validation-set results: v2 val was used for early stopping
and for choosing T).

Error types (error_analysis_common.classify): correct / wrong_nature / wrong_category / missed /
extra = duplicate + poor_box + background.

Outputs in results/detector_v2/error_analysis/:
  checks.json                     session mapping check; images with both natures per v2 split
  error_counts.csv                error types, overall and by GT nature / detection nature
  confusion_20x20.csv             matched pairs (correct + wrong_nature + wrong_category): rows GT, cols det
  nature_2x2_per_category.csv     per category: GT real/refl x detected real/refl (matched pairs only)
  chair_reflected.csv / .json     chair-reflected per split and session: what happens to the GT boxes,
                                  image orientation, per-class AP50 (score.py) on val and test
  sess00/                         image lists, score.py JSONs, labelled-reflected shares (v2 val)
  sess00_nature.csv               mAP_n (score.py) on sess_00 vs rest of v2 val, and share of real
                                  sess_00 boxes the model labels 'reflected' (seeds 0, 1, 2)

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/error_analysis.py
"""

import collections
import csv
import json
import statistics
import subprocess
import sys

from error_analysis_common import (OUT, RES, ROOT, check_sessions, class_names, classify, load_json, session_of)

RUN = "r3_v2_s0_p50"
SEEDS = ["r3_v2_s0_p50", "r3_v2_s1_p50", "r3_v2_s2_p50"]
GT_DIR = ROOT / "datasets" / "gt"
EXTRA = ("duplicate", "poor_box", "background")


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def nat(c):
    return "real" if c < 10 else "refl"


def both_natures(gt):
    by = collections.defaultdict(set)
    for a in gt["annotations"]:
        by[a["image_id"]].add(a["category_id"] // 10)
    return sum(1 for s in by.values() if len(s) == 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt_test, gt_val = load_json(GT_DIR / "v2_test.json"), load_json(GT_DIR / "v2_val.json")
    names = class_names(gt_test)
    score_test = {r: load_json(RES / "scores" / f"{r}__v2_test.json") for r in SEEDS}
    score_val = {r: load_json(RES / "scores" / f"{r}__v2_val.json") for r in SEEDS}
    T = {r: score_val[r]["conf"] for r in SEEDS}
    for r in SEEDS:
        assert score_test[r]["conf"] == T[r], f"{r}: test was not scored with the val threshold"

    # ---------- checks ----------
    sess_counts = check_sessions()
    checks = {"session_mapping": "all sessions match sessions.csv image counts and splits",
              "images_per_session": dict(sess_counts),
              "images_with_both_natures": {"v2_val": both_natures(gt_val), "v2_test": both_natures(gt_test)},
              "run": RUN, "threshold": T[RUN]}
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(f"images with both a real and a reflected box: val {checks['images_with_both_natures']['v2_val']}, "
          f"test {checks['images_with_both_natures']['v2_test']}")

    # ---------- classify test, seed 0 ----------
    dets = load_json(RES / "detections" / f"{RUN}__v2_test.json")
    pairs, extras, missed = classify(gt_test, dets, T[RUN])
    pr = score_test[RUN]["pr"]
    n_correct = sum(p["type"] == "correct" for p in pairs)
    assert n_correct == pr["real"]["TP"] + pr["reflected"]["TP"], "pass 1 differs from score.py TP"
    n_det = sum(d["score"] >= T[RUN] for d in dets)
    assert len(pairs) + len(extras) == n_det and len(pairs) + len(missed) == len(gt_test["annotations"])

    # error counts, split by GT nature (for GT-side types) and detection nature (for det-side types)
    cnt = collections.Counter()
    for p in pairs:
        cnt[(p["type"], nat(p["gt"]["category_id"]), "gt")] += 1
        cnt[(p["type"], nat(p["det"]["category_id"]), "det")] += 1
    for g in missed:
        cnt[("missed", nat(g["category_id"]), "gt")] += 1
    for e in extras:
        cnt[(e["type"], nat(e["det"]["category_id"]), "det")] += 1
    rows = []
    for typ, side in [("correct", "gt"), ("wrong_nature", "gt"), ("wrong_category", "gt"), ("missed", "gt"),
                      ("duplicate", "det"), ("poor_box", "det"), ("background", "det")]:
        r_, f_ = cnt[(typ, "real", side)], cnt[(typ, "refl", side)]
        rows.append({"error_type": typ, "split_by": f"{'GT' if side == 'gt' else 'detection'} nature",
                     "real": r_, "reflected": f_, "total": r_ + f_})
    ex = {k: sum(r[k] for r in rows if r["error_type"] in EXTRA) for k in ("real", "reflected", "total")}
    rows.append({"error_type": "extra (duplicate+poor_box+background)", "split_by": "detection nature", **ex})
    # wrong nature broken down: real->refl and refl->real
    wn = collections.Counter((nat(p["gt"]["category_id"]), nat(p["det"]["category_id"]))
                             for p in pairs if p["type"] == "wrong_nature")
    rows.append({"error_type": "wrong_nature: real GT labelled reflected", "split_by": "", "real": wn[("real", "refl")],
                 "reflected": "", "total": wn[("real", "refl")]})
    rows.append({"error_type": "wrong_nature: reflected GT labelled real", "split_by": "", "real": "",
                 "reflected": wn[("refl", "real")], "total": wn[("refl", "real")]})
    write_csv(OUT / "error_counts.csv", rows)
    print(f"\n{RUN} on v2 test, T={T[RUN]}: {len(gt_test['annotations'])} GT boxes, {n_det} detections")
    for r in rows:
        print(f"  {r['error_type']:42s} real={r['real']!s:>5} refl={r['reflected']!s:>5} total={r['total']}")

    # confusion 20x20 (matched pairs) and 2x2 per category
    conf = collections.Counter((p["gt"]["category_id"], p["det"]["category_id"]) for p in pairs)
    miss_c = collections.Counter(g["category_id"] for g in missed)
    crow = []
    for g in range(20):
        row = {"gt \\ det": names[g]}
        row.update({names[d]: conf[(g, d)] for d in range(20)})
        row["missed"] = miss_c[g]
        crow.append(row)
    ext_c = collections.Counter(e["det"]["category_id"] for e in extras)
    crow.append({"gt \\ det": "extra (no GT)", **{names[d]: ext_c[d] for d in range(20)}, "missed": ""})
    write_csv(OUT / "confusion_20x20.csv", crow)

    two = []
    for c in range(10):
        r = {"category": names[c].split("-")[0]}
        for gn, gi in (("real", c), ("refl", c + 10)):
            for dn, di in (("real", c), ("refl", c + 10)):
                r[f"gt_{gn}__det_{dn}"] = conf[(gi, di)]
        r["real_gt_labelled_refl_share"] = (r["gt_real__det_refl"] / (r["gt_real__det_real"] + r["gt_real__det_refl"])
                                            if r["gt_real__det_real"] + r["gt_real__det_refl"] else "")
        r["refl_gt_labelled_real_share"] = (r["gt_refl__det_real"] / (r["gt_refl__det_real"] + r["gt_refl__det_refl"])
                                            if r["gt_refl__det_real"] + r["gt_refl__det_refl"] else "")
        two.append(r)
    write_csv(OUT / "nature_2x2_per_category.csv", two)
    print("\nnature 2x2 per category (matched boxes; GT real->det real/refl | GT refl->det real/refl):")
    for r in two:
        print(f"  {r['category']:9s} {r['gt_real__det_real']:5d} {r['gt_real__det_refl']:4d} | "
              f"{r['gt_refl__det_real']:4d} {r['gt_refl__det_refl']:5d}")

    # ---------- chair-reflected ----------
    src = {}  # image dims from the original files (train images are not in the GT files)
    for f in ("instances_train2017.json", "instances_val2017.json"):
        for im in load_json(ROOT / "RODD" / "annotations" / f)["images"]:
            src[im["file_name"]] = (im["width"], im["height"])
    split = {r["file_name"]: r["split"] for r in csv.DictReader(open(ROOT / "data_prep/splits/v2/split.csv"))}
    chair_rows = []
    # orientation of chair-reflected images per split and session (all three splits, from annotations)
    boxes18 = collections.defaultdict(lambda: collections.Counter())
    imgs18 = collections.defaultdict(set)
    for f in ("instances_train2017.json", "instances_val2017.json"):
        d = load_json(ROOT / "RODD" / "annotations" / f)
        fn = {im["id"]: im["file_name"] for im in d["images"]}
        seen = set()
        for a in d["annotations"]:
            name = fn[a["image_id"]]
            if a["category_id"] == 18 and name in split and (name, tuple(a["bbox"])) not in seen:
                seen.add((name, tuple(a["bbox"])))
                w, h = src[name]
                boxes18[(split[name], session_of(name))]["portrait" if h > w else "landscape"] += 1
                imgs18[(split[name], session_of(name))].add(name)

    def outcome(gt, det_file, t, label):
        ps, ex, ms = classify(gt, load_json(det_file), t)
        per = collections.defaultdict(collections.Counter)
        fn_of = {im["id"]: im["file_name"] for im in gt["images"]}
        imgs = collections.defaultdict(set)  # images that contain at least one chair-refl GT box
        for a in gt["annotations"]:
            if a["category_id"] == 18:
                imgs[session_of(fn_of[a["image_id"]])].add(a["image_id"])
        for p in ps:
            if p["gt"]["category_id"] == 18:
                k = p["type"] if p["type"] == "correct" else f"labelled {names[p['det']['category_id']]}"
                per[session_of(fn_of[p["gt"]["image_id"]])][k] += 1
        for g in ms:
            if g["category_id"] == 18:
                per[session_of(fn_of[g["image_id"]])]["missed"] += 1
        # detections labelled chair-refl: where do they land?
        lab18 = collections.Counter()
        for p in ps:
            if p["det"]["category_id"] == 18:
                lab18[p["type"] if p["type"] == "correct" else f"on {names[p['gt']['category_id']]}"] += 1
        for e in ex:
            if e["det"]["category_id"] == 18:
                lab18[e["type"]] += 1
        return per, lab18, imgs

    chair_json = {"run": RUN, "threshold": T[RUN], "per_class_AP50": {}, "outcomes": {}, "dets_labelled_chair_refl": {}}
    for split_name, gt, sc in (("val", gt_val, score_val[RUN]), ("test", gt_test, score_test[RUN])):
        ap = sc["metrics"]["cn"]["per_class_AP50"]
        chair_json["per_class_AP50"][split_name] = {"chair-real": ap.get("8"), "chair-refl": ap.get("18")}
        per, lab18, imgs = outcome(gt, RES / "detections" / f"{RUN}__v2_{split_name}.json", T[RUN], split_name)
        chair_json["outcomes"][split_name] = {s: dict(c) for s, c in per.items()}
        chair_json["dets_labelled_chair_refl"][split_name] = dict(lab18)
        for s, c in sorted(per.items()):
            o = boxes18[(split_name, s)]
            chair_rows.append({"split": split_name, "session": s, "images": len(imgs[s]), "gt_boxes": sum(c.values()),
                               "correct": c["correct"], "missed": c["missed"],
                               "labelled_other": "; ".join(f"{k[9:]}:{v}" for k, v in sorted(c.items())
                                                           if k.startswith("labelled")),
                               "portrait_boxes": o["portrait"], "landscape_boxes": o["landscape"]})
    train_imgs = {s: len(v) for (sp, s), v in imgs18.items() if sp == "train"}
    for (sp, s), o in sorted(boxes18.items()):
        if sp == "train":
            chair_rows.append({"split": "train", "session": s, "images": train_imgs[s], "gt_boxes": sum(o.values()), "correct": "",
                               "missed": "", "labelled_other": "", "portrait_boxes": o["portrait"],
                               "landscape_boxes": o["landscape"]})
    for sp in ("train", "val", "test"):
        rs = [r for r in chair_rows if r["split"] == sp]
        tot = {"split": sp, "session": "ALL", "images": sum(r["images"] for r in rs), "gt_boxes": sum(r["gt_boxes"] for r in rs)}
        for k in ("correct", "missed"):
            tot[k] = sum(r[k] for r in rs) if sp != "train" else ""
        other = collections.Counter()
        for r in rs:
            for part in filter(None, r["labelled_other"].split("; ")):
                k, v = part.rsplit(":", 1)
                other[k] += int(v)
        tot["labelled_other"] = "; ".join(f"{k}:{v}" for k, v in sorted(other.items()))
        tot["portrait_boxes"] = sum(r["portrait_boxes"] for r in rs)
        tot["landscape_boxes"] = sum(r["landscape_boxes"] for r in rs)
        chair_rows.append(tot)
    for r in chair_rows:
        if r["split"] != "train":
            assert r["correct"] + r["missed"] + sum(int(x.rsplit(":", 1)[1]) for x in filter(None, r["labelled_other"].split("; "))) == r["gt_boxes"]
    write_csv(OUT / "chair_reflected.csv", chair_rows)
    (OUT / "chair_reflected.json").write_text(json.dumps(chair_json, indent=2), encoding="utf-8")
    print(f"\nchair AP50 (score.py, {RUN}): {chair_json['per_class_AP50']}")
    print("chair-reflected GT boxes by split and session:")
    for r in chair_rows:
        print(f"  {r['split']:5s} {r['session']:8s} images={r['images']:4d} boxes={r['gt_boxes']:4d} correct={r['correct']!s:>4} "
              f"missed={r['missed']!s:>4} other=[{r['labelled_other']}] portrait={r['portrait_boxes']} "
              f"landscape={r['landscape_boxes']}")
    print("detections labelled chair-refl (>=T):", chair_json["dets_labelled_chair_refl"])

    # ---------- sess_00 nature check on v2 val ----------
    sdir = OUT / "sess00"
    sdir.mkdir(parents=True, exist_ok=True)
    val_fns = [im["file_name"] for im in gt_val["images"]]
    lists = {"sess00": [f for f in val_fns if session_of(f) == "sess_00"],
             "rest": [f for f in val_fns if session_of(f) != "sess_00"]}
    assert len(lists["sess00"]) == 1117, len(lists["sess00"])
    for k, v in lists.items():
        (sdir / f"v2_val_{k}_images.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
    s00 = set(lists["sess00"])
    s00_ids = {im["id"] for im in gt_val["images"] if im["file_name"] in s00}
    s00_both = both_natures({"annotations": [a for a in gt_val["annotations"] if a["image_id"] in s00_ids]})
    rows = []
    for r in SEEDS:
        res = {}
        for k in ("sess00", "rest"):
            out = sdir / f"{r}__v2_val__{k}.json"
            subprocess.run([sys.executable, str(ROOT / "evaluation" / "score.py"),
                            "--gt", str(GT_DIR / "v2_val.json"),
                            "--dets", str(RES / "detections" / f"{r}__v2_val.json"),
                            "--classes", "20", "--conf", str(T[r]), "--images", str(sdir / f"v2_val_{k}_images.txt"),
                            "--out", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            res[k] = load_json(out)
        ps, ex, ms = classify(gt_val, load_json(RES / "detections" / f"{r}__v2_val.json"), T[r])
        real00 = [p for p in ps if p["gt"]["image_id"] in s00_ids and p["gt"]["category_id"] < 10]
        miss00 = [g for g in ms if g["image_id"] in s00_ids and g["category_id"] < 10]
        n_real00 = sum(1 for a in gt_val["annotations"] if a["image_id"] in s00_ids and a["category_id"] < 10)
        lab_refl = sum(p["det"]["category_id"] >= 10 for p in real00)
        rows.append({
            "run": r, "conf": T[r],
            "mAP_n_sess00": res["sess00"]["metrics"]["n"]["mAP"], "AP50_n_sess00": res["sess00"]["metrics"]["n"]["AP50"],
            "mAP_n_rest": res["rest"]["metrics"]["n"]["mAP"], "AP50_n_rest": res["rest"]["metrics"]["n"]["AP50"],
            "sess00_real_gt": n_real00,
            "sess00_real_found_labelled_real": len(real00) - lab_refl,
            "sess00_real_found_labelled_refl": lab_refl,
            "sess00_real_missed": len(miss00),
            "share_real_labelled_refl_of_all_real": lab_refl / n_real00,
            "share_real_labelled_refl_of_found_real": lab_refl / len(real00) if real00 else "",
            "note": "v2 val result (val used for early stopping and threshold)",
        })
    write_csv(OUT / "sess00_nature.csv", rows)
    print(f"\nsess_00 (v2 val, {len(lists['sess00'])} images, {s00_both} with both natures) vs rest "
          f"({len(lists['rest'])} images):")
    for r in rows:
        print(f"  {r['run']}: mAP_n sess00={r['mAP_n_sess00']:.4f} rest={r['mAP_n_rest']:.4f} | real sess00 boxes "
              f"{r['sess00_real_gt']}: labelled real {r['sess00_real_found_labelled_real']}, labelled refl "
              f"{r['sess00_real_found_labelled_refl']} ({r['share_real_labelled_refl_of_all_real']:.3f} of all, "
              f"{r['share_real_labelled_refl_of_found_real']:.3f} of found), missed {r['sess00_real_missed']}")
    m = [r["share_real_labelled_refl_of_found_real"] for r in rows]
    print(f"  share of found real sess_00 boxes labelled reflected: mean {statistics.mean(m):.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
