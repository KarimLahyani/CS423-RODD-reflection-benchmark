#!/usr/bin/env python3
"""
analysis/detector_v2/tables_figures.py

Turns the files in results/detector_v2/ into the report tables and figures of the detector_v2 results.
Reads ONLY results/detector_v2/ (score JSONs, runs.csv, m20_vs_m10/, error_analysis/); computes nothing new except
means and standard deviations over seeds.

Tables -> results/detector_v2/report/  (each as .md and .csv)
  t1_training_runs        all 8 runs from runs.csv (incl. the early-stopped ones)
  t2_v2_test_results      R3 per seed and mean +- SD (sample SD, n=3), R4; mAP_cn/c/n, AP50, P/R/F1 at T
  t3_v2_val_results       same on v2 val (labelled: used for early stopping and for T)
  t4_m20_vs_m10           mAP_c (mean, seed 0, M10), collapsed-pair diagnostic, reflected boxes detected
  t5_error_counts         error types of R3 seed 0 on v2 test
  t6_nature_2x2           per category: real/reflected GT x real/reflected label (R3 seed 0, v2 test)
  t7_sess00               mAP_n on sess_00 vs rest of v2 val; real sess_00 boxes labelled reflected
  t8_chair_reflected      chair-reflected per split and session
  t9_failure_tags         counts of the hand tags of the 30 sampled failures, per error type
  t10_annotation_issues   sampled failures whose hand note reports a ground-truth problem
                          (note starts with "label error" or "missing label")
Figures -> figures/detector_v2/
  per_category_map_c.png        mAP_c per category: M20 mean +- SD vs M10 (v2 test)
  per_category_real_vs_refl.png AP (IoU .50:.95) per category for real and reflected, M20 mean +- SD
  failure_examples.png          one tagged failure per (first tag, error type) pair: the lowest id of each
                                pair, so the examples follow a fixed rule and are not picked by hand.
                                Uses the drawn images in error_analysis/failures_to_tag/ (written by
                                error_analysis_failures_to_tag.py; kept out of git), data table f3.

t9, t10 and failure_examples.png are built only once tagging_sheet.csv has tags (filled in by hand).

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/tables_figures.py
"""

import collections
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "detector_v2"
REP = RES / "report"
FIG = ROOT / "figures" / "detector_v2"
M20 = ["r3_v2_s0_p50", "r3_v2_s1_p50", "r3_v2_s2_p50"]
M10 = "r4_v2_s0_p50"
CATS = ["bowl", "apple", "mouse", "keyboard", "banana", "carrot", "cup", "orange", "chair", "book"]

# Reference palette (dataviz skill, references/palette.md), light mode: categorical slots 1 and 2, text inks.
SERIES_1, SERIES_2 = "#257de0", "#f47230"
TEXT_1, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, float) else ("" if v is None else str(v))


def ms(vals, nd=3):
    return f"{statistics.mean(vals):.{nd}f} ± {statistics.stdev(vals):.{nd}f}"


def write_table(name, title, header, rows, notes=()):
    REP.mkdir(parents=True, exist_ok=True)
    with open(REP / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    md = [f"# {title}", "", f"Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.", "",
          "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if notes:
        md += [""] + [f"- {n}" for n in notes]
    (REP / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return "\n".join(md)


# ---------------- tables ----------------
def t1_runs():
    rows = read_csv(RES / "runs.csv")
    header = ["run", "model", "seed", "machine", "GPU", "minutes", "commit", "patience", "epochs run", "best epoch", "status"]
    out = [[r["run"], r["model"], r["seed"], r["machine"], r["gpu"], r["minutes"], r["git_commit"], r["patience"],
            r["epochs_run"], r["best_epoch"], r["status"]] for r in rows]
    write_table("t1_training_runs", "Training runs (R3 = M20 on v2, R4 = M10 on v2)", header, out,
                ["Patience 50 for the used runs is a deviation from configs/train.yaml (patience 10).",
                 "The early-stopped runs are kept and reported but not scored."])


def results_table(split, name, title, notes):
    sc = {r: load(RES / "scores" / f"{r}__v2_{split}.json") for r in M20 + [M10]}
    header = ["model / run", "T", "mAP_cn", "mAP_c", "mAP_n", "AP50_cn", "AP50_c", "AP50_n",
              "real P", "real R", "real F1", "refl P", "refl R", "refl F1"]

    def row(label, s):
        m, pr = s["metrics"], s["pr"]
        return [label, s["conf"], fmt(m["cn"]["mAP"]), fmt(m["c"]["mAP"]), fmt(m["n"]["mAP"]),
                fmt(m["cn"]["AP50"]), fmt(m["c"]["AP50"]), fmt(m["n"]["AP50"]),
                fmt(pr["real"]["precision"]), fmt(pr["real"]["recall"]), fmt(pr["real"]["F1"]),
                fmt(pr["reflected"]["precision"]), fmt(pr["reflected"]["recall"]), fmt(pr["reflected"]["F1"])]

    out = [row(f"M20 {r}", sc[r]) for r in M20]
    g = lambda f: [f(sc[r]) for r in M20]  # noqa: E731
    out.append(["M20 mean ± SD (3 seeds)", "",
                ms(g(lambda s: s["metrics"]["cn"]["mAP"])), ms(g(lambda s: s["metrics"]["c"]["mAP"])),
                ms(g(lambda s: s["metrics"]["n"]["mAP"])), ms(g(lambda s: s["metrics"]["cn"]["AP50"])),
                ms(g(lambda s: s["metrics"]["c"]["AP50"])), ms(g(lambda s: s["metrics"]["n"]["AP50"])),
                ms(g(lambda s: s["pr"]["real"]["precision"])), ms(g(lambda s: s["pr"]["real"]["recall"])),
                ms(g(lambda s: s["pr"]["real"]["F1"])), ms(g(lambda s: s["pr"]["reflected"]["precision"])),
                ms(g(lambda s: s["pr"]["reflected"]["recall"])), ms(g(lambda s: s["pr"]["reflected"]["F1"]))])
    m10 = sc[M10]["metrics"]["c"]
    t10 = load(RES / f"m10_threshold__{M10}__v2_val.json")["conf"]
    out.append([f"M10 {M10}", t10, "", fmt(m10["mAP"]), "", "", fmt(m10["AP50"]), ""] + [""] * 6)
    statuses = {s["pr_status"] for r, s in sc.items() if r != M10}
    write_table(name, title, header, out, notes + [f"P/R/F1 status in the score files: {', '.join(sorted(statuses))}."])


def t4_m20_vs_m10():
    mc = read_csv(RES / "m20_vs_m10" / "map_c.csv")
    cp = read_csv(RES / "m20_vs_m10" / "collapsed_pairs_diagnostic.csv")
    ds = read_csv(RES / "m20_vs_m10" / "detected_share.csv")
    header = ["quantity", "M20 mean ± SD (3 seeds)", "M20 seed 0", "M10 seed 0"]
    mean_row, s0_row, m10_row = mc
    rows = [
        ["mAP_c (IoU .50:.95)", f"{float(mean_row['mAP_c']):.3f} ± {float(mean_row['mAP_c_sd']):.3f}",
         f"{float(s0_row['mAP_c']):.3f}", f"{float(m10_row['mAP_c']):.3f}"],
        ["AP50_c", f"{float(mean_row['AP50_c']):.3f} ± {float(mean_row['AP50_c_sd']):.3f}",
         f"{float(s0_row['AP50_c']):.3f}", f"{float(m10_row['AP50_c']):.3f}"],
        ["mAP_c without collapsed pairs (diagnostic)", f"{float(cp[-1]['mAP_c_without_collapsed']):.3f}",
         f"{float(cp[0]['mAP_c_without_collapsed']):.3f}", ""],
        ["share of the mAP_c gap to M10 explained by collapsed pairs", f"{float(cp[-1]['share_of_gap_from_collapsed']):.1%}",
         f"{float(cp[0]['share_of_gap_from_collapsed']):.1%}", ""],
    ]
    m20s = [d for d in ds if d["model"].startswith("M20")]
    m10s = next(d for d in ds if d["model"].startswith("M10"))
    rr = [float(d["reflected_share"]) for d in m20s]
    rl = [float(d["reflected_share_labelled_reflected"]) for d in m20s]
    rows += [
        ["reflected GT boxes detected as objects (right category, IoU ≥ .5, score ≥ T)",
         f"{statistics.mean(rr):.1%} ± {statistics.stdev(rr):.1%}", f"{rr[0]:.1%}", f"{float(m10s['reflected_share']):.1%}"],
        ["... of which labelled 'reflected' (share of all reflected GT)",
         f"{statistics.mean(rl):.1%} ± {statistics.stdev(rl):.1%}", f"{rl[0]:.1%}", "no nature output"],
    ]
    write_table("t4_m20_vs_m10", "M20 vs M10 on v2 test", header, rows,
                ["M10 has one seed; 'M20 seed 0' is the like-for-like single-seed comparison.",
                 "The collapsed-pair rows are a diagnostic, not an official score (see results/detector_v2/m20_vs_m10/summary.md)."])


def simple_csv_table(src, name, title, notes=(), keep=None, rename=None):
    rows = read_csv(src)
    cols = keep or list(rows[0])
    header = [(rename or {}).get(c, c) for c in cols]

    def cell(v):
        try:
            f = float(v)
            return v if f.is_integer() and "." not in v else f"{f:.3f}"
        except ValueError:
            return v
    write_table(name, title, header, [[cell(r[c]) for c in cols] for r in rows], notes)


TAG_DIR = RES / "error_analysis" / "failures_to_tag"
TAGS = ["mirror", "glass_or_window", "water", "curved_surface", "identical_objects", "small_object", "other"]
ERROR_TYPES = ["wrong_nature", "wrong_category", "missed", "poor_box", "background"]
GT_PROBLEM = ("label error", "missing label")


def tagged_sheet():
    rows = read_csv(TAG_DIR / "tagging_sheet.csv")
    if not any(r["tag"].strip() for r in rows):
        return None
    for r in rows:
        assert r["tag"].strip(), f"{r['id']} has no tag"
        for t in (r["tag"], r["second_tag"]):
            assert t.strip() in TAGS + [""], f"{r['id']}: unknown tag {t!r}"
        assert r["error_type"] in ERROR_TYPES, f"{r['id']}: unknown error type {r['error_type']}"
    return rows


def t9_tags(rows):
    first = collections.Counter(r["tag"] for r in rows)
    second = collections.Counter(r["second_tag"] for r in rows if r["second_tag"].strip())
    by_type = collections.defaultdict(collections.Counter)
    for r in rows:
        for t in {r["tag"], r["second_tag"]} - {""}:
            by_type[r["error_type"]][t] += 1
    n_type = collections.Counter(r["error_type"] for r in rows)
    order = sorted(TAGS, key=lambda t: (-(first[t] + second[t]), TAGS.index(t)))
    header = ["tag", "first tag", "second tag", "any"] + [f"{ty} (n={n_type[ty]})" for ty in ERROR_TYPES]
    out = [[t, first[t], second[t], first[t] + second[t]] + [by_type[ty][t] for ty in ERROR_TYPES] for t in order]
    out.append(["failures", len(rows), sum(second.values()), len(rows)] + [n_type[ty] for ty in ERROR_TYPES])
    n_gt = sum(r["note"].strip().lower().startswith(GT_PROBLEM) for r in rows)
    write_table("t9_failure_tags", "Hand tags of 30 sampled failures (R3 seed 0, v2 test)", header, out,
                ["Sample: 30 failures at T from v2 val, random seed 0, at most one per image "
                 "(analysis/detector_v2/error_analysis_failures_to_tag.py); tags given by hand.",
                 "A failure has one first tag and at most one second tag; error-type columns count a failure once "
                 "per tag it carries.",
                 "Tags were chosen by looking at each image; they describe the scene, not a measured cause.",
                 f"{n_gt} of {len(rows)} notes report a ground-truth problem (t10_annotation_issues)."])
    return f"t9 written ({len(rows)} tagged)"


def t10_annotation_issues(rows):
    issues = [r for r in rows if r["note"].strip().lower().startswith(GT_PROBLEM)]
    write_table("t10_annotation_issues", "Sampled failures whose hand note reports a ground-truth problem",
                ["id", "file_name", "session", "error_type", "gt_class", "det_class", "det_score", "note"],
                [[r["id"], r["file_name"], r["session"], r["error_type"], r["gt_class"], r["det_class"],
                  r["det_score"], r["note"].replace("|", "/")] for r in issues],
                [f"{len(issues)} of {len(rows)} sampled failures; notes are hand-written (tagging_sheet.csv). "
                 "The ground truth is not corrected: these stay counted as failures in all scores."])
    return f"t10 written ({len(issues)} issues)"


# ---------------- figures ----------------
def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_hbar(path, title, labels, a_vals, a_err, a_name, b_vals, b_err, b_name, xlabel):
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=200)
    n = len(labels)
    h = 0.36
    ys = list(range(n))
    ax.barh([y - h / 2 - 0.01 for y in ys], a_vals, height=h, color=SERIES_1, label=a_name,
            xerr=a_err, error_kw={"ecolor": TEXT_1, "elinewidth": 1, "capsize": 2})
    ax.barh([y + h / 2 + 0.01 for y in ys], b_vals, height=h, color=SERIES_2, label=b_name,
            xerr=b_err, error_kw={"ecolor": TEXT_1, "elinewidth": 1, "capsize": 2} if b_err else None)
    ax.set_yticks(ys, labels, color=TEXT_1)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_title(title, loc="left", color=TEXT_1, fontsize=11)
    style(ax)
    ax.legend(loc="lower right", frameon=False, labelcolor=TEXT_1, fontsize=9)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_map_c():
    rows = read_csv(RES / "m20_vs_m10" / "map_c_per_category.csv")
    rows.sort(key=lambda r: -float(r["M20_mean"]))
    grouped_hbar(FIG / "per_category_map_c.png",
                 "Category detection per class on v2 test (mAP_c, IoU .50:.95)",
                 [r["category"] for r in rows],
                 [float(r["M20_mean"]) for r in rows], [float(r["M20_sd"]) for r in rows],
                 "M20 (20 classes), mean ± SD of 3 seeds",
                 [float(r["M10"]) for r in rows], None, "M10 (10 classes), seed 0", "mAP_c")
    write_table("f1_per_category_map_c_data", "Data of figures/detector_v2/per_category_map_c.png",
                ["category", "M20 mean", "M20 SD", "M20 seed 0", "M10", "M10 − M20 mean"],
                [[r["category"], f"{float(r['M20_mean']):.3f}", f"{float(r['M20_sd']):.3f}",
                  f"{float(r['M20_seed0']):.3f}", f"{float(r['M10']):.3f}", f"{float(r['M10_minus_M20_mean']):+.3f}"]
                 for r in rows])


def fig_real_vs_refl():
    sc = [load(RES / "scores" / f"{r}__v2_test.json")["metrics"]["cn"]["per_class_mAP"] for r in M20]
    real = [[s[str(c)] for s in sc] for c in range(10)]
    refl = [[s[str(c + 10)] for s in sc] for c in range(10)]
    order = sorted(range(10), key=lambda c: -statistics.mean(real[c]))
    grouped_hbar(FIG / "per_category_real_vs_refl.png",
                 "M20 on v2 test: real vs reflected objects (AP, IoU .50:.95)",
                 [CATS[c] for c in order],
                 [statistics.mean(real[c]) for c in order], [statistics.stdev(real[c]) for c in order],
                 "real", [statistics.mean(refl[c]) for c in order], [statistics.stdev(refl[c]) for c in order],
                 "reflected", "AP (mean ± SD of 3 seeds)")
    write_table("f2_per_category_real_vs_refl_data", "Data of figures/detector_v2/per_category_real_vs_refl.png",
                ["category", "real AP mean", "real AP SD", "reflected AP mean", "reflected AP SD"],
                [[CATS[c], f"{statistics.mean(real[c]):.3f}", f"{statistics.stdev(real[c]):.3f}",
                  f"{statistics.mean(refl[c]):.3f}", f"{statistics.stdev(refl[c]):.3f}"] for c in order])


def short_type(t):
    return t.replace("_", " ")


def fig_failure_examples(rows):
    from PIL import Image
    T = load(RES / "scores" / f"{M20[0]}__v2_val.json")["conf"]
    pick = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        pick.setdefault((r["tag"], r["error_type"]), r)
    ex = sorted(pick.values(), key=lambda r: (ERROR_TYPES.index(r["error_type"]), TAGS.index(r["tag"]), r["id"]))
    assert 8 <= len(ex) <= 12, f"{len(ex)} examples; the figure is laid out for 8-12"
    missing = [r["image"] for r in ex if not (TAG_DIR / r["image"]).exists()]
    if missing:
        return f"failure_examples.png skipped: drawn images missing ({missing[:3]}...)"

    def framed(path, aspect=1.25):
        """Centre the image on a white frame of one fixed aspect, so all panels have the same size."""
        im = Image.open(path).convert("RGB")
        w, h = im.size
        fw, fh = (w, round(w / aspect)) if w / h >= aspect else (round(h * aspect), h)
        out = Image.new("RGB", (fw, fh), "white")
        out.paste(im, ((fw - w) // 2, (fh - h) // 2))
        return out

    cols = 4
    nrows = -(-(len(ex) + 1) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(12, 2.95 * nrows), dpi=200,
                             gridspec_kw={"wspace": 0.06, "hspace": 0.32})
    axes = axes.ravel()
    for ax, r in zip(axes, ex):
        ax.imshow(framed(TAG_DIR / r["image"]))
        ax.axis("off")
        tags = r["tag"] + (f" + {r['second_tag']}" if r["second_tag"].strip() else "")
        if r["error_type"] in ("wrong_nature", "wrong_category"):
            what = f"GT {r['gt_class']} → {r['det_class']} ({float(r['det_score']):.2f})"
        elif r["error_type"] == "missed":
            what = f"GT {r['gt_class']}: not detected"
        else:
            what = f"{r['det_class']} ({float(r['det_score']):.2f}), best IoU {float(r['iou']):.2f}"
        flag = "  · GT problem" if r["note"].strip().lower().startswith(GT_PROBLEM) else ""
        ax.set_title(f"{r['id']}  {short_type(r['error_type'])}  [{tags}]", loc="left", fontsize=9,
                     color=TEXT_1, pad=14)
        ax.text(0, 1.012, what + flag, transform=ax.transAxes, fontsize=8, color=TEXT_2, va="bottom")
    for ax in axes[len(ex):]:
        ax.axis("off")
    key = axes[len(ex)]
    key.text(0.02, 1.0,
             "How to read\n\n"
             "green box: ground-truth box of the failure\n"
             "red box: the detection (class, score)\n"
             "grey boxes: other ground-truth boxes\n\n"
             f"Model r3_v2_s0_p50 (M20, seed 0), v2 test,\nT = {T} (fixed on v2 val).\n\n"
             "One example per (first tag, error type):\nthe lowest id of each pair.\n"
             "[tags] are hand tags; 'GT problem' = the hand\nnote reports a wrong or missing GT label.",
             transform=key.transAxes, va="top", fontsize=8, color=TEXT_1, linespacing=1.4)
    fig.suptitle("Failure examples of R3 seed 0 on v2 test, grouped by error type", x=0.01, y=0.985, ha="left",
                 fontsize=12, color=TEXT_1)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "failure_examples.png", facecolor="white")
    plt.close(fig)
    write_table("f3_failure_examples_data", "Data of figures/detector_v2/failure_examples.png",
                ["id", "file_name", "session", "error_type", "gt_class", "det_class", "det_score", "iou",
                 "tag", "second_tag", "note"],
                [[r[c].replace("|", "/") for c in ["id", "file_name", "session", "error_type", "gt_class",
                                                   "det_class", "det_score", "iou", "tag", "second_tag", "note"]]
                 for r in ex],
                [f"{len(ex)} examples of the 30 tagged failures: one per (first tag, error type) pair, lowest id."])
    return f"failure_examples.png written ({len(ex)} examples)"


def main():
    t1_runs()
    results_table("test", "t2_v2_test_results", "Results on v2 test (scored once; T fixed on v2 val)",
                  ["SD is the sample standard deviation over seeds 0, 1, 2.",
                   "M10 has no nature output: only mAP_c; its T (from v2 val) is used for the share of reflected boxes it detects (t4).",
                   "v2 test has no image with both a real and a reflected object, and no phone photo with a real "
                   "object, so mAP_n on v2 test does not show that the model recognises reflections."])
    results_table("val", "t3_v2_val_results", "Results on v2 val (validation set: used for early stopping and for T)",
                  ["Validation numbers: P/R/F1 are tuned and scored on the same set. No per-category conclusions."])
    t4_m20_vs_m10()
    simple_csv_table(RES / "error_analysis" / "error_counts.csv", "t5_error_counts", "Error types, R3 seed 0 on v2 test (T from v2 val)",
                     ["correct / wrong nature / wrong category / missed count GT boxes; duplicate / poor box / "
                      "background count detections (definitions in analysis/detector_v2/error_analysis_common.py)."])
    simple_csv_table(RES / "error_analysis" / "nature_2x2_per_category.csv", "t6_nature_2x2",
                     "Real/reflected label of matched boxes per category, R3 seed 0 on v2 test")
    simple_csv_table(RES / "error_analysis" / "sess00_nature.csv", "t7_sess00",
                     "Nature where the photo style cannot help: sess_00 vs rest of v2 val (VALIDATION SET)",
                     ["sess_00: 1,116 phone photos that each contain a real and a reflected object."],
                     keep=["run", "conf", "mAP_n_sess00", "mAP_n_rest", "sess00_real_gt", "sess00_real_found_labelled_real",
                           "sess00_real_found_labelled_refl", "sess00_real_missed", "share_real_labelled_refl_of_found_real"])
    simple_csv_table(RES / "error_analysis" / "chair_reflected.csv", "t8_chair_reflected",
                     "Chair-reflected boxes by split and session (R3 seed 0; outcomes at T from v2 val)",
                     ["Counts are GT boxes except the 'images' column. Notes: results/detector_v2/error_analysis/chair_reflected_notes.md."])
    tags = tagged_sheet()
    if tags is None:
        print("t9, t10, failure_examples.png skipped: tagging_sheet.csv has no tags yet")
    else:
        print(t9_tags(tags))
        print(t10_annotation_issues(tags))
    fig_map_c()
    fig_real_vs_refl()
    if tags is not None:
        print(fig_failure_examples(tags))
    print(f"tables -> {REP}\nfigures -> {FIG}")


if __name__ == "__main__":
    main()
