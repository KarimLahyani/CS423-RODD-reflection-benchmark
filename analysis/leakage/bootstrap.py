#!/usr/bin/env python3
"""
analysis/leakage/bootstrap.py

Computes paired and single-subset bootstrap 95% confidence intervals for small
evaluation subsets using evaluation/score.py:evaluate_coco.

Runs identity checks against results/leakage/t1, t3, and t5 CSVs (tolerance
1e-6) before any resampling, then executes bootstrap resamples across 4 worker
processes and writes results/leakage/report/bootstrap.csv and bootstrap.md.

Usage:
  .venv/Scripts/python.exe analysis/leakage/bootstrap.py [--resamples 1000]
"""

import argparse
import collections
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from score import evaluate_coco  # noqa: E402

GT_DIR = REPO_ROOT / "datasets" / "gt"
RESULTS_DIR = REPO_ROOT / "results" / "leakage"
DETS_DIR = RESULTS_DIR / "detections"
SUBSETS_DIR = RESULTS_DIR / "subsets"
REPORT_DIR = RESULTS_DIR / "report"

R1_RUNS = ("r1_orig_s0", "r1_orig_s1", "r1_orig_s2")
R2_RUNS = ("r2_v1_s0", "r2_v1_s1", "r2_v1_s2")

CATS_CN = [{"id": i, "name": f"cat_{i}"} for i in range(20)]
CATS_N = [{"id": 0, "name": "real"}, {"id": 1, "name": "reflected"}]

IDENTITY_TOL = 1e-6
NUM_WORKERS = 4

# Worker-local read-only state initialized once per pool
_WORKER_STATE: dict = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap 95% confidence intervals for RODD leakage subsets"
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=1000,
        help="Number of bootstrap resamples per comparison (default: 1000)",
    )
    return parser.parse_args()


def load_subset_names(subset_name: str) -> list[str]:
    path = SUBSETS_DIR / f"{subset_name}.txt"
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def load_gt_by_fn(gt_name: str, keep_fns: set[str]) -> dict[str, list[dict]]:
    path = GT_DIR / gt_name
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    id_to_fn = {}
    gt_by_fn: dict[str, list[dict]] = {}
    for img in data["images"]:
        fn = img["file_name"]
        if fn in keep_fns:
            if fn in gt_by_fn:
                raise ValueError(f"Multiple GT image records for {fn} in {gt_name}")
            id_to_fn[img["id"]] = fn
            gt_by_fn[fn] = []

    missing = keep_fns - set(gt_by_fn.keys())
    if missing:
        raise ValueError(f"{len(missing)} subset image(s) missing from {gt_name}")

    for ann in data["annotations"]:
        fn = id_to_fn.get(ann["image_id"])
        if fn is None:
            continue
        bbox = ann["bbox"]
        area = ann["area"] if "area" in ann else bbox[2] * bbox[3]
        gt_by_fn[fn].append({
            "category_id": int(ann["category_id"]),
            "bbox": bbox,
            "area": area,
            "iscrowd": int(ann.get("iscrowd", 0)),
        })

    return gt_by_fn


def load_dets_by_fn(run: str, split_name: str, keep_fns: set[str]) -> dict[str, list[dict]]:
    path = DETS_DIR / f"{run}__{split_name}.json"
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    dets_by_fn: dict[str, list[dict]] = collections.defaultdict(list)
    for det in data:
        fn = det["file_name"]
        if fn not in keep_fns:
            continue
        bbox = det["bbox"]
        dets_by_fn[fn].append({
            "category_id": int(det["category_id"]),
            "bbox": bbox,
            "score": float(det["score"]),
            "area": bbox[2] * bbox[3],
            "iscrowd": 0,
        })
    return dict(dets_by_fn)


def _index_raw_coco_gt(gt_data: dict) -> dict[str, list[dict]]:
    id_to_fn = {img["id"]: img["file_name"] for img in gt_data["images"]}
    gt_by_fn: dict[str, list[dict]] = {img["file_name"]: [] for img in gt_data["images"]}
    for ann in gt_data["annotations"]:
        fn = id_to_fn[ann["image_id"]]
        bbox = ann["bbox"]
        gt_by_fn[fn].append({
            "category_id": int(ann["category_id"]),
            "bbox": bbox,
            "area": ann["area"] if "area" in ann else bbox[2] * bbox[3],
            "iscrowd": int(ann.get("iscrowd", 0)),
        })
    return gt_by_fn


def score_sample(gt, dets_by_fn: dict[str, list[dict]], file_names: list[str], metric: str = "cn") -> float:
    """
    Score a list of image file names (repeats allowed) using evaluation/score.py:evaluate_coco.

    Each entry k in file_names gets a distinct image id k+1, with its GT boxes and
    detections copied onto that id and GT annotation ids numbered 1..N.
    For metric='cn', evaluates 20 classes (0..19). For metric='n', relabels ids
    with // 10 onto categories 0 (real) and 1 (reflected).
    """
    if metric not in ("cn", "n"):
        raise ValueError(f"Unsupported metric '{metric}'; expected 'cn' or 'n'")

    if isinstance(gt, dict) and "images" in gt and "annotations" in gt:
        gt_by_fn = _index_raw_coco_gt(gt)
    else:
        gt_by_fn = gt

    relabel_nature = metric == "n"
    images = []
    gt_anns = []
    dets = []
    gt_cat_set = set()
    next_gt_id = 1

    for idx, fn in enumerate(file_names, 1):
        images.append({"id": idx})
        for ann in gt_by_fn.get(fn, ()):
            cat_id = ann["category_id"] // 10 if relabel_nature else ann["category_id"]
            gt_cat_set.add(cat_id)
            gt_anns.append({
                "id": next_gt_id,
                "image_id": idx,
                "category_id": cat_id,
                "bbox": ann["bbox"],
                "area": ann["area"],
                "iscrowd": ann["iscrowd"],
            })
            next_gt_id += 1
        for det in dets_by_fn.get(fn, ()):
            cat_id = det["category_id"] // 10 if relabel_nature else det["category_id"]
            dets.append({
                "image_id": idx,
                "category_id": cat_id,
                "bbox": det["bbox"],
                "score": det["score"],
                "area": det["area"],
                "iscrowd": det["iscrowd"],
            })

    categories = CATS_N if relabel_nature else CATS_CN
    gt_cat_ids = sorted(gt_cat_set)
    res = evaluate_coco(images, gt_anns, dets, categories, gt_cat_ids)
    return float(res["mAP"])


def lookup_csv_value(csv_name: str, filters: dict[str, str], col: str) -> float:
    path = RESULTS_DIR / csv_name
    matches = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if all(row[k] == v for k, v in filters.items()):
                matches.append(float(row[col]))
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 row in {csv_name} matching {filters}, found {len(matches)}"
        )
    return matches[0]


def _init_worker(state: dict) -> None:
    global _WORKER_STATE
    _WORKER_STATE = state


def _eval_resample_task(task: tuple) -> tuple:
    comp_key, b_idx, idx_row = task
    comp = _WORKER_STATE[comp_key]
    subset_fns = comp["fns"]
    sample_fns = [subset_fns[i] for i in idx_row]
    gt_by_fn = comp["gt"]

    if comp["kind"] == "paired_diff":
        r1_scores = [score_sample(gt_by_fn, comp["r1_dets"][r], sample_fns, metric="cn") for r in R1_RUNS]
        r2_scores = [score_sample(gt_by_fn, comp["r2_dets"][r], sample_fns, metric="cn") for r in R2_RUNS]
        val = (sum(r1_scores) / len(r1_scores)) - (sum(r2_scores) / len(r2_scores))
        return b_idx, val

    if comp["kind"] == "single_cn":
        scores = [score_sample(gt_by_fn, comp["dets"][r], sample_fns, metric="cn") for r in comp["runs"]]
        return b_idx, sum(scores) / len(scores)

    if comp["kind"] == "single_cn_and_n":
        scores_cn = [score_sample(gt_by_fn, comp["dets"][r], sample_fns, metric="cn") for r in comp["runs"]]
        scores_n = [score_sample(gt_by_fn, comp["dets"][r], sample_fns, metric="n") for r in comp["runs"]]
        return b_idx, (sum(scores_cn) / len(scores_cn), sum(scores_n) / len(scores_n))

    raise ValueError(f"Unknown comparison kind: {comp['kind']}")


def format_markdown_table(headers: list[str], rows: list[list[str]], right_align_cols: set[int]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    seps = ["---:" if i in right_align_cols else "---" for i in range(len(headers))]
    lines.append("| " + " | ".join(seps) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def run_identity_checks(worker_state: dict) -> dict[str, float]:
    """Verify score_sample on unresampled subsets matches t1/t3/t5 CSV seed rows within 1e-6."""
    print("Running identity checks against existing CSV seed rows (tolerance = 1e-6):")
    checks = []

    # 1. v1_test_unseen_by_both (R1 and R2, mAP_cn)
    c1 = worker_state["v1_unseen"]
    for run in R1_RUNS:
        expected = lookup_csv_value(
            "t3_same_images.csv",
            {"split": "v1_test", "subset": "unseen_by_both", "run": run, "row_type": "seed"},
            "mAP_cn",
        )
        actual = score_sample(c1["gt"], c1["r1_dets"][run], c1["fns"], metric="cn")
        checks.append(("v1_test_unseen_by_both", run, "mAP_cn", actual, expected))
    for run in R2_RUNS:
        expected = lookup_csv_value(
            "t3_same_images.csv",
            {"split": "v1_test", "subset": "unseen_by_both", "run": run, "row_type": "seed"},
            "mAP_cn",
        )
        actual = score_sample(c1["gt"], c1["r2_dets"][run], c1["fns"], metric="cn")
        checks.append(("v1_test_unseen_by_both", run, "mAP_cn", actual, expected))

    # 2. v2_test_unseen_by_both (R1 and R2, mAP_cn)
    c2 = worker_state["v2_unseen"]
    for run in R1_RUNS:
        expected = lookup_csv_value(
            "t3_same_images.csv",
            {"split": "v2_test", "subset": "unseen_by_both", "run": run, "row_type": "seed"},
            "mAP_cn",
        )
        actual = score_sample(c2["gt"], c2["r1_dets"][run], c2["fns"], metric="cn")
        checks.append(("v2_test_unseen_by_both", run, "mAP_cn", actual, expected))
    for run in R2_RUNS:
        expected = lookup_csv_value(
            "t3_same_images.csv",
            {"split": "v2_test", "subset": "unseen_by_both", "run": run, "row_type": "seed"},
            "mAP_cn",
        )
        actual = score_sample(c2["gt"], c2["r2_dets"][run], c2["fns"], metric="cn")
        checks.append(("v2_test_unseen_by_both", run, "mAP_cn", actual, expected))

    # 3. orig_val_unseen_group (R1, mAP_cn)
    c3 = worker_state["orig_unseen"]
    for run in R1_RUNS:
        expected = lookup_csv_value(
            "t1_seen_unseen.csv",
            {"gt": "orig_val_union", "subset": "unseen_group", "run": run, "row_type": "seed"},
            "mAP_cn",
        )
        actual = score_sample(c3["gt"], c3["dets"][run], c3["fns"], metric="cn")
        checks.append(("orig_val_unseen_group", run, "mAP_cn", actual, expected))

    # 4. v1_test_mixed (R2, mAP_cn and mAP_n)
    c4 = worker_state["v1_mixed"]
    for metric_col, metric_arg in (("mAP_cn", "cn"), ("mAP_n", "n")):
        for run in R2_RUNS:
            expected = lookup_csv_value(
                "t5_mixed.csv",
                {"subset": "mixed", "run": run, "row_type": "seed"},
                metric_col,
            )
            actual = score_sample(c4["gt"], c4["dets"][run], c4["fns"], metric=metric_arg)
            checks.append(("v1_test_mixed", run, metric_col, actual, expected))

    failures = []
    seed_scores: dict[tuple[str, str, str], float] = {}
    for subset, run, metric_col, actual, expected in checks:
        diff = abs(actual - expected)
        status = "PASS" if diff <= IDENTITY_TOL else "FAIL"
        print(
            f"  [{status}] {subset:24s} | {run:10s} | {metric_col:6s} | "
            f"actual={actual:.6f} expected={expected:.6f} | diff={diff:.2e}"
        )
        seed_scores[(subset, run, metric_col)] = actual
        if diff > IDENTITY_TOL:
            failures.append((subset, run, metric_col, actual, expected, diff))

    if failures:
        raise AssertionError(f"Identity check failed for {len(failures)} run(s); aborting before resampling.")

    print(f"All {len(checks)} identity checks passed.")

    # Compute exact point estimates (no resampling) from the verified unresampled seed scores
    point_estimates = {
        "v1_unseen_diff": (
            sum(seed_scores[("v1_test_unseen_by_both", r, "mAP_cn")] for r in R1_RUNS) / 3.0
            - sum(seed_scores[("v1_test_unseen_by_both", r, "mAP_cn")] for r in R2_RUNS) / 3.0
        ),
        "v2_unseen_diff": (
            sum(seed_scores[("v2_test_unseen_by_both", r, "mAP_cn")] for r in R1_RUNS) / 3.0
            - sum(seed_scores[("v2_test_unseen_by_both", r, "mAP_cn")] for r in R2_RUNS) / 3.0
        ),
        "orig_unseen_cn": sum(seed_scores[("orig_val_unseen_group", r, "mAP_cn")] for r in R1_RUNS) / 3.0,
        "v1_mixed_cn": sum(seed_scores[("v1_test_mixed", r, "mAP_cn")] for r in R2_RUNS) / 3.0,
        "v1_mixed_n": sum(seed_scores[("v1_test_mixed", r, "mAP_n")] for r in R2_RUNS) / 3.0,
    }
    return point_estimates


def run_comparison_pool(pool, comp_key: str, label: str, idx_matrix: np.ndarray):
    n_resamples = idx_matrix.shape[0]
    tasks = [(comp_key, b, idx_matrix[b].tolist()) for b in range(n_resamples)]
    chunksize = max(1, min(10, n_resamples // (NUM_WORKERS * 4)))
    t0 = time.perf_counter()
    out = [None] * n_resamples
    done = 0
    for b_idx, val in pool.imap_unordered(_eval_resample_task, tasks, chunksize=chunksize):
        out[b_idx] = val
        done += 1
        if done % 100 == 0 or done == n_resamples:
            elapsed = time.perf_counter() - t0
            print(f"  {label}: {done}/{n_resamples} resamples ({elapsed:.1f}s)")
    return out


def main() -> None:
    args = parse_args()
    n_resamples = args.resamples
    if n_resamples <= 0:
        raise ValueError(f"--resamples must be positive, got {n_resamples}")

    t_start = time.perf_counter()

    # Load subset lists, GT, and detections filtered to each subset
    v1_unseen_fns = load_subset_names("v1_test_unseen_by_both")
    v2_unseen_fns = load_subset_names("v2_test_unseen_by_both")
    orig_unseen_fns = load_subset_names("orig_val_unseen_group")
    v1_mixed_fns = load_subset_names("v1_test_mixed")

    worker_state = {
        "v1_unseen": {
            "kind": "paired_diff",
            "fns": v1_unseen_fns,
            "gt": load_gt_by_fn("v1_test.json", set(v1_unseen_fns)),
            "r1_dets": {r: load_dets_by_fn(r, "v1_test", set(v1_unseen_fns)) for r in R1_RUNS},
            "r2_dets": {r: load_dets_by_fn(r, "v1_test", set(v1_unseen_fns)) for r in R2_RUNS},
        },
        "v2_unseen": {
            "kind": "paired_diff",
            "fns": v2_unseen_fns,
            "gt": load_gt_by_fn("v2_test.json", set(v2_unseen_fns)),
            "r1_dets": {r: load_dets_by_fn(r, "v2_test", set(v2_unseen_fns)) for r in R1_RUNS},
            "r2_dets": {r: load_dets_by_fn(r, "v2_test", set(v2_unseen_fns)) for r in R2_RUNS},
        },
        "orig_unseen": {
            "kind": "single_cn",
            "fns": orig_unseen_fns,
            "gt": load_gt_by_fn("orig_val_union.json", set(orig_unseen_fns)),
            "runs": R1_RUNS,
            "dets": {r: load_dets_by_fn(r, "orig_val", set(orig_unseen_fns)) for r in R1_RUNS},
        },
        "v1_mixed": {
            "kind": "single_cn_and_n",
            "fns": v1_mixed_fns,
            "gt": load_gt_by_fn("v1_test.json", set(v1_mixed_fns)),
            "runs": R2_RUNS,
            "dets": {r: load_dets_by_fn(r, "v1_test", set(v1_mixed_fns)) for r in R2_RUNS},
        },
    }

    # Mandatory identity check before any resampling
    point_estimates = run_identity_checks(worker_state)

    # Read fixed reference means from existing CSV tables
    ref_t1_seen_group_cn = lookup_csv_value(
        "t1_seen_unseen.csv",
        {"gt": "orig_val_union", "subset": "seen_group", "row_type": "mean"},
        "mAP_cn",
    )
    ref_t5_not_mixed_cn = lookup_csv_value(
        "t5_mixed.csv",
        {"subset": "not_mixed", "row_type": "mean"},
        "mAP_cn",
    )
    ref_t5_not_mixed_n = lookup_csv_value(
        "t5_mixed.csv",
        {"subset": "not_mixed", "row_type": "mean"},
        "mAP_n",
    )

    # Pre-generate deterministic resample indices with numpy.random.default_rng(0)
    rng = np.random.default_rng(0)
    idx_v1_unseen = rng.integers(0, len(v1_unseen_fns), size=(n_resamples, len(v1_unseen_fns)))
    idx_v2_unseen = rng.integers(0, len(v2_unseen_fns), size=(n_resamples, len(v2_unseen_fns)))
    idx_orig_unseen = rng.integers(0, len(orig_unseen_fns), size=(n_resamples, len(orig_unseen_fns)))
    idx_v1_mixed = rng.integers(0, len(v1_mixed_fns), size=(n_resamples, len(v1_mixed_fns)))

    print(f"\nRunning bootstrap ({n_resamples} resamples per comparison, {NUM_WORKERS} workers):")
    with mp.Pool(processes=NUM_WORKERS, initializer=_init_worker, initargs=(worker_state,)) as pool:
        s_v1_diff = np.asarray(
            run_comparison_pool(pool, "v1_unseen", "1/4 v1_test_unseen_by_both (R1-R2)", idx_v1_unseen),
            dtype=np.float64,
        )
        s_v2_diff = np.asarray(
            run_comparison_pool(pool, "v2_unseen", "2/4 v2_test_unseen_by_both (R1-R2)", idx_v2_unseen),
            dtype=np.float64,
        )
        s_orig_unseen = np.asarray(
            run_comparison_pool(pool, "orig_unseen", "3/4 orig_val_unseen_group (R1)", idx_orig_unseen),
            dtype=np.float64,
        )
        s_v1_mixed_pairs = run_comparison_pool(pool, "v1_mixed", "4/4 v1_test_mixed (R2 cn & n)", idx_v1_mixed)

    s_v1_mixed_cn = np.asarray([p[0] for p in s_v1_mixed_pairs], dtype=np.float64)
    s_v1_mixed_n = np.asarray([p[1] for p in s_v1_mixed_pairs], dtype=np.float64)

    def summarize(
        comparison: str,
        subset: str,
        gt_name: str,
        models: str,
        metric: str,
        kind: str,
        n_images: int,
        point: float,
        samples: np.ndarray,
        include_le_0: bool = False,
        ref_label: str = "",
        ref_mean: float | None = None,
    ) -> dict:
        ci_low, ci_high = np.percentile(samples, [2.5, 97.5])
        share_le_0 = float(np.mean(samples <= 0.0)) if include_le_0 else None
        return {
            "comparison": comparison,
            "subset": subset,
            "gt": gt_name,
            "models": models,
            "metric": metric,
            "kind": kind,
            "n_images": n_images,
            "resamples": n_resamples,
            "point_estimate": float(point),
            "ci_low_2_5": float(ci_low),
            "ci_high_97_5": float(ci_high),
            "share_le_0": share_le_0,
            "reference_label": ref_label,
            "reference_mean": ref_mean,
        }

    rows = [
        summarize(
            comparison="v1_test_unseen_by_both_r1_minus_r2",
            subset="v1_test_unseen_by_both",
            gt_name="v1_test.json",
            models="r1_orig - r2_v1",
            metric="mAP_cn",
            kind="paired_diff",
            n_images=len(v1_unseen_fns),
            point=point_estimates["v1_unseen_diff"],
            samples=s_v1_diff,
            include_le_0=True,
        ),
        summarize(
            comparison="v2_test_unseen_by_both_r1_minus_r2",
            subset="v2_test_unseen_by_both",
            gt_name="v2_test.json",
            models="r1_orig - r2_v1",
            metric="mAP_cn",
            kind="paired_diff",
            n_images=len(v2_unseen_fns),
            point=point_estimates["v2_unseen_diff"],
            samples=s_v2_diff,
            include_le_0=True,
        ),
        summarize(
            comparison="orig_val_unseen_group_r1",
            subset="orig_val_unseen_group",
            gt_name="orig_val_union.json",
            models="r1_orig",
            metric="mAP_cn",
            kind="subset_value",
            n_images=len(orig_unseen_fns),
            point=point_estimates["orig_unseen_cn"],
            samples=s_orig_unseen,
            ref_label="t1 seen_group mean",
            ref_mean=ref_t1_seen_group_cn,
        ),
        summarize(
            comparison="v1_test_mixed_r2_cn",
            subset="v1_test_mixed",
            gt_name="v1_test.json",
            models="r2_v1",
            metric="mAP_cn",
            kind="subset_value",
            n_images=len(v1_mixed_fns),
            point=point_estimates["v1_mixed_cn"],
            samples=s_v1_mixed_cn,
            ref_label="t5 not_mixed mean",
            ref_mean=ref_t5_not_mixed_cn,
        ),
        summarize(
            comparison="v1_test_mixed_r2_n",
            subset="v1_test_mixed",
            gt_name="v1_test.json",
            models="r2_v1",
            metric="mAP_n",
            kind="subset_value",
            n_images=len(v1_mixed_fns),
            point=point_estimates["v1_mixed_n"],
            samples=s_v1_mixed_n,
            ref_label="t5 not_mixed mean",
            ref_mean=ref_t5_not_mixed_n,
        ),
    ]

    # Write bootstrap.csv
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "bootstrap.csv"
    csv_header = [
        "comparison",
        "subset",
        "gt",
        "models",
        "metric",
        "kind",
        "n_images",
        "resamples",
        "point_estimate",
        "ci_low_2_5",
        "ci_high_97_5",
        "share_le_0",
        "reference_label",
        "reference_mean",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(csv_header)
        for r in rows:
            writer.writerow([
                r["comparison"],
                r["subset"],
                r["gt"],
                r["models"],
                r["metric"],
                r["kind"],
                r["n_images"],
                r["resamples"],
                f"{r['point_estimate']:.6f}",
                f"{r['ci_low_2_5']:.6f}",
                f"{r['ci_high_97_5']:.6f}",
                "" if r["share_le_0"] is None else f"{r['share_le_0']:.6f}",
                r["reference_label"],
                "" if r["reference_mean"] is None else f"{r['reference_mean']:.6f}",
            ])

    # Write bootstrap.md
    md_headers = [
        "subset",
        "models",
        "metric",
        "n_images",
        "point_estimate",
        "95% CI [2.5%, 97.5%]",
        "share <= 0",
        "reference",
    ]
    md_rows = []
    for r in rows:
        sign_fmt = f"{r['point_estimate']:+.3f}" if r["kind"] == "paired_diff" else f"{r['point_estimate']:.3f}"
        ci_fmt = (
            f"[{r['ci_low_2_5']:+.3f}, {r['ci_high_97_5']:+.3f}]"
            if r["kind"] == "paired_diff"
            else f"[{r['ci_low_2_5']:.3f}, {r['ci_high_97_5']:.3f}]"
        )
        le_0_fmt = "\u2014" if r["share_le_0"] is None else f"{r['share_le_0']:.4f}"
        ref_fmt = (
            "\u2014"
            if r["reference_mean"] is None
            else f"{r['reference_label']}: {r['reference_mean']:.3f}"
        )
        md_rows.append([
            r["subset"],
            r["models"],
            r["metric"],
            str(r["n_images"]),
            sign_fmt,
            ci_fmt,
            le_0_fmt,
            ref_fmt,
        ])

    md_lines = [
        "# Bootstrap 95% confidence intervals",
        "",
        f"Image-level bootstrap with **B = {n_resamples}** resamples (`numpy.random.default_rng(0)`). "
        "In each resample, image names are drawn with replacement from the subset and all 3 seeds of each "
        "model are evaluated on the exact same resampled image list (paired across models for differences).",
        "",
        "Each 95% interval shows the 2.5th and 97.5th percentiles across resampled test sets (the range "
        "where the value or difference falls in 95% of resampled test sets).",
        "",
        format_markdown_table(md_headers, md_rows, right_align_cols={3, 4, 5, 6}),
        "",
    ]

    md_path = REPORT_DIR / "bootstrap.md"
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md_lines))

    total_elapsed = time.perf_counter() - t_start
    print(f"\nBootstrap results (B={n_resamples}, total time {total_elapsed:.1f}s):")
    for r in rows:
        extra = ""
        if r["share_le_0"] is not None:
            extra = f" | share<=0: {r['share_le_0']:.4f}"
        elif r["reference_mean"] is not None:
            extra = f" | {r['reference_label']}={r['reference_mean']:.3f}"
        print(
            f"  {r['comparison']:36s} | {r['metric']:6s} | "
            f"point={r['point_estimate']:.6f} | 95% CI=[{r['ci_low_2_5']:.6f}, {r['ci_high_97_5']:.6f}]"
            f"{extra}"
        )
    print(
        f"Wrote: {csv_path.relative_to(REPO_ROOT).as_posix()}, "
        f"{md_path.relative_to(REPO_ROOT).as_posix()}"
    )


if __name__ == "__main__":
    main()
