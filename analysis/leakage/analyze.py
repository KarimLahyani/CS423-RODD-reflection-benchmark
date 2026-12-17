#!/usr/bin/env python3
"""
analysis/leakage/analyze.py

Leakage analysis:
  Step 1: Build and verify image subsets in results/leakage/subsets/.
  Step 2: Score detections via evaluation/score.py (--classes 20) as a subprocess,
          saving outputs to results/leakage/scores/<table>__<run>__<variant>.json.
  Step 3: Write summary CSV tables in results/leakage/.
  Step 4: Generate PNG figures in figures/leakage/.

Usage:
  analyze.py [--detections results/leakage/detections] [--subsets-only]
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCORE_SCRIPT = REPO_ROOT / "evaluation" / "score.py"
GT_DIR = REPO_ROOT / "datasets" / "gt"
RODD_DIR = REPO_ROOT / "RODD"
GROUPS_CSV = REPO_ROOT / "data_prep" / "splits" / "v1" / "groups.csv"
V1_SPLIT_CSV = REPO_ROOT / "data_prep" / "splits" / "v1" / "split.csv"

RESULTS_DIR = REPO_ROOT / "results" / "leakage"
SUBSETS_DIR = RESULTS_DIR / "subsets"
SCORES_DIR = RESULTS_DIR / "scores"
FIGURES_DIR = REPO_ROOT / "figures" / "leakage"

R1_RUNS = (
    ("r1_orig_s0", 0),
    ("r1_orig_s1", 1),
    ("r1_orig_s2", 2),
)
R2_RUNS = (
    ("r2_v1_s0", 0),
    ("r2_v1_s1", 1),
    ("r2_v1_s2", 2),
)
MODEL_GROUPS = (
    ("r1_orig", R1_RUNS),
    ("r2_v1", R2_RUNS),
)

VERIFIED_COUNTS = {
    "groups_rows": 22838,
    "orig_val_total": 7570,
    "v1_test_total": 5975,
    "v2_test_total": 5797,
    "orig_val_seen_name": 2968,
    "orig_val_seen_group": 6713,
    "orig_val_unseen_group": 857,
    "v1_test_seen_by_orig_name": 4540,
    "v1_test_seen_by_orig": 5685,
    "v1_test_seen_by_v1_name": 0,
    "v1_test_seen_by_v1": 0,
    "v1_test_unseen_by_both": 290,
    "v2_test_seen_by_orig_name": 4333,
    "v2_test_seen_by_orig": 5357,
    "v2_test_seen_by_v1_name": 2863,
    "v2_test_seen_by_v1": 2863,
    "v2_test_unseen_by_both": 258,
    "v1_test_mixed": 260,
    "v1_test_not_mixed": 5715,
}

METRIC_COLUMNS = [
    "n_images",
    "n_gt_boxes",
    "mAP_cn_AP50",
    "mAP_cn",
    "mAP_c_AP50",
    "mAP_c",
    "mAP_n_AP50",
    "mAP_n",
]
COUNT_COLUMNS = ("n_images", "n_gt_boxes")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Leakage analysis: subsets, scoring, CSV tables, and figures"
    )
    parser.add_argument(
        "--detections",
        default="results/leakage/detections",
        help="Directory containing <run>__<dataset>_<split>.json files",
    )
    parser.add_argument(
        "--subsets-only",
        action="store_true",
        help="Only build and verify subset files in results/leakage/subsets/",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_subset_file(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_names = sorted(names)
    content = ("\n".join(sorted_names) + "\n") if sorted_names else ""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def subset_file_is_empty(path: Path) -> bool:
    with open(path, "r", encoding="utf-8") as fh:
        return not any(line.strip() for line in fh)


def fmt_float(val: float) -> str:
    return f"{val:.6f}"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def box_signatures_by_fn(coco_data: dict) -> dict[str, set]:
    id_to_fn = {img["id"]: img["file_name"] for img in coco_data["images"]}
    boxes = {img["file_name"]: set() for img in coco_data["images"]}
    for ann in coco_data["annotations"]:
        fn = id_to_fn[ann["image_id"]]
        boxes[fn].add((ann["category_id"], tuple(ann["bbox"])))
    return boxes


def build_and_verify_subsets() -> dict:
    """Step 1: Compute all subsets, verify against known facts, and write subset files."""
    orig_train_data = load_json(RODD_DIR / "annotations" / "instances_train2017.json")
    orig_val_gt = load_json(GT_DIR / "orig_val.json")
    orig_val_union_gt = load_json(GT_DIR / "orig_val_union.json")
    v1_test_gt = load_json(GT_DIR / "v1_test.json")
    v2_test_gt = load_json(GT_DIR / "v2_test.json")

    orig_train_fns = {img["file_name"] for img in orig_train_data["images"]}
    orig_val_fns = sorted({img["file_name"] for img in orig_val_gt["images"]})
    v1_test_fns = sorted({img["file_name"] for img in v1_test_gt["images"]})
    v2_test_fns = sorted({img["file_name"] for img in v2_test_gt["images"]})

    # Load leakage groups
    groups_map = {}
    with open(GROUPS_CSV, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            groups_map[row["file_name"]] = row["group_id"]

    # Load v1 train split
    v1_train_fns = set()
    with open(V1_SPLIT_CSV, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["split"] == "train":
                v1_train_fns.add(row["file_name"])

    # Verify all required file names have a leakage group
    all_needed_fns = orig_train_fns | set(orig_val_fns) | v1_train_fns | set(v1_test_fns) | set(v2_test_fns)
    missing_groups = sorted(fn for fn in all_needed_fns if fn not in groups_map)
    if missing_groups:
        raise RuntimeError(f"{len(missing_groups)} image(s) missing from {GROUPS_CSV}, e.g. {missing_groups[:5]}")

    orig_train_groups = {groups_map[fn] for fn in orig_train_fns}
    v1_train_groups = {groups_map[fn] for fn in v1_train_fns}

    # SHA-256 of RODD/images (read-only) for orig_train and orig_val
    rodd_images_dir = RODD_DIR / "images"
    fns_to_hash = sorted(orig_train_fns | set(orig_val_fns))
    sha_by_fn = {}
    for fn in fns_to_hash:
        img_path = rodd_images_dir / fn
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image in RODD/images: {img_path}")
        sha_by_fn[fn] = sha256_file(img_path)

    orig_train_shas = {sha_by_fn[fn] for fn in orig_train_fns}

    # orig_val subsets
    orig_val_seen_name = sorted(fn for fn in orig_val_fns if fn in orig_train_fns)
    orig_val_seen_sha = sorted(fn for fn in orig_val_fns if sha_by_fn[fn] in orig_train_shas)
    orig_val_seen_group = sorted(fn for fn in orig_val_fns if groups_map[fn] in orig_train_groups)
    orig_val_unseen_group = sorted(fn for fn in orig_val_fns if groups_map[fn] not in orig_train_groups)

    # Verify incomplete-label fact on orig_val vs orig_val_union
    orig_val_boxes = box_signatures_by_fn(orig_val_gt)
    orig_val_union_boxes = box_signatures_by_fn(orig_val_union_gt)
    orig_val_incomplete = sorted(
        fn for fn in orig_val_fns if orig_val_boxes[fn] != orig_val_union_boxes[fn]
    )

    # v1_test subsets
    v1_test_seen_by_orig_name = sorted(fn for fn in v1_test_fns if fn in orig_train_fns)
    v1_test_seen_by_orig = sorted(fn for fn in v1_test_fns if groups_map[fn] in orig_train_groups)
    v1_test_seen_by_v1_name = sorted(fn for fn in v1_test_fns if fn in v1_train_fns)
    v1_test_seen_by_v1 = sorted(fn for fn in v1_test_fns if groups_map[fn] in v1_train_groups)
    v1_test_unseen_by_both = sorted(
        fn for fn in v1_test_fns
        if (groups_map[fn] not in orig_train_groups) and (groups_map[fn] not in v1_train_groups)
    )

    # v2_test subsets
    v2_test_seen_by_orig_name = sorted(fn for fn in v2_test_fns if fn in orig_train_fns)
    v2_test_seen_by_orig = sorted(fn for fn in v2_test_fns if groups_map[fn] in orig_train_groups)
    v2_test_seen_by_v1_name = sorted(fn for fn in v2_test_fns if fn in v1_train_fns)
    v2_test_seen_by_v1 = sorted(fn for fn in v2_test_fns if groups_map[fn] in v1_train_groups)
    v2_test_unseen_by_both = sorted(
        fn for fn in v2_test_fns
        if (groups_map[fn] not in orig_train_groups) and (groups_map[fn] not in v1_train_groups)
    )

    # v1_test mixed vs not_mixed (real: 0..9, reflected: 10..19)
    v1_id_to_fn = {img["id"]: img["file_name"] for img in v1_test_gt["images"]}
    natures_by_fn = {fn: set() for fn in v1_test_fns}
    for ann in v1_test_gt["annotations"]:
        fn = v1_id_to_fn[ann["image_id"]]
        natures_by_fn[fn].add(ann["category_id"] // 10)
    v1_test_mixed = sorted(fn for fn in v1_test_fns if natures_by_fn[fn] == {0, 1})
    v1_test_not_mixed = sorted(fn for fn in v1_test_fns if natures_by_fn[fn] != {0, 1})

    subset_lists = {
        "orig_val_seen_name": orig_val_seen_name,
        "orig_val_seen_sha": orig_val_seen_sha,
        "orig_val_seen_group": orig_val_seen_group,
        "orig_val_unseen_group": orig_val_unseen_group,
        "v1_test_seen_by_orig": v1_test_seen_by_orig,
        "v1_test_seen_by_v1": v1_test_seen_by_v1,
        "v1_test_unseen_by_both": v1_test_unseen_by_both,
        "v2_test_seen_by_orig": v2_test_seen_by_orig,
        "v2_test_seen_by_v1": v2_test_seen_by_v1,
        "v2_test_unseen_by_both": v2_test_unseen_by_both,
        "v1_test_mixed": v1_test_mixed,
        "v1_test_not_mixed": v1_test_not_mixed,
    }

    measured = {
        "groups_rows": len(groups_map),
        "orig_val_total": len(orig_val_fns),
        "v1_test_total": len(v1_test_fns),
        "v2_test_total": len(v2_test_fns),
        "orig_val_seen_name": len(orig_val_seen_name),
        "orig_val_seen_group": len(orig_val_seen_group),
        "orig_val_unseen_group": len(orig_val_unseen_group),
        "v1_test_seen_by_orig_name": len(v1_test_seen_by_orig_name),
        "v1_test_seen_by_orig": len(v1_test_seen_by_orig),
        "v1_test_seen_by_v1_name": len(v1_test_seen_by_v1_name),
        "v1_test_seen_by_v1": len(v1_test_seen_by_v1),
        "v1_test_unseen_by_both": len(v1_test_unseen_by_both),
        "v2_test_seen_by_orig_name": len(v2_test_seen_by_orig_name),
        "v2_test_seen_by_orig": len(v2_test_seen_by_orig),
        "v2_test_seen_by_v1_name": len(v2_test_seen_by_v1_name),
        "v2_test_seen_by_v1": len(v2_test_seen_by_v1),
        "v2_test_unseen_by_both": len(v2_test_unseen_by_both),
        "v1_test_mixed": len(v1_test_mixed),
        "v1_test_not_mixed": len(v1_test_not_mixed),
    }

    print("Step 1: Subset sizes")
    print(f"  groups.csv rows               : {len(groups_map)}")
    print(f"  orig_val total                : {len(orig_val_fns)}")
    print(f"  orig_val_seen_name            : {len(orig_val_seen_name)}")
    print(f"  orig_val_seen_sha             : {len(orig_val_seen_sha)}")
    print(f"  orig_val_seen_group           : {len(orig_val_seen_group)}")
    print(f"  orig_val_unseen_group         : {len(orig_val_unseen_group)}")
    print(f"  orig_val incomplete labels    : {len(orig_val_incomplete)} (exact match seen_name={orig_val_incomplete == orig_val_seen_name})")
    print(f"  v1_test total                 : {len(v1_test_fns)}")
    print(f"  v1_test_seen_by_orig (name/gp): {len(v1_test_seen_by_orig_name)} / {len(v1_test_seen_by_orig)}")
    print(f"  v1_test_seen_by_v1   (name/gp): {len(v1_test_seen_by_v1_name)} / {len(v1_test_seen_by_v1)}")
    print(f"  v1_test_unseen_by_both        : {len(v1_test_unseen_by_both)}")
    print(f"  v1_test_mixed                 : {len(v1_test_mixed)}")
    print(f"  v1_test_not_mixed             : {len(v1_test_not_mixed)}")
    print(f"  v2_test total                 : {len(v2_test_fns)}")
    print(f"  v2_test_seen_by_orig (name/gp): {len(v2_test_seen_by_orig_name)} / {len(v2_test_seen_by_orig)}")
    print(f"  v2_test_seen_by_v1   (name/gp): {len(v2_test_seen_by_v1_name)} / {len(v2_test_seen_by_v1)}")
    print(f"  v2_test_unseen_by_both        : {len(v2_test_unseen_by_both)}")

    # Check every verified fact
    mismatches = []
    for key, expected in VERIFIED_COUNTS.items():
        actual = measured[key]
        if actual != expected:
            mismatches.append(f"{key}: expected {expected}, got {actual}")

    if not (set(orig_val_seen_name) <= set(orig_val_seen_sha) <= set(orig_val_seen_group)):
        mismatches.append("Subset inclusion violated: seen_name <= seen_sha <= seen_group")

    if orig_val_incomplete != orig_val_seen_name:
        mismatches.append(
            f"orig_val incomplete labels ({len(orig_val_incomplete)}) != orig_val_seen_name ({len(orig_val_seen_name)})"
        )

    if mismatches:
        print("ERROR: Subset verification failed against verified facts:", file=sys.stderr)
        for msg in mismatches:
            print(f"  - {msg}", file=sys.stderr)
        sys.exit(1)

    subset_paths = {}
    for name in sorted(subset_lists.keys()):
        out_path = SUBSETS_DIR / f"{name}.txt"
        write_subset_file(out_path, subset_lists[name])
        subset_paths[name] = out_path

    print(f"Wrote {len(subset_paths)} subset files to {SUBSETS_DIR.relative_to(REPO_ROOT).as_posix()}/ (all verified).")

    return {
        "subset_lists": subset_lists,
        "subset_paths": subset_paths,
        "split_fns": {
            "orig_val": orig_val_fns,
            "v1_test": v1_test_fns,
            "v2_test": v2_test_fns,
        },
        "groups_map": groups_map,
        "train_groups": {
            "r1_orig": orig_train_groups,
            "r2_v1": v1_train_groups,
        },
    }


def classify_seen_by_model(fns: list[str], groups_map: dict[str, str], train_groups: set[str]) -> str:
    if not fns:
        return "no"
    n_seen = sum(1 for fn in fns if groups_map[fn] in train_groups)
    if n_seen == 0:
        return "no"
    if n_seen == len(fns):
        return "yes"
    return "mixed"


def run_score_job(job: dict) -> tuple[str, dict]:
    """Execute evaluation/score.py as a subprocess and return parsed JSON."""
    cmd = [
        sys.executable,
        str(SCORE_SCRIPT),
        "--gt", str(job["gt_path"]),
        "--dets", str(job["dets_path"]),
        "--classes", "20",
        "--out", str(job["out_path"]),
    ]
    if job.get("images_path") is not None:
        cmd.extend(["--images", str(job["images_path"])])
    cmd.extend(job.get("extra_flags", []))

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"evaluation/score.py failed for {job['key']} (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return job["key"], load_json(job["out_path"])


def extract_metrics(score_data: dict) -> dict:
    m = score_data["metrics"]
    return {
        "n_images": int(score_data["n_images"]),
        "n_gt_boxes": int(score_data["n_gt_boxes"]),
        "mAP_cn_AP50": float(m["cn"]["AP50"]),
        "mAP_cn": float(m["cn"]["mAP"]),
        "mAP_c_AP50": float(m["c"]["AP50"]),
        "mAP_c": float(m["c"]["mAP"]),
        "mAP_n_AP50": float(m["n"]["AP50"]),
        "mAP_n": float(m["n"]["mAP"]),
    }


def format_seed_metric_cells(metrics: dict) -> list[str]:
    return [
        str(metrics["n_images"]),
        str(metrics["n_gt_boxes"]),
        fmt_float(metrics["mAP_cn_AP50"]),
        fmt_float(metrics["mAP_cn"]),
        fmt_float(metrics["mAP_c_AP50"]),
        fmt_float(metrics["mAP_c"]),
        fmt_float(metrics["mAP_n_AP50"]),
        fmt_float(metrics["mAP_n"]),
    ]


def compute_summary_rows(seed_metrics_list: list[dict]) -> tuple[list[str], list[str]]:
    """Return formatted metric cells for mean and sample std (ddof=1)."""
    mean_cells = []
    std_cells = []
    n = len(seed_metrics_list)
    for col in METRIC_COLUMNS:
        if col in COUNT_COLUMNS:
            int_vals = [int(m[col]) for m in seed_metrics_list]
            if len(set(int_vals)) == 1:
                mean_cells.append(str(int_vals[0]))
                std_cells.append("0" if n >= 2 else "")
                continue
        vals = np.array([float(m[col]) for m in seed_metrics_list], dtype=np.float64)
        mean_cells.append(fmt_float(float(np.mean(vals))))
        if n >= 2:
            std_cells.append(fmt_float(float(np.std(vals, ddof=1))))
        else:
            std_cells.append("")
    return mean_cells, std_cells


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def build_scoring_plan(detections_dir: Path, subset_info: dict) -> tuple[list[dict], list[Path], list[Path]]:
    """Build all scoring jobs across t0..t5, tracking missing detection files and empty-subset score paths."""
    subset_paths = subset_info["subset_paths"]
    jobs = []
    missing_dets = set()
    empty_score_paths = []

    def add_job(table: str, run: str, split_name: str, variant: str, gt_name: str,
                images_path: Path | None = None, extra_flags: list[str] | None = None):
        key = f"{table}__{run}__{variant}"
        out_path = SCORES_DIR / f"{key}.json"
        if images_path is not None and subset_file_is_empty(images_path):
            empty_score_paths.append(out_path)
            return
        dets_path = detections_dir / f"{run}__{split_name}.json"
        if not dets_path.is_file():
            missing_dets.add(dets_path)
            return
        jobs.append({
            "key": key,
            "table": table,
            "run": run,
            "variant": variant,
            "gt_path": GT_DIR / f"{gt_name}.json",
            "dets_path": dets_path,
            "images_path": images_path,
            "extra_flags": extra_flags or [],
            "out_path": out_path,
        })

    # t0_val_check: r1 on orig_val and r2 on v1_val, standard scoring
    for run, _ in R1_RUNS:
        add_job("t0_val_check", run, "orig_val", "orig_val", "orig_val")
    for run, _ in R2_RUNS:
        add_job("t0_val_check", run, "v1_val", "v1_val", "v1_val")

    # t1_seen_unseen: r1 on orig_val, subsets x {orig_val, orig_val_union}
    t1_subsets = [
        ("all", None),
        ("seen_name", subset_paths["orig_val_seen_name"]),
        ("seen_sha", subset_paths["orig_val_seen_sha"]),
        ("seen_group", subset_paths["orig_val_seen_group"]),
        ("unseen_group", subset_paths["orig_val_unseen_group"]),
    ]
    for gt_name in ("orig_val", "orig_val_union"):
        for subset_name, img_path in t1_subsets:
            variant = f"{gt_name}__{subset_name}"
            for run, _ in R1_RUNS:
                add_job("t1_seen_unseen", run, "orig_val", variant, gt_name, images_path=img_path)

    # t2_scoring_bug: r1 on orig_val, 6 variants
    t2_variants = [
        ("standard", "orig_val", []),
        ("record_wise", "orig_val_records", ["--record-wise"]),
        ("min_score_0_3", "orig_val", ["--min-score", "0.3"]),
        ("only_images_with_dets", "orig_val", ["--only-images-with-dets"]),
        ("min_score_0_3_only_images_with_dets", "orig_val", ["--min-score", "0.3", "--only-images-with-dets"]),
        ("authors", "orig_val_records", ["--authors"]),
    ]
    for variant, gt_name, flags in t2_variants:
        for run, _ in R1_RUNS:
            add_job("t2_scoring_bug", run, "orig_val", variant, gt_name, extra_flags=flags)

    # t3_same_images: all 6 runs on v1_test and v2_test, 4 subsets each
    for split_name in ("v1_test", "v2_test"):
        t3_subsets = [
            ("all", None),
            ("seen_by_orig", subset_paths[f"{split_name}_seen_by_orig"]),
            ("seen_by_v1", subset_paths[f"{split_name}_seen_by_v1"]),
            ("unseen_by_both", subset_paths[f"{split_name}_unseen_by_both"]),
        ]
        for subset_name, img_path in t3_subsets:
            variant = f"{split_name}__{subset_name}"
            for _, runs in MODEL_GROUPS:
                for run, _ in runs:
                    add_job("t3_same_images", run, split_name, variant, split_name, images_path=img_path)

    # t4_missing_labels: r1 on orig_val, orig_val vs orig_val_union, all images
    for gt_name in ("orig_val", "orig_val_union"):
        for run, _ in R1_RUNS:
            add_job("t4_missing_labels", run, "orig_val", gt_name, gt_name)

    # t5_mixed: r2 on v1_test, mixed vs not_mixed
    for subset_name in ("mixed", "not_mixed"):
        img_path = subset_paths[f"v1_test_{subset_name}"]
        for run, _ in R2_RUNS:
            add_job("t5_mixed", run, "v1_test", subset_name, "v1_test", images_path=img_path)

    return jobs, sorted(missing_dets), sorted(set(empty_score_paths))


def write_tables(results: dict[str, dict], subset_info: dict, detections_dir: Path) -> dict:
    """Step 3: Write t0..t5 CSV tables and return parsed data for plotting."""
    written_tables = []
    subset_paths = subset_info["subset_paths"]
    empty_metric_cells = ["0", "0"] + [""] * (len(METRIC_COLUMNS) - 2)

    def has_group_dets(runs_spec, split_name: str) -> bool:
        return any((detections_dir / f"{run}__{split_name}.json").is_file() for run, _ in runs_spec)

    def append_empty_row(rows: list[list[str]], prefix_base: list[str]) -> None:
        rows.append(prefix_base + ["", "", "empty"] + empty_metric_cells)

    def append_group_rows(rows: list[list[str]], prefix_base: list[str], runs_spec, key_fn):
        group_metrics = []
        for run, seed in runs_spec:
            key = key_fn(run)
            if key not in results:
                continue
            m = extract_metrics(results[key])
            group_metrics.append(m)
            rows.append(prefix_base + [run, str(seed), "seed"] + format_seed_metric_cells(m))
        if group_metrics:
            mean_cells, std_cells = compute_summary_rows(group_metrics)
            rows.append(prefix_base + [f"{prefix_base[0]}_mean", "", "mean"] + mean_cells)
            rows.append(prefix_base + [f"{prefix_base[0]}_std", "", "std"] + std_cells)
        return group_metrics

    # 1. t0_val_check.csv
    t0_header = ["model_group", "split", "gt", "run", "seed", "row_type"] + METRIC_COLUMNS
    t0_rows = []
    append_group_rows(
        t0_rows,
        ["r1_orig", "orig_val", "orig_val"],
        R1_RUNS,
        lambda run: f"t0_val_check__{run}__orig_val",
    )
    append_group_rows(
        t0_rows,
        ["r2_v1", "v1_val", "v1_val"],
        R2_RUNS,
        lambda run: f"t0_val_check__{run}__v1_val",
    )
    if t0_rows:
        p = RESULTS_DIR / "t0_val_check.csv"
        write_csv(p, t0_header, t0_rows)
        written_tables.append(p)

    # 2. t1_seen_unseen.csv
    t1_header = ["model_group", "gt", "subset", "run", "seed", "row_type"] + METRIC_COLUMNS
    t1_rows = []
    t1_plot_data = {}
    for gt_name in ("orig_val", "orig_val_union"):
        for subset_name in ("all", "seen_name", "seen_sha", "seen_group", "unseen_group"):
            variant = f"{gt_name}__{subset_name}"
            img_path = None if subset_name == "all" else subset_paths[f"orig_val_{subset_name}"]
            if img_path is not None and subset_file_is_empty(img_path):
                if has_group_dets(R1_RUNS, "orig_val"):
                    append_empty_row(t1_rows, ["r1_orig", gt_name, subset_name])
                continue
            gm = append_group_rows(
                t1_rows,
                ["r1_orig", gt_name, subset_name],
                R1_RUNS,
                lambda run, v=variant: f"t1_seen_unseen__{run}__{v}",
            )
            if gt_name == "orig_val_union" and subset_name in ("all", "seen_group", "unseen_group") and gm:
                t1_plot_data[subset_name] = [m["mAP_cn"] for m in gm]
    if t1_rows:
        p = RESULTS_DIR / "t1_seen_unseen.csv"
        write_csv(p, t1_header, t1_rows)
        written_tables.append(p)

    # 3. t2_scoring_bug.csv
    t2_header = ["model_group", "variant", "gt", "run", "seed", "row_type"] + METRIC_COLUMNS
    t2_rows = []
    t2_specs = [
        ("standard", "orig_val"),
        ("record_wise", "orig_val_records"),
        ("min_score_0_3", "orig_val"),
        ("only_images_with_dets", "orig_val"),
        ("min_score_0_3_only_images_with_dets", "orig_val"),
        ("authors", "orig_val_records"),
    ]
    for variant, gt_name in t2_specs:
        append_group_rows(
            t2_rows,
            ["r1_orig", variant, gt_name],
            R1_RUNS,
            lambda run, v=variant: f"t2_scoring_bug__{run}__{v}",
        )
    if t2_rows:
        p = RESULTS_DIR / "t2_scoring_bug.csv"
        write_csv(p, t2_header, t2_rows)
        written_tables.append(p)

    # 4. t3_same_images.csv
    t3_header = [
        "model_group", "split", "subset", "seen_by_this_model", "run", "seed", "row_type"
    ] + METRIC_COLUMNS
    t3_rows = []
    t3_plot_data = collections.defaultdict(dict)
    groups_map = subset_info["groups_map"]
    train_groups = subset_info["train_groups"]
    subset_lists = subset_info["subset_lists"]
    split_fns = subset_info["split_fns"]

    for split_name in ("v1_test", "v2_test"):
        for subset_name in ("all", "seen_by_orig", "seen_by_v1", "unseen_by_both"):
            fns = split_fns[split_name] if subset_name == "all" else subset_lists[f"{split_name}_{subset_name}"]
            img_path = None if subset_name == "all" else subset_paths[f"{split_name}_{subset_name}"]
            is_empty = img_path is not None and subset_file_is_empty(img_path)
            variant = f"{split_name}__{subset_name}"
            for model_group, runs_spec in MODEL_GROUPS:
                seen_flag = classify_seen_by_model(fns, groups_map, train_groups[model_group])
                if is_empty:
                    if has_group_dets(runs_spec, split_name):
                        append_empty_row(t3_rows, [model_group, split_name, subset_name, seen_flag])
                    continue
                gm = append_group_rows(
                    t3_rows,
                    [model_group, split_name, subset_name, seen_flag],
                    runs_spec,
                    lambda run, v=variant: f"t3_same_images__{run}__{v}",
                )
                if split_name == "v1_test" and subset_name in ("all", "unseen_by_both") and gm:
                    t3_plot_data[model_group][subset_name] = [m["mAP_cn"] for m in gm]
    if t3_rows:
        p = RESULTS_DIR / "t3_same_images.csv"
        write_csv(p, t3_header, t3_rows)
        written_tables.append(p)

    # 5. t4_missing_labels.csv
    t4_header = ["model_group", "gt", "run", "seed", "row_type"] + METRIC_COLUMNS
    t4_rows = []
    for gt_name in ("orig_val", "orig_val_union"):
        append_group_rows(
            t4_rows,
            ["r1_orig", gt_name],
            R1_RUNS,
            lambda run, g=gt_name: f"t4_missing_labels__{run}__{g}",
        )
    if t4_rows:
        p = RESULTS_DIR / "t4_missing_labels.csv"
        write_csv(p, t4_header, t4_rows)
        written_tables.append(p)

    # 6. t5_mixed.csv
    t5_header = ["model_group", "split", "subset", "run", "seed", "row_type"] + METRIC_COLUMNS
    t5_rows = []
    for subset_name in ("mixed", "not_mixed"):
        img_path = subset_paths[f"v1_test_{subset_name}"]
        if subset_file_is_empty(img_path):
            if has_group_dets(R2_RUNS, "v1_test"):
                append_empty_row(t5_rows, ["r2_v1", "v1_test", subset_name])
            continue
        append_group_rows(
            t5_rows,
            ["r2_v1", "v1_test", subset_name],
            R2_RUNS,
            lambda run, s=subset_name: f"t5_mixed__{run}__{s}",
        )
    if t5_rows:
        p = RESULTS_DIR / "t5_mixed.csv"
        write_csv(p, t5_header, t5_rows)
        written_tables.append(p)

    return {
        "written_tables": written_tables,
        "t1_plot_data": t1_plot_data,
        "t3_plot_data": t3_plot_data,
    }


def seed_offsets(n: int, spread: float = 0.08) -> list[float]:
    if n <= 1:
        return [0.0]
    return list(np.linspace(-spread, spread, n))


def make_figures(plot_data: dict, subset_info: dict) -> list[Path]:
    """Step 4: Generate seen_unseen.png and same_images.png at 150 dpi."""
    written_figures = []
    t1_data = plot_data["t1_plot_data"]
    t3_data = plot_data["t3_plot_data"]

    # Figure 1: seen_unseen.png
    required_t1 = ("all", "seen_group", "unseen_group")
    if all(k in t1_data for k in required_t1):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        counts = {
            "all": len(subset_info["split_fns"]["orig_val"]),
            "seen_group": len(subset_info["subset_lists"]["orig_val_seen_group"]),
            "unseen_group": len(subset_info["subset_lists"]["orig_val_unseen_group"]),
        }
        names = {"all": "All", "seen_group": "Seen by R1", "unseen_group": "Not seen by R1"}
        labels = [f"{names[k]}\n(n={counts[k]:,})" for k in required_t1]
        means = [float(np.mean(t1_data[k])) for k in required_t1]
        x = np.arange(len(required_t1))

        fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
        bars = ax.bar(x, means, width=0.52, color=["#4c78a8", "#e45756", "#54a24b"], alpha=0.85, zorder=2)

        dot_labeled = False
        for xi, k in zip(x, required_t1):
            vals = t1_data[k]
            offsets = seed_offsets(len(vals), spread=0.09)
            ax.scatter(
                [xi + off for off in offsets],
                vals,
                color="#111111",
                edgecolors="white",
                linewidths=0.6,
                s=36,
                zorder=4,
                label="Individual seeds" if not dot_labeled else None,
            )
            dot_labeled = True

        for bar, mean_val, k in zip(bars, means, required_t1):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(max([mean_val] + list(t1_data[k])) + 0.025, 1.04),
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Original test images (boxes of both files)")
        ax.set_ylabel(r"mAP$_\mathrm{cn}$ (IoU 0.50:0.95)")
        ax.set_ylim(0.0, 1.10)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()

        out_path = FIGURES_DIR / "seen_unseen.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        written_figures.append(out_path)
    else:
        print("Skipping seen_unseen.png: missing required r1_orig orig_val detections.")

    # Figure 2: same_images.png
    required_t3_subsets = ("all", "unseen_by_both")
    has_t3 = all(
        mg in t3_data and all(s in t3_data[mg] for s in required_t3_subsets)
        for mg in ("r1_orig", "r2_v1")
    )
    if has_t3:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        counts = {
            "all": len(subset_info["split_fns"]["v1_test"]),
            "unseen_by_both": len(subset_info["subset_lists"]["v1_test_unseen_by_both"]),
        }
        x = np.arange(len(required_t3_subsets))
        width = 0.34

        r1_means = [float(np.mean(t3_data["r1_orig"][s])) for s in required_t3_subsets]
        r2_means = [float(np.mean(t3_data["r2_v1"][s])) for s in required_t3_subsets]

        fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=150)
        bars_r1 = ax.bar(
            x - width / 2.0, r1_means, width=width, color="#e45756", alpha=0.85,
            label="R1 (trained on the original split)", zorder=2,
        )
        bars_r2 = ax.bar(
            x + width / 2.0, r2_means, width=width, color="#4c78a8", alpha=0.85,
            label="R2 (trained on v1)", zorder=2,
        )

        dot_labeled = False
        for xi, s in zip(x, required_t3_subsets):
            for center, mg in ((xi - width / 2.0, "r1_orig"), (xi + width / 2.0, "r2_v1")):
                vals = t3_data[mg][s]
                offsets = seed_offsets(len(vals), spread=0.06)
                ax.scatter(
                    [center + off for off in offsets],
                    vals,
                    color="#111111",
                    edgecolors="white",
                    linewidths=0.6,
                    s=34,
                    zorder=4,
                    label="Individual seeds" if not dot_labeled else None,
                )
                dot_labeled = True

        for bars, means, mg in ((bars_r1, r1_means, "r1_orig"), (bars_r2, r2_means, "r2_v1")):
            for bar, mean_val, s in zip(bars, means, required_t3_subsets):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(max([mean_val] + list(t3_data[mg][s])) + 0.025, 1.04),
                    f"{mean_val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        ax.set_xticks(x)
        names = {"all": "All v1-test images", "unseen_by_both": "Seen by neither model"}
        ax.set_xticklabels([f"{names[s]}\n(n={counts[s]:,})" for s in required_t3_subsets])
        ax.set_ylabel(r"mAP$_\mathrm{cn}$ (IoU 0.50:0.95)")
        ax.set_ylim(0.0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
        ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=True)
        fig.tight_layout()

        out_path = FIGURES_DIR / "same_images.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        written_figures.append(out_path)
    else:
        print("Skipping same_images.png: missing required r1_orig or r2_v1 v1_test detections.")

    return written_figures


def main():
    args = parse_args()

    # Step 1: subsets
    subset_info = build_and_verify_subsets()
    if args.subsets_only:
        return

    detections_dir = Path(args.detections)
    if not detections_dir.is_absolute():
        detections_dir = REPO_ROOT / detections_dir

    # Step 2: scoring
    jobs, missing_dets, empty_score_paths = build_scoring_plan(detections_dir, subset_info)
    if missing_dets:
        print(f"Note: {len(missing_dets)} detection file(s) missing; corresponding rows will be skipped:")
        for p in missing_dets:
            print(f"  - {p}")

    if not jobs:
        print("No detection files found; skipped scoring, tables, and figures.")
        return

    for p in empty_score_paths:
        if p.exists():
            p.unlink()

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    max_workers = min(4, os.cpu_count() or 1)
    print(f"Step 2: Running {len(jobs)} evaluation/score.py job(s) (workers={max_workers})...")
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for key, score_json in pool.map(run_score_job, jobs):
            results[key] = score_json
    print(f"Completed {len(results)} scoring job(s) in {SCORES_DIR.relative_to(REPO_ROOT).as_posix()}/.")

    # Step 3: tables
    plot_data = write_tables(results, subset_info, detections_dir)
    print(f"Step 3: Wrote {len(plot_data['written_tables'])} CSV table(s):")
    for p in plot_data["written_tables"]:
        print(f"  - {p.relative_to(REPO_ROOT).as_posix()}")

    # Step 4: figures
    written_figures = make_figures(plot_data, subset_info)
    print(f"Step 4: Wrote {len(written_figures)} figure(s):")
    for p in written_figures:
        print(f"  - {p.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
