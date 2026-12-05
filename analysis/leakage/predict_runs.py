#!/usr/bin/env python3
"""
analysis/leakage/predict_runs.py

Local prediction runner for Leakage analysis.
Runs evaluation/predict.py unchanged on the 6 explicitly listed models across
their target evaluation splits (18 jobs total), writing detections to:
  results/leakage/detections/<run>__<dataset>_<split>.json

Set DRY_RUN=1 to list all 18 jobs without touching the filesystem.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICT_SCRIPT = REPO_ROOT / "evaluation" / "predict.py"
OUT_DIR = REPO_ROOT / "results" / "leakage" / "detections"

R1_RUNS = (
    "r1_orig_s0",
    "r1_orig_s1",
    "r1_orig_s2",
)
R2_RUNS = (
    "r2_v1_s0",
    "r2_v1_s1",
    "r2_v1_s2",
)
ALL_RUNS = R1_RUNS + R2_RUNS

IMAGE_DIRS = {
    "v1_test": REPO_ROOT / "datasets" / "v1" / "20class" / "images" / "test",
    "v2_test": REPO_ROOT / "datasets" / "v2" / "20class" / "images" / "test",
    "orig_val": REPO_ROOT / "datasets" / "orig" / "20class" / "images" / "val",
    "v1_val": REPO_ROOT / "datasets" / "v1" / "20class" / "images" / "val",
}

IMGSZ = 640
CONF = 0.001
MAX_DET = 100
DEVICE = "0"


def build_jobs():
    """Return the exact list of 18 (run, split_name) prediction jobs."""
    jobs = []
    for run in ALL_RUNS:
        jobs.append((run, "v1_test"))
    for run in ALL_RUNS:
        jobs.append((run, "v2_test"))
    for run in R1_RUNS:
        jobs.append((run, "orig_val"))
    for run in R2_RUNS:
        jobs.append((run, "v1_val"))
    return jobs


def weight_path(run: str) -> Path:
    return REPO_ROOT / "runs" / run / "weights" / "best.pt"


def output_path(run: str, split_name: str) -> Path:
    return OUT_DIR / f"{run}__{split_name}.json"


def check_inputs():
    """Verify evaluation/predict.py, all 6 weight files, and all 4 image folders exist."""
    missing = []
    if not PREDICT_SCRIPT.is_file():
        missing.append(f"predict script: {PREDICT_SCRIPT}")
    for run in ALL_RUNS:
        wp = weight_path(run)
        if not wp.is_file():
            missing.append(f"weights ({run}): {wp}")
    for split_name, img_dir in IMAGE_DIRS.items():
        if not img_dir.is_dir():
            missing.append(f"images ({split_name}): {img_dir}")
    if missing:
        print("Error: missing required inputs before starting predictions:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(1)


def count_detections(json_path: Path) -> int:
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return len(data)


def main():
    check_inputs()
    jobs = build_jobs()
    total = len(jobs)
    dry_run = os.environ.get("DRY_RUN", "") == "1"

    if dry_run:
        print(f"DRY_RUN=1: {total} prediction jobs (no files or directories created):")
        for idx, (run, split_name) in enumerate(jobs, 1):
            wp = weight_path(run).relative_to(REPO_ROOT).as_posix()
            img_dir = IMAGE_DIRS[split_name].relative_to(REPO_ROOT).as_posix()
            out_file = output_path(run, split_name)
            out_rel = out_file.relative_to(REPO_ROOT).as_posix()
            status = "would_skip (exists)" if out_file.exists() else "would_run"
            print(
                f"[{idx:02d}/{total}] {status} | {out_rel} | "
                f"weights={wp} | images={img_dir} | "
                f"--imgsz {IMGSZ} --conf {CONF} --max-det {MAX_DET} --device {DEVICE}"
            )
        return

    for idx, (run, split_name) in enumerate(jobs, 1):
        wp = weight_path(run)
        img_dir = IMAGE_DIRS[split_name]
        out_file = output_path(run, split_name)
        out_rel = out_file.relative_to(REPO_ROOT).as_posix()

        if out_file.exists():
            n_dets = count_detections(out_file)
            print(
                f"[{idx:02d}/{total}] skipped  {out_rel}  detections={n_dets}  minutes=0.00",
                flush=True,
            )
            continue

        cmd = [
            sys.executable,
            str(PREDICT_SCRIPT),
            "--weights", str(wp),
            "--images", str(img_dir),
            "--out", str(out_file),
            "--imgsz", str(IMGSZ),
            "--conf", str(CONF),
            "--max-det", str(MAX_DET),
            "--device", DEVICE,
        ]
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        elapsed_min = (time.monotonic() - t0) / 60.0

        if proc.returncode != 0:
            print(
                f"[{idx:02d}/{total}] FAILED   {out_rel}  returncode={proc.returncode}  minutes={elapsed_min:.2f}",
                file=sys.stderr,
                flush=True,
            )
            if proc.stdout:
                print(proc.stdout, file=sys.stderr, end="")
            if proc.stderr:
                print(proc.stderr, file=sys.stderr, end="")
            sys.exit(proc.returncode)

        n_dets = count_detections(out_file)
        print(
            f"[{idx:02d}/{total}] written  {out_rel}  detections={n_dets}  minutes={elapsed_min:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
