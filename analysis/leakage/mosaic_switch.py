"""Best validation mAP before and after mosaic is switched off, for the six leakage runs.
Usage (from the repository root):  python analysis/leakage/mosaic_switch.py
Reads the per-epoch history Ultralytics stores in runs/<run>/weights/best.pt (key train_results) and
writes results/leakage/mosaic_switch.csv. Mosaic is off for the last close_mosaic epochs of the
planned run (epochs > epochs - close_mosaic), so runs that stop early get fewer epochs without it.
Metric: Ultralytics' validation mAP50-95 on the run's own validation set.
"""
import csv
from pathlib import Path
import torch

RUNS = ["r1_orig_s0", "r1_orig_s1", "r1_orig_s2", "r2_v1_s0", "r2_v1_s1", "r2_v1_s2"]
rows = []
for r in RUNS:
    ck = torch.load(Path("runs") / r / "weights" / "best.pt", map_location="cpu", weights_only=False)
    args, tr = ck["train_args"], ck["train_results"]
    switch = args["epochs"] - args["close_mosaic"]
    before = [m for e, m in zip(tr["epoch"], tr["metrics/mAP50-95(B)"]) if e <= switch]
    after = [m for e, m in zip(tr["epoch"], tr["metrics/mAP50-95(B)"]) if e > switch]
    rows.append({"run": r, "epochs_run": tr["epoch"][-1], "epochs_without_mosaic": len(after),
                 "best_before": round(max(before), 4), "best_after": round(max(after), 4) if after else "",
                 "change": round(max(after) - max(before), 4) if after else ""})
with open("results/leakage/mosaic_switch.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for x in rows: print(x)
