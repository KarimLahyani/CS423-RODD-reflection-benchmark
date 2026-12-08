#!/usr/bin/env python3
"""
analysis/detector_v2/build_runs_csv.py

Builds results/detector_v2/runs.csv: one line per training run of R3 (M20 on v2) and R4 (M10 on v2),
including the four first runs that stopped early (patience 10) and the four reruns with patience 50.

Every value is read from the run's own files in RUNS_DIR/<run>/ (default: ../runs next to the repo):
  args.yaml    seed, data (-> model M20/M10), patience, epochs, save_dir (-> machine)
  results.csv  epochs run (rows), best epoch (max metrics/mAP50-95(B), which is how Ultralytics
               8.4.216 picks best.pt: fitness weights [0,0,0,1] in ultralytics/utils/metrics.py),
               minutes (last value of the 'time' column, cumulative seconds / 60),
               best val mAP50 and mAP50-95 (Ultralytics' own numbers, not score.py)
  DONE.txt     GPU and git commit (written by the training notebook; only the _p50 runs have it)
Values that no file records are written as "not recorded".

Usage (repo root):  .venv/Scripts/python.exe analysis/detector_v2/build_runs_csv.py [--runs-dir DIR]
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "detector_v2" / "runs.csv"

RUNS = ["r3_v2_s0", "r3_v2_s1", "r3_v2_s2", "r4_v2_s0",
        "r3_v2_s0_p50", "r3_v2_s1_p50", "r3_v2_s2_p50", "r4_v2_s0_p50"]
NOT_RECORDED = "not recorded"


def read_args_yaml(path):
    """Flat 'key: value' reader (Ultralytics writes args.yaml flat); avoids a yaml dependency."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line and not line.startswith((" ", "#")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def read_done(path):
    if not path.exists():
        return {}
    out = {"finished": False}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line == "finished":
            out["finished"] = True
        elif "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def read_results(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(fh)]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {
        "epochs_run": len(rows),
        "last_epoch": int(float(rows[-1]["epoch"])),
        "best_epoch": int(float(best["epoch"])),
        "best_val_mAP50": float(best["metrics/mAP50(B)"]),
        "best_val_mAP50_95": float(best["metrics/mAP50-95(B)"]),
        "minutes": round(float(rows[-1]["time"]) / 60.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT.parent / "runs"))
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)

    lines = []
    for run in RUNS:
        d = runs_dir / run
        a = read_args_yaml(d / "args.yaml")
        r = read_results(d / "results.csv")
        done = read_done(d / "DONE.txt")
        assert a["name"] == run, f"{run}: args.yaml name is {a['name']}"

        n_classes = 20 if "/20class/" in a["data"] else 10 if "/10class/" in a["data"] else None
        assert n_classes, f"{run}: cannot tell 10/20 classes from data={a['data']}"
        machine = "Colab (own account)" if a["save_dir"].startswith("/content") else NOT_RECORDED
        epochs_set, patience = int(a["epochs"]), int(a["patience"])
        finished_all = r["epochs_run"] == epochs_set
        early_stopped = not finished_all and r["epochs_run"] == r["best_epoch"] + patience

        if run.endswith("_p50"):
            status = "used" if (finished_all and done.get("finished")) else "CHECK"
            note = "rerun with patience 50 (deviation from configs/train.yaml patience 10)"
        else:
            status = "early-stopped, not scored" if early_stopped else "CHECK"
            note = (f"stopped by patience {patience} at epoch {r['last_epoch']}, best epoch {r['best_epoch']}; "
                    "replaced by the _p50 rerun; weights not kept")

        lines.append({
            "run": run,
            "experiment": "R3" if n_classes == 20 else "R4",
            "model": f"M{n_classes}",
            "dataset": "v2",
            "seed": int(a["seed"]),
            "machine": machine,
            "gpu": done.get("gpu", NOT_RECORDED),
            "minutes": r["minutes"],
            "git_commit": done.get("commit", NOT_RECORDED),
            "ultralytics_model": a["model"],
            "epochs_set": epochs_set,
            "patience": patience,
            "epochs_run": r["epochs_run"],
            "best_epoch": r["best_epoch"],
            "best_val_mAP50_ultralytics": f"{r['best_val_mAP50']:.4f}",
            "best_val_mAP50_95_ultralytics": f"{r['best_val_mAP50_95']:.4f}",
            "status": status,
            "note": note,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(lines)
    for l in lines:
        print(f"{l['run']:14s} {l['model']} seed {l['seed']} {l['gpu']:12s} {l['minutes']:6.1f} min "
              f"commit {l['git_commit']:12s} epochs {l['epochs_run']:2d} best {l['best_epoch']:2d}  {l['status']}")
    print(f"wrote {OUT}")
    if any(l["status"] == "CHECK" for l in lines):
        raise SystemExit("some runs have status CHECK: look at them")


if __name__ == "__main__":
    main()
