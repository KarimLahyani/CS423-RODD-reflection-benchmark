# Leakage analysis

Scripts for generating detections on the trained R1 (`orig`) and R2 (`v1`) YOLO models and measuring the impact of train/val leakage, missing labels, and the authors' evaluation bugs on RODD.

## Commands

All commands use `.venv/Scripts/python.exe` from the repository root.

1. Dry-run the 18 prediction jobs (touches nothing):
   ```powershell
   $env:DRY_RUN="1"
   .venv/Scripts/python.exe analysis/leakage/predict_runs.py
   ```
2. Run the 18 prediction jobs (skips any output file that already exists):
   ```powershell
   .venv/Scripts/python.exe analysis/leakage/predict_runs.py
   ```
3. Build and verify only the image subset lists:
   ```powershell
   .venv/Scripts/python.exe analysis/leakage/analyze.py --subsets-only
   ```
4. Run the full analysis (subsets, scoring via `evaluation/score.py`, CSV tables, and figures):
   ```powershell
   .venv/Scripts/python.exe analysis/leakage/analyze.py --detections results/leakage/detections
   ```

## Inputs

- Read-only RODD files: `RODD/annotations/instances_train2017.json`, `RODD/images/` (SHA-256 hashing for exact-byte duplicate detection).
- Read-only split metadata: `data_prep/splits/v1/groups.csv`, `data_prep/splits/v1/split.csv`.
- Read-only COCO ground truth (from `evaluation/make_gt.py --all`): `datasets/gt/{orig_val,orig_val_union,orig_val_records,v1_val,v1_test,v2_test}.json`.
- Read-only trained weights (git-ignored): `runs/{r1_orig_s0,r1_orig_s1,r1_orig_s2,r2_v1_s0,r2_v1_s1,r2_v1_s2}/weights/best.pt`.
- Read-only image folders: `datasets/{orig/20class/images/val, v1/20class/images/val, v1/20class/images/test, v2/20class/images/test}`.

## Outputs

- `results/leakage/detections/<run>__<dataset>_<split>.json` (git-ignored; 18 files from `predict_runs.py`).
- `results/leakage/subsets/*.txt` (12 sorted image-name lists).
- `results/leakage/scores/<table>__<run>__<variant>.json` (raw `evaluation/score.py --classes 20` outputs).
- `results/leakage/t{0,1,2,3,4,5}_*.csv` (per-seed rows plus mean and sample standard deviation rows; empty subsets such as `v1_test_seen_by_v1` are not scored and appear as a single `row_type=empty` row per model group with `n_images=0`, `n_gt_boxes=0`, and blank mAP cells).
- `figures/leakage/{seen_unseen,same_images}.png` (150 dpi bar charts with individual seed dots).

## Tables

- **`t0_val_check.csv`**: Shows standard `evaluation/score.py` validation mAP for `r1_orig` on `orig_val` and `r2_v1` on `v1_val` as a sanity check against Ultralytics' own validation numbers from training; it does not provide a leak-free cross-model comparison because `r1_orig` and `r2_v1` are evaluated on different image sets and `orig_val` is leaked.
- **`t1_seen_unseen.csv`**: Shows how `r1_orig` performance on `orig_val` changes across `all`, `seen_name`, `seen_sha`, `seen_group`, and `unseen_group` under both `orig_val.json` and `orig_val_union.json`; `orig_val` scores mix leakage with missing labels unless the union GT (`orig_val_union.json`) is used, so only the union GT rows isolate train/val leakage from incomplete annotations.
- **`t2_scoring_bug.csv`**: Shows the separate and combined effects of `--record-wise`, `--min-score 0.3`, `--only-images-with-dets`, and `--authors` on `r1_orig` over `orig_val`, where `--authors` keeps the annotation-id-0 quirk (`orig_val_records.json` without ID renumbering); it does not measure train/val leakage because every variant is evaluated on the same leaked `orig_val` split.
- **`t3_same_images.csv`**: Compares `r1_orig` and `r2_v1` on identical subsets of `v1_test` and `v2_test` (`all`, `seen_by_orig`, `seen_by_v1`, `unseen_by_both`) with a `seen_by_this_model` flag (`yes`, `no`, or `mixed`); `t3` `"all"` rows for `r1` are inflated by training-set overlap (95.1% on `v1_test`, 92.4% on `v2_test`), and `r2` on `v2_test` `"all"` is likewise mixed (49.4% overlap), so only `unseen_by_both` is leak-free for both models.
- **`t4_missing_labels.csv`**: Shows the aggregate drop on `orig_val` caused solely by missing ground-truth boxes when switching from `orig_val.json` to `orig_val_union.json` across all 7,570 images; it does not separate seen from unseen images (which is broken down in `t1_seen_unseen.csv`).
- **`t5_mixed.csv`**: Shows `r2_v1` performance (primarily `mAP_n`) on `v1_test` images containing both real and reflected boxes (`mixed`, 260 images) versus images with only one nature (`not_mixed`, 5,715 images); it does not measure `r1_orig` or capture cross-session generalization (which requires `v2`).

## Report tables and dataset composition (`report_tables.py`)

- **Reads**: `results/leakage/t0..t5_*.csv`, `RODD/annotations/instances_{train,val}2017.json`, `data_prep/splits/{v1,v2}/split.csv`, and `data_prep/splits/excluded_images.csv`.
- **Writes**: `results/leakage/report/leakage_tables.md`, `results/leakage/report/composition.md`, `results/leakage/report/composition_source.csv`, `results/leakage/report/composition_splits.csv`, and `results/leakage/report/composition_orientation.csv`.
- **Command**:
  ```powershell
  .venv/Scripts/python.exe analysis/leakage/report_tables.py
  ```

## Bootstrap confidence intervals (`bootstrap.py`)

- **Reads**: `results/leakage/detections/<run>__<split>.json`, `datasets/gt/{v1_test,v2_test,orig_val_union}.json`, `results/leakage/subsets/{v1_test_unseen_by_both,v2_test_unseen_by_both,orig_val_unseen_group,v1_test_mixed}.txt`, and `results/leakage/{t1_seen_unseen,t3_same_images,t5_mixed}.csv` (for identity checks and fixed reference means). Scores via `evaluation/score.py:evaluate_coco`.
- **Writes**: `results/leakage/report/bootstrap.csv` and `results/leakage/report/bootstrap.md`.
- **Command**:
  ```powershell
  .venv/Scripts/python.exe analysis/leakage/bootstrap.py
  ```
  Pass `--resamples 20` for a quick verification run.
- **Interpretation**: Each 95% bootstrap interval represents the range where the difference falls in 95% of resampled test sets (or where the subset mAP falls for single-subset intervals).
