# Clean splits for the RODD reflected-object detection benchmark

CS 423 Computer Vision (Fall 2026), Özyeğin University.
Team: Karim Lahyani, Mohamed Elayadi, Ahmad Kosaele.

RODD (Wu et al., CVM 2025) is a benchmark where a detector must say whether each object is
**real** or **reflected**. Our audit of the released annotation files found:

- **Train/val leakage:** 2,968 file names appear in both `instances_train2017.json` and `instances_val2017.json`.
- **Duplicate images:** 2,941 groups of byte-identical files, 1,426 of them spanning train and val.
- **One box per record:** a photo with k objects is stored as k records. The authors' scorer evaluates each record
  separately, so the other objects in the photo count as false positives and the photo is scored k times.
- **Label conflicts:** 5 images where the same box carries two different labels (excluded).
- **Burst-shot leakage:** many phone photos were taken seconds apart; near-identical shots end up in different splits.

This repository builds two clean splits of the 19,519 annotated images (32,468 boxes; 10 classes × {real, reflected})
and uses them for three studies:

1. **Leakage:** how much the original split and scoring inflate the reported scores (YOLOv10s trained on the original split and on v1).
2. **Detector on v2:** a 20-class (real/reflected) and a 10-class YOLOv10s on the session-disjoint split, with an error analysis.
3. **Classical baseline and cues:** HOG + linear SVM on the ground-truth boxes, a context test, a test of whether
   the photo alone (object hidden) gives away "reflected", and a source-controlled test on photos that hold both natures.

| Split | Rule | Definition |
|---|---|---|
| `v1` (deduplicated) | Same image, exact copy (SHA-256), near-duplicate (dHash ≤ 6) or same source photo → same split | `data_prep/splits/v1/split.csv` |
| `v2` (session-disjoint) | Whole capture sessions (gap > 120 s; same-day revisits merged) stay in one split | `data_prep/splits/v2/split.csv` |

Both are ~60 / 10 / 30 train / val / test. Full numbers, method and limitations: [`data_prep/REPORT.md`](data_prep/REPORT.md).

## Layout

```
RODD/             the authors' dataset (git-ignored); download from github.com/jirouvan/ROD
data_prep/        building the clean splits
  scripts/        01_hash_images → 02_merge → 03_group → 04_split → build_v2_split → 05_verify → 06_export_splits;
                  make_contact_sheets.py (inspection sheets in figures/data/)
  checks/         independent checks (check.py for v1, check_v2.py for v2), audit_counts.py (duplicate counts)
                  + SHA-256 of the original annotation files
  splits/         split definitions (CSV) and supporting tables (groups, sessions, excluded images, stats)
  REPORT.md       full data report
conversion/       export_yolo.py: splits → YOLO datasets in datasets/ (git-ignored)
configs/          train.yaml: shared YOLO training settings
colab/            train_colab.ipynb: trains YOLO runs on a Colab GPU (all runs were trained on Colab)
runs/             trained weights runs/<run>/weights/best.pt (git-ignored; R1/R2 in the weights-r1-r2 release, R3/R4 in weights-r3-r4)
evaluation/       make_gt.py, predict.py (model → detections), score.py (detections → scores), test_score.py
baselines/
  hog_svm/        hog_svm.py: HOG + linear SVM on the ground-truth boxes (orig, v1, v2)
analysis/
  leakage/        predict_runs.py → analyze.py → report_tables.py, bootstrap.py, mosaic_switch.py
  detector_v2/    M20 vs M10, error analysis, hand check of score.py, report tables and figures
  classical/      shortcut.py (object hidden), context_crops.py (tight vs enlarged boxes),
                  source_control.py (file-name rule, hidden object with ResNet-18, mixed photos),
                  classical_experiments_colab.ipynb (runs the baseline, shortcut and context steps on Colab)
results/          small result files only, one folder per study: leakage/, detector_v2/, classical/,
                  each with a runs.csv (detections git-ignored)
figures/          data/ (inspection sheets, label errors), leakage/, detector_v2/
requirements.txt  install with: pip install -r requirements.txt
```

## Reproduce

Environment: Python 3.10 or newer (tested with 3.13), packages from `requirements.txt`. Steps 5, 7 and 8
need a CUDA GPU with a CUDA build of PyTorch (see pytorch.org), or Google Colab with a T4 GPU.
All commands run from the repository root.

1. Download RODD from [github.com/jirouvan/ROD](https://github.com/jirouvan/ROD) and place it at `RODD/`
   (`RODD/images/`, `RODD/annotations/`).
2. Check you have the same annotation files (Linux, macOS or Git Bash; `data_prep/checks/check.py` in step 3
   repeats this check in Python):
   `(cd RODD/annotations && sha256sum -c ../../data_prep/checks/original_annotations.sha256)`
3. Clean splits:
   ```
   pip install -r requirements.txt
   python data_prep/scripts/01_hash_images.py RODD data_prep/cache/hashes.csv
   python data_prep/scripts/02_merge.py
   python data_prep/scripts/03_group.py
   python data_prep/scripts/04_split.py
   python data_prep/scripts/build_v2_split.py
   python data_prep/scripts/05_verify.py
   python data_prep/scripts/06_export_splits.py
   python data_prep/checks/check.py
   python data_prep/checks/check_v2.py
   python data_prep/checks/audit_counts.py
   ```
   Generated COCO files go to `data_prep/out/` (git-ignored, regenerable).
4. YOLO datasets and ground truth for scoring (compare the printed label hashes with
   [`conversion/README.md`](conversion/README.md)):
   ```
   python conversion/export_yolo.py
   python evaluation/make_gt.py --all
   python evaluation/test_score.py
   ```
5. Training: every run is `YOLO("yolov10s.pt").train(cfg="configs/train.yaml", data=..., seed=...)`
   (50 epochs, SGD, patience 10 in `configs/train.yaml`). All runs were trained on a Colab T4 with
   [`colab/train_colab.ipynb`](colab/train_colab.ipynb) (it expects `RODD.zip` in `MyDrive/CS423_RODD/`), which resumes after a disconnect. Each entry of its `RUNS`
   list gives the run name, dataset, class set, seed and patience: `r1_orig_s{0,1,2}` and `r2_v1_s{0,1,2}`
   (20 classes on orig and v1, patience 10), then, commented out, the v2 runs `r3_v2_s{0,1,2}_p50` (20 classes)
   and `r4_v2_s{0,1,2}_p50` (10 classes, `datasets/v2/10class`). The v2 runs use patience 50, because with
   patience 10 three of the four first v2 runs stopped after 11 epochs. Their weights are in the
   [`weights-r3-r4` release](https://github.com/KarimLahyani/CS423-RODD-reflection-benchmark/releases/tag/weights-r3-r4). All runs, kept and not,
   are listed in `results/leakage/runs.csv` and `results/detector_v2/runs.csv`.
6. Detections and scores for one model: `evaluation/predict.py` then `evaluation/score.py`
   (options in [`evaluation/README.md`](evaluation/README.md)).
7. Leakage study (needs the six `r1`/`r2` weights and a CUDA GPU for the predictions). The weights are in
   the [`weights-r1-r2` release](https://github.com/KarimLahyani/CS423-RODD-reflection-benchmark/releases/tag/weights-r1-r2);
   save each as `runs/<run>/weights/best.pt` (e.g. `r1_orig_s0.pt` → `runs/r1_orig_s0/weights/best.pt`):
   ```
   python analysis/leakage/predict_runs.py
   python analysis/leakage/analyze.py --detections results/leakage/detections
   python analysis/leakage/bootstrap.py
   python analysis/leakage/report_tables.py
   python analysis/leakage/mosaic_switch.py
   ```
   Details: [`analysis/leakage/README.md`](analysis/leakage/README.md).
8. Detector on v2 (needs the six `r3`/`r4` weights from the `weights-r3-r4` release, saved as
   `runs/<run>/weights/best.pt`, and a CUDA GPU for the predictions). Detections for the six runs (POSIX
   shell; in PowerShell, run the `predict.py` line by hand for each run and split):
   ```
   for r in r3_v2_s0_p50 r3_v2_s1_p50 r3_v2_s2_p50 r4_v2_s0_p50 r4_v2_s1_p50 r4_v2_s2_p50; do
     for s in val test; do
       python evaluation/predict.py --weights runs/$r/weights/best.pt --images datasets/v2/20class/images/$s --out results/detector_v2/detections/${r}__v2_$s.json
     done
   done
   ```
   Scores: each R3 (20-class) run picks its threshold on val, which is then fixed for test (0.24, 0.17 and 0.18
   for seeds 0, 1 and 2, the `conf` in the val score file); the R4 (10-class) runs are scored without a
   threshold, which `pick_m10_conf.py` picks below:
   ```
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r3_v2_s0_p50__v2_val.json --classes 20 --pick-conf --out results/detector_v2/scores/r3_v2_s0_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r3_v2_s0_p50__v2_test.json --classes 20 --conf 0.24 --out results/detector_v2/scores/r3_v2_s0_p50__v2_test.json
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r3_v2_s1_p50__v2_val.json --classes 20 --pick-conf --out results/detector_v2/scores/r3_v2_s1_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r3_v2_s1_p50__v2_test.json --classes 20 --conf 0.17 --out results/detector_v2/scores/r3_v2_s1_p50__v2_test.json
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r3_v2_s2_p50__v2_val.json --classes 20 --pick-conf --out results/detector_v2/scores/r3_v2_s2_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r3_v2_s2_p50__v2_test.json --classes 20 --conf 0.18 --out results/detector_v2/scores/r3_v2_s2_p50__v2_test.json
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r4_v2_s0_p50__v2_val.json --classes 10 --out results/detector_v2/scores/r4_v2_s0_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r4_v2_s0_p50__v2_test.json --classes 10 --out results/detector_v2/scores/r4_v2_s0_p50__v2_test.json
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r4_v2_s1_p50__v2_val.json --classes 10 --out results/detector_v2/scores/r4_v2_s1_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r4_v2_s1_p50__v2_test.json --classes 10 --out results/detector_v2/scores/r4_v2_s1_p50__v2_test.json
   python evaluation/score.py --gt datasets/gt/v2_val.json --dets results/detector_v2/detections/r4_v2_s2_p50__v2_val.json --classes 10 --out results/detector_v2/scores/r4_v2_s2_p50__v2_val.json
   python evaluation/score.py --gt datasets/gt/v2_test.json --dets results/detector_v2/detections/r4_v2_s2_p50__v2_test.json --classes 10 --out results/detector_v2/scores/r4_v2_s2_p50__v2_test.json
   ```
   Detections are git-ignored. Then:
   ```
   python analysis/detector_v2/pick_m10_conf.py --run r4_v2_s0_p50
   python analysis/detector_v2/pick_m10_conf.py --run r4_v2_s1_p50
   python analysis/detector_v2/pick_m10_conf.py --run r4_v2_s2_p50
   python analysis/detector_v2/m20_vs_m10.py
   python analysis/detector_v2/error_analysis.py
   python analysis/detector_v2/score_hand_check.py
   python analysis/detector_v2/tables_figures.py
   python analysis/detector_v2/failure_figure_compact.py
   ```
   Inputs and outputs are listed at the top of each script. `tables_figures.py` rebuilds the tables in
   `results/detector_v2/report/` and the per-category figures; it skips `failure_examples.png` and its `f3` table,
   which need the drawn failure images (not in git). `failure_figure_compact.py` draws the report's failure
   figure, `figures/detector_v2/failure_examples_compact.png`, and its `f4` table from the hand tags in
   `results/detector_v2/error_analysis/failures_to_tag/tagging_sheet.csv`. Two more scripts need files that
   are not in the repository: `build_runs_csv.py --runs-dir DIR` rebuilds `results/detector_v2/runs.csv` from
   the full training folders, and `error_analysis_failures_to_tag.py` redraws the 30 sampled failures for
   tagging (it will not overwrite a tagging sheet that already holds tags).
9. Classical baseline and cues:
   ```
   python baselines/hog_svm/hog_svm.py --datasets orig v1
   python baselines/hog_svm/hog_svm.py --datasets v2 --c-grid 0.001 0.01 0.1
   python analysis/classical/shortcut.py count --rodd RODD
   python analysis/classical/shortcut.py svm --rodd RODD --datasets v1 v2
   python analysis/classical/context_crops.py --features hog
   python analysis/classical/context_crops.py --features resnet --device cuda
   python analysis/classical/source_control.py --device cuda
   ```
   The ResNet-18 steps fall back to the CPU (slower) when no GPU is found. On Colab,
   `analysis/classical/classical_experiments_colab.ipynb` runs the baseline, shortcut and context steps; it
   expects `RODD.zip` at the top of `MyDrive` (not in `MyDrive/CS423_RODD/` like the training notebook).
   Details, including why v2 uses a lower C grid: [`baselines/hog_svm/README.md`](baselines/hog_svm/README.md),
   [`analysis/classical/README.md`](analysis/classical/README.md).

## Credits

- Dataset and original code: Y. Wu, Z. Wang, Y. Wu, L. Huang, H. Zhou, S. Li,
  "Towards Reflected Object Detection: A Benchmark", CVM 2025 (arXiv:2407.05575),
  [github.com/jirouvan/ROD](https://github.com/jirouvan/ROD) (GPL-3.0). Used for coursework only.
- Libraries and pretrained models: Ultralytics YOLOv10-S (`ultralytics`), ImageNet-pretrained ResNet-18
  (`torchvision`), `pycocotools`, `scikit-learn`, `scikit-image`. All other code in this repository was
  written by the team.
