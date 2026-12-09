# HOG + linear SVM baseline

Classifies each **ground-truth box** of RODD: HOG of the grey box resized to 64 x 64
(9 orientations, 8 x 8 cells, 2 x 2 blocks, L2-Hys), then `StandardScaler` + `LinearSVC`.
Three tasks: `category` (10 classes), `nature` (real / reflected), `both` (20 classes).

This baseline is given the true boxes; YOLO has to find them, so the two are not scored on the same task.

## Command

From the repository root, with RODD at `RODD/` (`RODD/images/`, `RODD/annotations/`):

```
pip install scikit-learn scikit-image numpy Pillow
python baselines/hog_svm/hog_svm.py                    # orig, v1, v2; all three tasks
python baselines/hog_svm/hog_svm.py --datasets v2      # one dataset
python baselines/hog_svm/hog_svm.py --limit 200        # smoke run, writes *_limit200.json
```

No data_prep output is needed: boxes come from `RODD/annotations/instances_{train,val}2017.json`,
splits from `data_prep/splits/{v1,v2}/split.csv`, and `data_prep/splits/excluded_images.csv` is skipped.

## Protocol

| dataset | fit | choose C | scored on |
|---|---|---|---|
| v1, v2 | train | val | test, once |
| orig | 90% of orig train images (random, seed 0), then refit on all of orig train | the other 10% of orig train | orig val, once |

orig has no test set and its val is the scoring set in the paper, so it is never used to choose C.
C is chosen from {0.01, 0.1, 1, 10} by macro F1 on the tuning set. On orig and v1, C = 0.01 won all three
targets and larger C only scored lower while taking hours to fit, so v2 is run with the grid shifted one step
down: `python baselines/hog_svm/hog_svm.py --datasets v2 --c-grid 0.001 0.01 0.1`. The grid used is stored in each JSON.

## Output

`results/classical/hog_svm_<dataset>.json`: box counts, settings, the C search, and for each task
the SVM and the majority-class guess (always the most common training class), each with accuracy,
macro F1 and per-class precision / recall / F1. `nature` and `both` also give real / reflected
precision, recall and F1 (`both` collapses its 20-class prediction to nature and to category).

HOG features are cached in `datasets/hog_cache/hog_tight_64.npz` (git-ignored), so a second run,
or another dataset, does not crop the images again.

## Reuse (context crops, shortcut test)

`load_annotations`, `dataset_boxes`, `enlarge_box`, `crop_box`, `hog_descriptor`,
`extract_features(records, images_dir, sizes, scale=1.5)` (context crops; pass another `cache_path`),
`make_svm`, `fit_select_C`, `evaluate`, `majority_floor`, `run_task`.
