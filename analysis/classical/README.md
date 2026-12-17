# Classical analysis: what decides real vs reflected?

| File | What it does |
|---|---|
| `classical_experiments_colab.ipynb` | The documented end-to-end notebook for Google Colab: setup, the HOG + SVM baseline, the shortcut test, the context test, and the summary tables. Settings and paths are in its first code cell. |
| `shortcut.py` | Shortcut test as a script: source/session/orientation counts, then real vs reflected from the whole image with every box painted grey. |
| `context_crops.py` | Context test as a script: real vs reflected from the tight box and boxes enlarged 1.5x and 2x, with HOG or ResNet-18 features. |
| `source_control.py` | Source-controlled test: the file-name rule, the hidden-object test with ResNet-18 features, and the box classifiers scored on the mixed photos of v2 val (each holds a real object and its reflection). Output: `results/classical/source_control.{json,md}`. |

The baseline itself is in `baselines/hog_svm/`. The notebook and the scripts use the same settings and
give the same numbers; the notebook runs the baseline, shortcut and context steps in order and explains
each step (`source_control.py` runs only as a script).

## Commands (from the repository root, RODD at `RODD/`)

```
pip install scikit-learn scikit-image numpy Pillow pandas    # + torch torchvision for ResNet-18
python analysis/classical/shortcut.py count --rodd RODD
python analysis/classical/shortcut.py svm --rodd RODD --datasets v1 v2
python analysis/classical/context_crops.py --features hog
python analysis/classical/context_crops.py --features resnet --device cuda
python analysis/classical/source_control.py --device cuda
```

Outputs go to `results/classical/`; feature caches go to `data_prep/cache/` and `datasets/` (both git-ignored).
