# Training runs (R3 = M20 on v2, R4 = M10 on v2)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| run | model | seed | machine | GPU | minutes | commit | patience | epochs run | best epoch | status |
|---|---|---|---|---|---|---|---|---|---|---|
| r3_v2_s0 | M20 | 0 | Colab | not recorded | 153.3 | not recorded | 10 | 34 | 24 | early-stopped, not scored |
| r3_v2_s1 | M20 | 1 | Colab | not recorded | 50.8 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r3_v2_s2 | M20 | 2 | Colab | not recorded | 51.0 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r4_v2_s0 | M10 | 0 | Colab | not recorded | 49.9 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r3_v2_s0_p50 | M20 | 0 | Colab | Tesla T4 | 219.8 | 64ea32f | 50 | 50 | 24 | used |
| r3_v2_s1_p50 | M20 | 1 | Colab | Tesla T4 | 221.5 | 64ea32f | 50 | 50 | 30 | used |
| r3_v2_s2_p50 | M20 | 2 | Colab | Tesla T4 | 220.7 | 64ea32f | 50 | 50 | 41 | used |
| r4_v2_s0_p50 | M10 | 0 | Colab | Tesla T4 | 220.7 | 64ea32f | 50 | 50 | 40 | used |
| r4_v2_s1_p50 | M10 | 1 | Colab | Tesla T4 | 220.8 | d19bf91 | 50 | 50 | 1 | used |
| r4_v2_s2_p50 | M10 | 2 | Colab | Tesla T4 | 224.2 | d19bf91 | 50 | 50 | 27 | used |

- Patience 50 for the used runs is a deviation from configs/train.yaml (patience 10).
- The early-stopped runs are kept and reported but not scored.
- M10 seeds 1 and 2 were trained and scored after the first test results (M20 seeds 0-2, M10 seed 0) were known, with the same settings and rules; all three M10 seeds are reported.
- r4_v2_s1_p50: best.pt is the epoch-1 model; kept, because every run uses best.pt.
- r4_v2_s2_p50: patience 50 (deviation from configs/train.yaml patience 10); disconnected after epoch 43 and resumed from its own last.pt; minutes = 193.5 + 30.7 (parts added).
- For M10, epoch 1 is already close to the best epoch on v2 val, so small val differences decide which epoch becomes best.pt (numbers: results/detector_v2/val_curve_summary.csv).
