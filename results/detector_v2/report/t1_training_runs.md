# Training runs (R3 = M20 on v2, R4 = M10 on v2)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| run | model | seed | machine | GPU | minutes | commit | patience | epochs run | best epoch | status |
|---|---|---|---|---|---|---|---|---|---|---|
| r3_v2_s0 | M20 | 0 | Colab (own account) | not recorded | 153.3 | not recorded | 10 | 34 | 24 | early-stopped, not scored |
| r3_v2_s1 | M20 | 1 | Colab (own account) | not recorded | 50.8 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r3_v2_s2 | M20 | 2 | Colab (own account) | not recorded | 51.0 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r4_v2_s0 | M10 | 0 | Colab (own account) | not recorded | 49.9 | not recorded | 10 | 11 | 1 | early-stopped, not scored |
| r3_v2_s0_p50 | M20 | 0 | Colab (own account) | Tesla T4 | 219.8 | 64ea32f | 50 | 50 | 24 | used |
| r3_v2_s1_p50 | M20 | 1 | Colab (own account) | Tesla T4 | 221.5 | 64ea32f | 50 | 50 | 30 | used |
| r3_v2_s2_p50 | M20 | 2 | Colab (own account) | Tesla T4 | 220.7 | 64ea32f | 50 | 50 | 41 | used |
| r4_v2_s0_p50 | M10 | 0 | Colab (own account) | Tesla T4 | 220.7 | 64ea32f | 50 | 50 | 40 | used |

- Patience 50 for the used runs is a deviation from configs/train.yaml (patience 10).
- The early-stopped runs are kept and reported but not scored.
