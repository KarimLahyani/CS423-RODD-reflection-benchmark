# Results on v2 val (validation set: used for early stopping and for T)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| model / run | T | mAP_cn | mAP_c | mAP_n | AP50_cn | AP50_c | AP50_n | real P | real R | real F1 | refl P | refl R | refl F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M20 r3_v2_s0_p50 | 0.24 | 0.369 | 0.464 | 0.385 | 0.450 | 0.571 | 0.492 | 0.746 | 0.648 | 0.694 | 0.397 | 0.187 | 0.254 |
| M20 r3_v2_s1_p50 | 0.17 | 0.369 | 0.465 | 0.403 | 0.439 | 0.551 | 0.508 | 0.713 | 0.689 | 0.701 | 0.399 | 0.206 | 0.272 |
| M20 r3_v2_s2_p50 | 0.18 | 0.369 | 0.489 | 0.405 | 0.443 | 0.583 | 0.507 | 0.778 | 0.674 | 0.722 | 0.373 | 0.237 | 0.290 |
| M20 mean ± SD (3 seeds) |  | 0.369 ± 0.000 | 0.473 ± 0.014 | 0.398 ± 0.011 | 0.444 ± 0.006 | 0.568 ± 0.016 | 0.502 ± 0.009 | 0.746 ± 0.033 | 0.670 ± 0.021 | 0.705 ± 0.015 | 0.390 ± 0.015 | 0.210 ± 0.025 | 0.272 ± 0.018 |
| M10 r4_v2_s0_p50 | 0.16 |  | 0.503 |  |  | 0.601 |  |  |  |  |  |  |  |
| M10 r4_v2_s1_p50 | 0.25 |  | 0.517 |  |  | 0.667 |  |  |  |  |  |  |  |
| M10 r4_v2_s2_p50 | 0.28 |  | 0.534 |  |  | 0.641 |  |  |  |  |  |  |  |
| M10 mean ± SD (3 seeds) |  |  | 0.518 ± 0.016 |  |  | 0.636 ± 0.033 |  |  |  |  |  |  |  |

- Validation numbers: P/R/F1 are tuned and scored on the same set. No per-category conclusions.
- Do not compare M20 and M10 here: the mAP_c difference on v2 val does not appear on v2 test (t2, t4).
- P/R/F1 status in the score files: tuned_and_scored_on_same_set.
