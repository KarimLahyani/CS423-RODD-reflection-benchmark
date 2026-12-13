# Results on v2 test (each run scored once; T fixed on v2 val)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| model / run | T | mAP_cn | mAP_c | mAP_n | AP50_cn | AP50_c | AP50_n | real P | real R | real F1 | refl P | refl R | refl F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M20 r3_v2_s0_p50 | 0.24 | 0.560 | 0.624 | 0.627 | 0.644 | 0.708 | 0.762 | 0.632 | 0.849 | 0.725 | 0.696 | 0.428 | 0.530 |
| M20 r3_v2_s1_p50 | 0.17 | 0.587 | 0.639 | 0.668 | 0.659 | 0.712 | 0.791 | 0.582 | 0.886 | 0.702 | 0.662 | 0.507 | 0.574 |
| M20 r3_v2_s2_p50 | 0.18 | 0.593 | 0.646 | 0.658 | 0.661 | 0.716 | 0.775 | 0.628 | 0.883 | 0.734 | 0.631 | 0.449 | 0.525 |
| M20 mean ± SD (3 seeds) |  | 0.580 ± 0.018 | 0.636 ± 0.011 | 0.651 ± 0.021 | 0.655 ± 0.009 | 0.712 ± 0.004 | 0.776 ± 0.014 | 0.614 ± 0.028 | 0.873 ± 0.020 | 0.720 ± 0.016 | 0.663 ± 0.032 | 0.461 ± 0.041 | 0.543 ± 0.027 |
| M10 r4_v2_s0_p50 | 0.16 |  | 0.681 |  |  | 0.756 |  |  |  |  |  |  |  |
| M10 r4_v2_s1_p50 | 0.25 |  | 0.608 |  |  | 0.713 |  |  |  |  |  |  |  |
| M10 r4_v2_s2_p50 | 0.28 |  | 0.627 |  |  | 0.703 |  |  |  |  |  |  |  |
| M10 mean ± SD (3 seeds) |  |  | 0.639 ± 0.038 |  |  | 0.724 ± 0.028 |  |  |  |  |  |  |  |

- SD is the sample standard deviation over seeds 0, 1, 2.
- Over 3 seeds each, M20 and M10 have about the same mAP_c on v2 test (difference of the means +0.003, smaller than the seed SD of M10, 0.038). Seed 0 alone is not representative.
- M10 seeds 1 and 2 were trained and scored after the first test results (M20 seeds 0-2, M10 seed 0) were known, with the same settings and rules; all three M10 seeds are reported.
- r4_v2_s1_p50: best.pt is the epoch-1 model; kept, because every run uses best.pt.
- M10 has no nature output: only mAP_c; its T (from v2 val) is used for the share of reflected boxes it detects (t4).
- v2 test has no image with both a real and a reflected object, and no phone photo with a real object, so mAP_n on v2 test does not show that the model recognises reflections.
- P/R/F1 status in the score files: fixed_threshold.
