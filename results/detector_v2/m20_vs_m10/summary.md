# M20 vs M10 on v2 test

Written by `analysis/detector_v2/m20_vs_m10.py`. Each run scored once on v2 test; thresholds fixed on v2 val.

M20 has a category and a real/reflected output (20 classes); M10 has the category only (10 classes).

## Conclusion

- With 3 seeds each, M20 and M10 have about the same mAP_c: 0.636 +- 0.011 against 0.639 +- 0.038. These runs show no measurable cost of the real/reflected output for category detection.
- Seed 0 alone is not representative: there M10 is +0.057 against M20, while for seeds 1 and 2 the difference is -0.031 and -0.018.
- Three seeds per model is few: not finding a difference does not prove that there is none.

## Category detection (mAP_c, IoU 0.50:0.95)

| model | mAP_c | AP50_c |
|---|---|---|
| M20 (R3), mean +- SD of seeds 0-2 | 0.6360 +- 0.0113 | 0.7119 +- 0.0041 |
| M10 (R4), mean +- SD of seeds 0-2 | 0.6386 +- 0.0378 | 0.7242 +- 0.0283 |
| M20 (R3), seed 0 | 0.6236 | 0.7076 |
| M20 (R3), seed 1 | 0.6386 | 0.7122 |
| M20 (R3), seed 2 | 0.6457 | 0.7158 |
| M10 (R4), seed 0 | 0.6807 | 0.7564 |
| M10 (R4), seed 1 | 0.6076 | 0.7131 |
| M10 (R4), seed 2 | 0.6275 | 0.7031 |

- Difference of the means (M10 minus M20): +0.0026. This is smaller than the SD of the M10 seeds (0.0378), so these runs do not show a difference in mAP_c between the two models.
- By seed (M10 minus M20): seed 0 only +0.0570, seed 1 only -0.0311, seed 2 only -0.0182. M10 is higher for 1 of 3 seeds, M20 for 2 of 3.
- Per category (means of 3 seeds), M10 is higher in 5 and M20 in 5 of 10 categories (map_c_per_category.csv).

## About the M10 seeds

- Seeds 1 and 2 were trained and scored after the first test results (M20 seeds 0-2 and M10 seed 0) were known. Settings, checkpoint rule (best.pt) and threshold rule are the same, the thresholds were fixed on v2 val before their test scoring, and all three M10 seeds are reported.
- r4_v2_s1_p50: best.pt is the epoch-1 model (val mAP50-95 0.538). It was kept because every run uses best.pt.
- For M10, epoch 1 is already close to the best epoch on v2 val (mAP50-95, Ultralytics; ranges over the 3 seeds): 0.513-0.538 at epoch 1 against 0.531-0.551 at the best epoch. In between it drops to 0.197-0.311 (epochs 3-4) and recovers; from epoch 20 on it stays between 0.492 and 0.551. Small val differences therefore decide which epoch becomes best.pt (val_curve_summary.csv).

## Collapsed pairs in M20 (diagnostic)

A collapsed pair is a real and a reflected M20 detection of the same category on the same object (IoU > 0.7). After `id % 10` they are two same-class boxes, and the lower-scoring one counts as a false positive in mAP_c. M10 cannot produce such pairs. Diagnostic: drop the lower-scoring detection of each pair and recompute mAP_c with score.py's own `evaluate_coco` (the unchanged detections reproduce the official mAP_c exactly, checked by the script). This is not an official score; score.py and the official test scores are unchanged.

| run | pairs (all scores) | detections dropped | mAP_c official | mAP_c without pairs | gain |
|---|---|---|---|---|---|
| r3_v2_s0_p50 | 612 | 612 | 0.6236 | 0.6239 | +0.0002 |
| r3_v2_s1_p50 | 689 | 689 | 0.6386 | 0.6417 | +0.0030 |
| r3_v2_s2_p50 | 417 | 417 | 0.6457 | 0.6467 | +0.0010 |
| mean of 3 seeds |  |  | 0.6360 | 0.6374 | +0.0014 |

- Without collapsed pairs, M20's mAP_c would change by +0.0014 on average, against an SD of 0.0113 between its seeds: the duplicates hardly affect mAP_c.

## Reflected objects: detected, and labelled as reflected

Share of GT boxes detected as objects (right category, IoU >= 0.5, score >= the run's T from v2 val):

| run | T | real | reflected | reflected and labelled 'reflected' |
|---|---|---|---|---|
| r4_v2_s0_p50 | 0.16 | 88.0% | 69.8% | no nature output |
| r4_v2_s1_p50 | 0.25 | 85.7% | 67.1% | no nature output |
| r4_v2_s2_p50 | 0.28 | 84.5% | 59.6% | no nature output |
| r3_v2_s0_p50 | 0.24 | 85.0% | 58.1% | 41.1% |
| r3_v2_s1_p50 | 0.17 | 88.6% | 59.6% | 48.0% |
| r3_v2_s2_p50 | 0.18 | 88.3% | 56.8% | 43.2% |
| M10 mean +- SD | | 86.1% +- 1.8% | 65.5% +- 5.2% | no nature output |
| M20 mean +- SD | | 87.3% +- 2.0% | 58.2% +- 1.4% | 44.1% +- 3.5% |

- M10 reports every reflected object it detects as an ordinary object, because it has no real/reflected output.
- M20 also labels its detections: 76% of the reflected objects it detects are labelled reflected (3 seeds together, 4199 of 5535); the rest are labelled real.
- v2 test has no image with both a real and a reflected object, and no phone photo with a real object, so this does not show that M20 recognises reflections as such.
