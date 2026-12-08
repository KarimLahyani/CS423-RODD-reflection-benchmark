# Hand check of evaluation/score.py

Written by analysis/detector_v2/score_hand_check.py. Toy example: 3 images, 6 GT boxes, 8 detections.

| quantity | by hand | score.py | match |
|---|---|---|---|
| cn.per_class_AP50.0 | 0.663366 | 0.663366 | yes |
| cn.per_class_AP50.1 | 1.000000 | 1.000000 | yes |
| cn.per_class_AP50.10 | 0.504950 | 0.504950 | yes |
| cn.AP50 | 0.722772 | 0.722772 | yes |
| c.per_class_AP50.0 | 0.762376 | 0.762376 | yes |
| c.per_class_AP50.1 | 1.000000 | 1.000000 | yes |
| c.AP50 | 0.881188 | 0.881188 | yes |
| n.per_class_AP50.0 | 0.752475 | 0.752475 | yes |
| n.per_class_AP50.1 | 0.504950 | 0.504950 | yes |
| n.AP50 | 0.628713 | 0.628713 | yes |
| pr.real.TP | 3.000000 | 3.000000 | yes |
| pr.real.FP | 2.000000 | 2.000000 | yes |
| pr.real.FN | 1.000000 | 1.000000 | yes |
| pr.real.precision | 0.600000 | 0.600000 | yes |
| pr.real.recall | 0.750000 | 0.750000 | yes |
| pr.real.F1 | 0.666667 | 0.666667 | yes |
| pr.reflected.TP | 1.000000 | 1.000000 | yes |
| pr.reflected.FP | 0.000000 | 0.000000 | yes |
| pr.reflected.FN | 1.000000 | 1.000000 | yes |
| pr.reflected.precision | 1.000000 | 1.000000 | yes |
| pr.reflected.recall | 0.500000 | 0.500000 | yes |
| pr.reflected.F1 | 0.666667 | 0.666667 | yes |

**Result: PASS** (22/22 quantities match)
