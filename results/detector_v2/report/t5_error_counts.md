# Error types, R3 seed 0 on v2 test (T from v2 val)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| error_type | split_by | real | reflected | total |
|---|---|---|---|---|
| correct | GT nature | 4601 | 1359 | 5960 |
| wrong_nature | GT nature | 1 | 481 | 482 |
| wrong_category | GT nature | 62 | 378 | 440 |
| missed | GT nature | 753 | 954 | 1707 |
| duplicate | detection nature | 200 | 72 | 272 |
| poor_box | detection nature | 906 | 78 | 984 |
| background | detection nature | 1024 | 74 | 1098 |
| extra (duplicate+poor_box+background) | detection nature | 2130 | 224 | 2354 |
| wrong_nature: real GT labelled reflected |  | 1 |  | 1 |
| wrong_nature: reflected GT labelled real |  |  | 481 | 481 |

- correct / wrong nature / wrong category / missed count GT boxes; duplicate / poor box / background count detections (definitions in analysis/detector_v2/error_analysis_common.py).
