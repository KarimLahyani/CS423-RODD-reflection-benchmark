# Chair-reflected boxes by split and session (R3 seed 0; outcomes at T from v2 val)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| split | session | images | gt_boxes | correct | missed | labelled_other | portrait_boxes | landscape_boxes |
|---|---|---|---|---|---|---|---|---|
| val | sess_04 | 239 | 248 | 162 | 86 |  | 106 | 142 |
| test | sess_02 | 10 | 14 | 0 | 14 |  | 0 | 14 |
| test | sess_03 | 1 | 1 | 0 | 1 |  | 0 | 1 |
| test | sess_25 | 183 | 222 | 0 | 220 | book-refl:2 | 0 | 222 |
| train | sess_05 | 4 | 5 |  |  |  | 0 | 5 |
| train | sess_07 | 12 | 12 |  |  |  | 0 | 12 |
| train | sess_09 | 10 | 10 |  |  |  | 0 | 10 |
| train | sess_10 | 566 | 566 |  |  |  | 0 | 566 |
| train | sess_19 | 403 | 405 |  |  |  | 0 | 405 |
| train | ALL | 995 | 998 |  |  |  | 0 | 998 |
| val | ALL | 239 | 248 | 162 | 86 |  | 106 | 142 |
| test | ALL | 194 | 237 | 0 | 235 | book-refl:2 | 0 | 237 |

- Counts are GT boxes except the 'images' column. Notes: results/detector_v2/error_analysis/chair_reflected_notes.md.
