# Sampled failures whose hand note reports a ground-truth problem

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| id | file_name | session | error_type | gt_class | det_class | det_score | note |
|---|---|---|---|---|---|---|---|
| f13 | 8277aa9c-bo40.jpg | web | wrong_category | cup-real | bowl-real | 0.934 | label error: object is a bowl (file name bo40 = bowl), GT says cup; the model's "bowl" is correct |
| f21 | 416d5d2f-IMG_20240917_151135_3.jpg | sess_25 | missed | chair-refl |  |  | label error: green box is the real stool/chair on the pond edge, labelled reflected; the actual reflection is the grey box; same scene as IMG_20240917_151131 |
| f26 | 45553301-ange304.jpg | web | background |  | orange-real | 0.273 | missing label: the model found a real orange (cut off at the top edge) that has no GT box; only some oranges in the image are labelled |
| f27 | 8cd544be-bookbo80.jpg | web | background |  | cup-real | 0.896 | missing label: the coffee cup has no GT box (grey boxes are only the books); the model's cup-real detection and box are correct |
| f28 | 2d955fe2-ange244.jpg | web | background |  | orange-real | 0.413 | missing label: the model found a real orange in the basket that has no GT box; most oranges in the image are not labelled |

- 5 of 30 sampled failures; notes are hand-written (tagging_sheet.csv). The ground truth is not corrected: these stay counted as failures in all scores.
