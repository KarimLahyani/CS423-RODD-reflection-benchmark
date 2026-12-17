# Data of figures/detector_v2/failure_examples_compact.png

Written by `analysis/detector_v2/failure_figure_compact.py` from `results/detector_v2/`.

| panel | file_name | session | tagged_id | gt_boxes | detections_drawn | missed_gt_boxes | hand_tag | hand_note |
|---|---|---|---|---|---|---|---|---|
| (a) Wrong nature | 4bfd83fb-IMG_20240228_154123_3.jpg | sess_11 | f04 | mouse-refl | mouse-real 0.92 (wrong_nature) | 0 | mirror | same full-frame mirror setup as f01 (mirrored text) |
| (b) Wrong category | 5987b1d2-IMG_20240917_150837.jpg | sess_25 | f09 | apple-refl | bowl-refl 0.65 (wrong_category) | 0 | water | reflection takes on the water's colour; object hard to identify even by eye |
| (c) Missed | 416d5d2f-IMG_20240917_151135_3.jpg | sess_25 | f21 | chair-refl chair-refl | none | 2 | water | label error: green box is the real stool/chair on the pond edge, labelled reflected; the actual reflection is the grey box; same scene as IMG_20240917_151131 |
| (d) Extra detections | b67a274e-ange624.jpg | web | f25 | orange-real | orange-real 0.92 (poor_box); orange-real 0.92 (poor_box); orange-real 0.81 (poor_box); orange-real 0.79 (background); orange-real 0.76 (poor_box); orange-real 0.44 (background); orange-real 0.32 (background) | 0 | identical_objects | GT is one box around the whole pile of oranges; the model boxed a single orange, so IoU is only 0.12 |

- Model r3_v2_s0_p50 (M20, seed 0) on v2 test; threshold T from v2 val: 0.24. Nothing is rescored.
- Four of the 30 tagged failures (tagged_id = id in error_analysis/failures_to_tag/tagging_sheet.csv), chosen by hand as clear examples of each error type.
- Detection format: class, score, (error type). Missed boxes are ground-truth boxes with no detection.
- hand_tag and hand_note are copied from the tagging sheet; colours in a note refer to the tagging images, not to this figure (blue = ground truth, orange = detection).
