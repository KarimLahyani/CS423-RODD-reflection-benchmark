# Data of figures/detector_v2/failure_examples.png

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| id | file_name | session | error_type | gt_class | det_class | det_score | iou | tag | second_tag | note |
|---|---|---|---|---|---|---|---|---|---|---|
| f01 | 4a7271be-IMG_20240228_154057_2.jpg | sess_11 | wrong_nature | mouse-refl | mouse-real | 0.895 | 0.97 | mirror |  | full-frame mirror, no mirror edge visible; only cue is the mirrored text on the box |
| f10 | 01b42cf6-IMG_20240123_161746_1.jpg | sess_03 | wrong_category | cup-refl | book-refl | 0.705 | 0.93 | mirror |  | reflected cup predicted as a reflected book |
| f09 | 5987b1d2-IMG_20240917_150837.jpg | sess_25 | wrong_category | apple-refl | bowl-refl | 0.653 | 0.72 | water | small_object | reflection takes on the water's colour; object hard to identify even by eye |
| f13 | 8277aa9c-bo40.jpg | web | wrong_category | cup-real | bowl-real | 0.934 | 0.94 | other |  | label error: object is a bowl (file name bo40 = bowl), GT says cup; the model's "bowl" is correct |
| f16 | 3ee80a1d-IMG_20240228_154415.jpg | sess_11 | missed | book-refl |  |  |  | mirror |  | full-frame mirror; blurry image |
| f21 | 416d5d2f-IMG_20240917_151135_3.jpg | sess_25 | missed | chair-refl |  |  |  | water |  | label error: green box is the real stool/chair on the pond edge, labelled reflected; the actual reflection is the grey box; same scene as IMG_20240917_151131 |
| f19 | 7841ac0f-ange484.jpg | web | missed | orange-real |  |  |  | identical_objects |  | many oranges together; the basket handle runs through the middle of the GT orange, splitting it in two |
| f15 | f6c7a8fe-carrot113.jpg | web | missed | carrot-real |  |  |  | other |  | not a real photo: artificial/rendered carrot with a water-splash effect |
| f25 | b67a274e-ange624.jpg | web | poor_box |  | orange-real | 0.920 | 0.12 | identical_objects |  | GT is one box around the whole pile of oranges; the model boxed a single orange, so IoU is only 0.12 |
| f30 | 29c87c20-appple369.jpg | web | poor_box |  | apple-real | 0.353 | 0.16 | other |  | sliced apple, each slice shifted slightly above the one below; box doesn't fit the whole object |
| f26 | 45553301-ange304.jpg | web | background |  | orange-real | 0.273 | 0.10 | other | identical_objects | missing label: the model found a real orange (cut off at the top edge) that has no GT box; only some oranges in the image are labelled |

- 11 examples of the 30 tagged failures: one per (first tag, error type) pair, lowest id.
