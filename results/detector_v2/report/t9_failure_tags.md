# Hand tags of 30 sampled failures (R3 seed 0, v2 test)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| tag | first tag | second tag | any | wrong_nature (n=8) | wrong_category (n=6) | missed (n=10) | poor_box (n=3) | background (n=3) |
|---|---|---|---|---|---|---|---|---|
| mirror | 14 | 0 | 14 | 8 | 2 | 4 | 0 | 0 |
| identical_objects | 5 | 2 | 7 | 0 | 0 | 3 | 2 | 2 |
| other | 7 | 0 | 7 | 0 | 1 | 2 | 1 | 3 |
| water | 4 | 0 | 4 | 0 | 3 | 1 | 0 | 0 |
| small_object | 0 | 3 | 3 | 0 | 3 | 0 | 0 | 0 |
| glass_or_window | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| curved_surface | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| failures | 30 | 5 | 30 | 8 | 6 | 10 | 3 | 3 |

- Sample: 30 failures at T from v2 val, random seed 0, at most one per image (analysis/detector_v2/error_analysis_failures_to_tag.py); tags given by hand.
- A failure has one first tag and at most one second tag; error-type columns count a failure once per tag it carries.
- Tags were chosen by looking at each image; they describe the scene, not a measured cause.
- 5 of 30 notes report a ground-truth problem (t10_annotation_issues).
