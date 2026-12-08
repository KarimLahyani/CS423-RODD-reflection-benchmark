# Chair-reflected: notes for the report (error analysis)

Hand-written notes (Ahmad), from looking at images on 8 Dec 2026. The counts quoted here come from
`chair_reflected.csv` and `chair_reflected.json`, written by `analysis/detector_v2/error_analysis.py`
(model r3_v2_s0_p50, threshold fixed on v2 val); cite those files, not this one, for numbers.

## What the counts say (all counts are GT boxes; the `images` column gives images)

- v2 test has 237 chair-reflected boxes in 194 images, from three sessions: sess_25 (222 boxes,
  183 images), sess_02 (14 boxes, 10 images), sess_03 (1 box, 1 image) (`chair_reflected.csv`, rows "test").
- R3 seed 0 finds none of them correctly: 235 are missed, 2 (both sess_25) are matched by a book-reflected
  detection. It does not even call them chairs. Per-class AP50 for chair-reflected: val 0.78, test 0.0005
  (`chair_reflected.json`, `per_class_AP50`).
- v2 val has all its 248 chair-reflected boxes in ONE session, sess_04 (239 images). The val
  score for chair-reflected therefore describes one session only.
- Orientation does not explain the drop: all test and train chair-reflected boxes are in landscape images
  (val sess_04 also has portrait ones).

## What the images show

Example files (drawn with their GT boxes and looked at by eye):

| split | session | example images | scene |
|---|---|---|---|
| train | sess_10 | 3771c12a-IMG_20240228_151041_4.jpg, 1bbed66b-IMG_20240228_151000_1.jpg | black metal chair (ring mark on the seat) reflected in a glass door, indoor room |
| train | sess_19 | 55d7777e-IMG_20240916_210434_2.jpg, 2dcf5f61-IMG_20240916_210324_1.jpg | blurry reflections on a dark door / metal surface |
| val | sess_04 | 83f129ac-IMG_20240123_180747.jpg, d3acd777-IMG_20240123_181103_1.jpg | the SAME black chair as sess_10 (same ring on the seat), glass door, same room; also an office chair behind glass |
| test | sess_25 | a6a17149-IMG_20240917_151131.jpg, b21e5045-IMG_20240917_151051.jpg | chairs reflected in pond water outdoors |

1. **Same chair and room in train and val.** sess_10 (train) and sess_04 (val) show the same chair
   reflected in the same glass door. The v2 split keeps sessions apart, but not objects or rooms, so the good
   val score for chair-reflected comes from an object and scene the model already saw in training. This is
   object/scene overlap across sessions, not the phone-photo shortcut.
2. **A new reflecting surface in test.** sess_25 is pond water outdoors; no training chair-reflected image
   is a water reflection. The model fails completely there, which shows that what it learned for
   "chair-reflected" does not transfer to a different reflecting surface.
3. **Possible label error.** In a6a17149-IMG_20240917_151131.jpg the box [646, 0, 255, 196] (x, y, w, h),
   labelled chair-reflected (class 18), covers a white stool standing on the pond edge that looks like a real
   object, not a reflection. Not corrected (the GT stays as released); mention it as a suspected label error.
4. **A second suspected label error, same pond scene.** In 416d5d2f-IMG_20240917_151135_3.jpg (failure f21 of
   the tagged sample, `failures_to_tag/tagging_sheet.csv`) the box labelled chair-reflected again covers the
   real stool on the pond edge, while the actual reflection in the water has a separate GT box. Not corrected
   either; listed in `results/detector_v2/report/t10_annotation_issues.md`.

## For the report

- State that v2 test has no image with both a real and a reflected object (`checks.json`).
- Present chair-reflected as an example where val is misleading: one val session, same object and room as
  training, and a test set with a different reflecting surface.
