# RODD dataset composition

Merged `instances_train2017.json` and `instances_val2017.json` per `file_name` (deduplicating identical `(category_id, bbox)` boxes within each image and dropping the 5 excluded images): **19,519 images** and **32,468 boxes**.

## Composition by source (`composition_source.csv`)

Source is `phone` if the file name matches `IMG_\d{8}_\d{6}`, otherwise `web`.

| source | images | boxes | real_boxes | reflected_boxes |
| --- | ---: | ---: | ---: | ---: |
| phone | 12,842 | 14,799 | 1,406 | 13,393 |
| web | 6,677 | 17,669 | 17,669 | 0 |

## Composition by split (`composition_splits.csv`)

Box nature is `category_id // 10` (0 = real, 1 = reflected).

| version | split | images | phone_real_boxes | phone_reflected_boxes | web_real_boxes | web_reflected_boxes | images_both_natures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | train | 11,612 | 1,065 | 8,037 | 10,377 | 0 | 1,064 |
| v1 | val | 1,932 | 81 | 1,340 | 1,838 | 0 | 81 |
| v1 | test | 5,975 | 260 | 4,016 | 5,454 | 0 | 260 |
| v2 | train | 11,517 | 289 | 8,208 | 10,871 | 0 | 289 |
| v2 | val | 2,205 | 1,117 | 2,013 | 1,381 | 0 | 1,116 |
| v2 | test | 5,797 | 0 | 3,172 | 5,417 | 0 | 0 |

## Orientation by split and source (`composition_orientation.csv`)

Orientation is `portrait` if height > width, `landscape` if width > height, and `square` otherwise.

| version | split | source | portrait | landscape | square |
| --- | --- | --- | ---: | ---: | ---: |
| v1 | train | phone | 119 | 7,659 | 0 |
| v1 | train | web | 564 | 2,090 | 1,180 |
| v1 | val | phone | 22 | 1,209 | 0 |
| v1 | val | web | 114 | 405 | 182 |
| v1 | test | phone | 90 | 3,743 | 0 |
| v1 | test | web | 339 | 1,221 | 582 |
| v2 | train | phone | 130 | 7,742 | 0 |
| v2 | train | web | 501 | 2,039 | 1,105 |
| v2 | val | phone | 101 | 1,877 | 0 |
| v2 | val | web | 49 | 116 | 62 |
| v2 | test | phone | 0 | 2,992 | 0 |
| v2 | test | web | 467 | 1,561 | 777 |
