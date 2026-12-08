# M20 vs M10: what the real/reflected output costs and buys (v2 test)

Written by `analysis/detector_v2/m20_vs_m10.py`. v2 test scored once; thresholds fixed on v2 val.

## Cost: category detection (mAP_c, IoU 0.50:0.95)

| model | mAP_c | AP50_c |
|---|---|---|
| M20 (R3), mean +- SD of seeds 0-2 | 0.6360 +- 0.0113 | 0.7119 +- 0.0041 |
| M20 (R3), seed 0 | 0.6236 | 0.7076 |
| M10 (R4), seed 0 | 0.6807 | 0.7564 |

- M10 minus M20 mean of 3 seeds: +0.0447.
- M10 minus M20 seed 0 (same seed, the like-for-like single-seed comparison, since M10 has one seed): +0.0570.
- Per category, M10 is higher than M20 seed 0 in 10 of 10 categories and higher than the M20 mean in 10 of 10 (map_c_per_category.csv).
- M10 has a single seed, so the gap has no error bar of its own; the M20 seed SD is the only spread measured.

## How much of the gap could come from collapsed pairs (diagnostic)

A collapsed pair is a real and a reflected M20 detection of the same category on the same object (IoU > 0.7). After `id % 10` they are two same-class boxes, and the lower-scoring one counts as a false positive in mAP_c. M10 cannot produce such pairs. Diagnostic: drop the lower-scoring detection of each pair and recompute mAP_c with score.py's own `evaluate_coco` (the unchanged detections reproduce the official mAP_c exactly, checked by the script). This is not an official score; score.py and the official test scores are unchanged.

| run | pairs (all scores) | detections dropped | mAP_c official | mAP_c without pairs | gain | gap M10-run | share of gap |
|---|---|---|---|---|---|---|---|
| r3_v2_s0_p50 | 612 | 612 | 0.6236 | 0.6239 | +0.0002 | +0.0570 | 0.4% |
| r3_v2_s1_p50 | 689 | 689 | 0.6386 | 0.6417 | +0.0030 | +0.0420 | 7.2% |
| r3_v2_s2_p50 | 417 | 417 | 0.6457 | 0.6467 | +0.0010 | +0.0350 | 2.8% |
| mean of 3 seeds |  |  | 0.6360 | 0.6374 | +0.0014 | +0.0447 | 3.2% |

- Removing collapsed pairs would raise M20's mAP_c by +0.0014 on average (+0.0002 for seed 0): about 3% of the mean gap to M10 (0% for seed 0). The rest of the gap is not explained by duplicates.

## Buy: reflected boxes that a system without a nature output reports as objects

- M10 at T = 0.16 (fixed on v2 val) detects 2213 of 3172 reflected GT boxes (69.8%) as ordinary objects (right category, IoU >= 0.5), against 88.0% of real boxes (detected_share.csv).
