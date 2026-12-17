# Nature where the photo style cannot help: sess_00 vs rest of v2 val (VALIDATION SET)

Written by `analysis/detector_v2/tables_figures.py` from `results/detector_v2/`.

| run | conf | mAP_n_sess00 | mAP_n_rest | sess00_real_gt | sess00_real_found_labelled_real | sess00_real_found_labelled_refl | sess00_real_missed | share_real_labelled_refl_of_found_real |
|---|---|---|---|---|---|---|---|---|
| r3_v2_s0_p50 | 0.240 | 0.357 | 0.430 | 1117 | 555 | 164 | 398 | 0.228 |
| r3_v2_s1_p50 | 0.170 | 0.366 | 0.457 | 1117 | 560 | 170 | 387 | 0.233 |
| r3_v2_s2_p50 | 0.180 | 0.371 | 0.459 | 1117 | 562 | 254 | 301 | 0.311 |

- sess_00: 1,117 phone photos, 1,116 of which contain both a real and a reflected object.
