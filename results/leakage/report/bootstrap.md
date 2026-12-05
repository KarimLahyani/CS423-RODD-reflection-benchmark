# Bootstrap 95% confidence intervals

Image-level bootstrap with **B = 1000** resamples (`numpy.random.default_rng(0)`). In each resample, image names are drawn with replacement from the subset and all 3 seeds of each model are evaluated on the exact same resampled image list (paired across models for differences).

Each 95% interval shows the 2.5th and 97.5th percentiles across resampled test sets (the range where the value or difference falls in 95% of resampled test sets).

| subset | models | metric | n_images | point_estimate | 95% CI [2.5%, 97.5%] | share <= 0 | reference |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| v1_test_unseen_by_both | r1_orig - r2_v1 | mAP_cn | 290 | +0.028 | [+0.007, +0.047] | 0.0010 | — |
| v2_test_unseen_by_both | r1_orig - r2_v1 | mAP_cn | 258 | +0.025 | [+0.007, +0.049] | 0.0030 | — |
| orig_val_unseen_group | r1_orig | mAP_cn | 857 | 0.782 | [0.763, 0.806] | — | t1 seen_group mean: 0.831 |
| v1_test_mixed | r2_v1 | mAP_cn | 260 | 0.872 | [0.855, 0.889] | — | t5 not_mixed mean: 0.762 |
| v1_test_mixed | r2_v1 | mAP_n | 260 | 0.890 | [0.872, 0.907] | — | t5 not_mixed mean: 0.770 |
