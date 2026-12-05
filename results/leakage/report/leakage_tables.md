# Leakage analysis summary tables

Rounded directly from `results/leakage/t0..t5_*.csv` without recomputation.

## t0_val_check

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | split | gt | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| r1_orig | orig_val | orig_val | 7570 | 0.652 ± 0.000 | 0.755 ± 0.001 | 0.649 ± 0.001 | 0.635 ± 0.001 |
| r2_v1 | v1_val | v1_val | 1932 | 0.734 ± 0.006 | 0.881 ± 0.002 | 0.727 ± 0.005 | 0.739 ± 0.005 |

## t1_seen_unseen

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | gt | subset | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| r1_orig | orig_val | all | 7570 | 0.652 ± 0.000 | 0.755 ± 0.001 | 0.649 ± 0.001 | 0.635 ± 0.001 |
| r1_orig | orig_val | seen_name | 2968 | 0.329 ± 0.002 | 0.422 ± 0.001 | 0.300 ± 0.003 | 0.297 ± 0.002 |
| r1_orig | orig_val | seen_sha | 3550 | 0.405 ± 0.003 | 0.498 ± 0.001 | 0.429 ± 0.003 | 0.362 ± 0.002 |
| r1_orig | orig_val | seen_group | 6713 | 0.624 ± 0.001 | 0.724 ± 0.001 | 0.629 ± 0.000 | 0.601 ± 0.001 |
| r1_orig | orig_val | unseen_group | 857 | 0.782 ± 0.010 | 0.925 ± 0.004 | 0.814 ± 0.008 | 0.822 ± 0.004 |
| r1_orig | orig_val_union | all | 7570 | 0.828 ± 0.005 | 0.951 ± 0.002 | 0.820 ± 0.005 | 0.822 ± 0.005 |
| r1_orig | orig_val_union | seen_name | 2968 | 0.786 ± 0.009 | 0.937 ± 0.005 | 0.816 ± 0.009 | 0.789 ± 0.008 |
| r1_orig | orig_val_union | seen_sha | 3550 | 0.790 ± 0.008 | 0.938 ± 0.005 | 0.829 ± 0.008 | 0.792 ± 0.008 |
| r1_orig | orig_val_union | seen_group | 6713 | 0.831 ± 0.006 | 0.954 ± 0.003 | 0.821 ± 0.006 | 0.824 ± 0.006 |
| r1_orig | orig_val_union | unseen_group | 857 | 0.782 ± 0.010 | 0.925 ± 0.004 | 0.814 ± 0.008 | 0.822 ± 0.004 |

## t2_scoring_bug

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | variant | gt | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| r1_orig | standard | orig_val | 7570 | 0.652 ± 0.000 | 0.755 ± 0.001 | 0.649 ± 0.001 | 0.635 ± 0.001 |
| r1_orig | record_wise | orig_val_records | 9744 | 0.597 ± 0.001 | 0.690 ± 0.001 | 0.575 ± 0.000 | 0.560 ± 0.001 |
| r1_orig | min_score_0_3 | orig_val | 7570 | 0.632 ± 0.001 | 0.726 ± 0.001 | 0.626 ± 0.001 | 0.612 ± 0.001 |
| r1_orig | only_images_with_dets | orig_val | 7570 | 0.652 ± 0.000 | 0.755 ± 0.001 | 0.649 ± 0.001 | 0.635 ± 0.001 |
| r1_orig | min_score_0_3_only_images_with_dets | orig_val | 7538.3 ± 2.5 | 0.635 ± 0.001 | 0.729 ± 0.001 | 0.628 ± 0.001 | 0.614 ± 0.002 |
| r1_orig | authors | orig_val_records | 9707.3 ± 4.9 | 0.586 ± 0.001 | 0.673 ± 0.001 | 0.563 ± 0.000 | 0.549 ± 0.002 |

## t3_same_images

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | split | subset | seen_by_this_model | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| r1_orig | v1_test | all | mixed | 5975 | 0.865 ± 0.006 | 0.961 ± 0.004 | 0.856 ± 0.006 | 0.861 ± 0.005 |
| r2_v1 | v1_test | all | no | 5975 | 0.776 ± 0.003 | 0.901 ± 0.002 | 0.776 ± 0.001 | 0.778 ± 0.004 |
| r1_orig | v1_test | seen_by_orig | yes | 5685 | 0.866 ± 0.006 | 0.962 ± 0.003 | 0.857 ± 0.006 | 0.862 ± 0.005 |
| r2_v1 | v1_test | seen_by_orig | no | 5685 | 0.775 ± 0.002 | 0.900 ± 0.002 | 0.774 ± 0.001 | 0.776 ± 0.003 |
| r1_orig | v1_test | seen_by_v1 | no | 0 | — | — | — | — |
| r2_v1 | v1_test | seen_by_v1 | no | 0 | — | — | — | — |
| r1_orig | v1_test | unseen_by_both | no | 290 | 0.800 ± 0.009 | 0.942 ± 0.005 | 0.835 ± 0.009 | 0.839 ± 0.004 |
| r2_v1 | v1_test | unseen_by_both | no | 290 | 0.772 ± 0.003 | 0.905 ± 0.008 | 0.816 ± 0.001 | 0.821 ± 0.010 |
| r1_orig | v2_test | all | mixed | 5797 | 0.869 ± 0.004 | 0.958 ± 0.003 | 0.867 ± 0.005 | 0.885 ± 0.004 |
| r2_v1 | v2_test | all | mixed | 5797 | 0.841 ± 0.005 | 0.932 ± 0.003 | 0.844 ± 0.005 | 0.863 ± 0.005 |
| r1_orig | v2_test | seen_by_orig | yes | 5357 | 0.872 ± 0.005 | 0.959 ± 0.003 | 0.869 ± 0.005 | 0.886 ± 0.005 |
| r2_v1 | v2_test | seen_by_orig | mixed | 5357 | 0.839 ± 0.005 | 0.932 ± 0.003 | 0.842 ± 0.005 | 0.861 ± 0.005 |
| r1_orig | v2_test | seen_by_v1 | mixed | 2863 | 0.867 ± 0.004 | 0.957 ± 0.002 | 0.865 ± 0.005 | 0.883 ± 0.005 |
| r2_v1 | v2_test | seen_by_v1 | yes | 2863 | 0.908 ± 0.006 | 0.979 ± 0.003 | 0.916 ± 0.007 | 0.917 ± 0.006 |
| r1_orig | v2_test | unseen_by_both | no | 258 | 0.858 ± 0.013 | 0.955 ± 0.007 | 0.847 ± 0.015 | 0.847 ± 0.007 |
| r2_v1 | v2_test | unseen_by_both | no | 258 | 0.833 ± 0.012 | 0.925 ± 0.004 | 0.811 ± 0.012 | 0.816 ± 0.002 |

## t4_missing_labels

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | gt | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| r1_orig | orig_val | 7570 | 0.652 ± 0.000 | 0.755 ± 0.001 | 0.649 ± 0.001 | 0.635 ± 0.001 |
| r1_orig | orig_val_union | 7570 | 0.828 ± 0.005 | 0.951 ± 0.002 | 0.820 ± 0.005 | 0.822 ± 0.005 |

## t5_mixed

mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, mean ± standard deviation over 3 seeds.

| model_group | split | subset | n_images | mAP_cn | mAP_cn_AP50 | mAP_c | mAP_n |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| r2_v1 | v1_test | mixed | 260 | 0.872 ± 0.001 | 0.994 ± 0.002 | 0.874 ± 0.002 | 0.890 ± 0.001 |
| r2_v1 | v1_test | not_mixed | 5715 | 0.762 ± 0.003 | 0.887 ± 0.001 | 0.766 ± 0.001 | 0.770 ± 0.004 |
