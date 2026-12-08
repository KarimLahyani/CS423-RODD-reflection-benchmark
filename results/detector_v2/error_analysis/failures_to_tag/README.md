# Failures to tag (error analysis)

30 failures of r3_v2_s0_p50 on v2 test at T = 0.24, sampled by `analysis/detector_v2/error_analysis_failures_to_tag.py`.
GREEN = ground-truth box of the failure, RED = detection (class, score), GREY = other GT boxes.

Fill in `tagging_sheet.csv`: `tag` (required) and `second_tag` (optional), one of:

- `mirror`
- `glass_or_window`
- `water`
- `curved_surface`
- `identical_objects`
- `small_object`
- `other`

Use `note` for anything else (for example a suspected label error).
