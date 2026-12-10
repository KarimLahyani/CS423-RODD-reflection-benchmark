#!/usr/bin/env python3
"""
analysis/leakage/report_tables.py

Generates formatted report tables and dataset composition summaries:
  Part A: Reads results/leakage/t0..t5_*.csv and writes rounded mean +/- std
          Markdown tables to results/leakage/report/leakage_tables.md.
  Part B: Merges RODD train/val annotations, drops excluded images, verifies
          exact source/split/orientation counts, and writes CSV and Markdown
          tables to results/leakage/report/.

Usage:
  .venv/Scripts/python.exe analysis/leakage/report_tables.py
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "leakage"
REPORT_DIR = RESULTS_DIR / "report"
RODD_ANN_DIR = REPO_ROOT / "RODD" / "annotations"
SPLITS_DIR = REPO_ROOT / "data_prep" / "splits"

PHONE_PATTERN = re.compile(r"IMG_\d{8}_\d{6}")

REPORT_METRICS = ("mAP_cn", "mAP_cn_AP50", "mAP_c", "mAP_n")

TABLE_FILES = (
    "t0_val_check.csv",
    "t1_seen_unseen.csv",
    "t2_scoring_bug.csv",
    "t3_same_images.csv",
    "t4_missing_labels.csv",
    "t5_mixed.csv",
)

# What each table shows and what it does not show, printed under the table.
TABLE_NOTES = {
    "t0_val_check": (
        "Shows: `score.py` scores each model on its own validation split (R1 0.652 on orig val, "
        "R2 0.734 on v1 val), as a sanity check of the detections files.",
        "Does not show: leakage. The two validation sets are different images, and orig val has "
        "missing labels (t4), so the two numbers cannot be compared.",
    ),
    "t1_seen_unseen": (
        "Shows: with the union ground truth, one model on one test set scores 0.831 on the orig val "
        "images whose duplicate group is also in orig train and 0.782 on the 857 images whose group "
        "is not: the most direct measure of leakage in this study.",
        "Does not show: that the gap is caused by leakage alone, since the unseen images may differ in "
        "difficulty. With the original orig val labels the order is reversed (0.624 against 0.782), "
        "because the missing labels fall on the images shared with train.",
    ),
    "t2_scoring_bug": (
        "Shows: the same R1 detections score 0.652 per image, 0.597 record-wise and 0.586 with the "
        "authors' full settings, so the scoring method alone moves mAP by up to 0.066.",
        "Does not show: anything about leakage; it compares scoring methods on fixed detections.",
    ),
    "t3_same_images": (
        "Shows: on v1 test, R1 (trained on orig) scores 0.865 and R2 (trained on v1) 0.776; on the "
        "290 v1 test images neither model saw, R1 still leads, 0.800 against 0.772.",
        "Does not show: a pure leakage effect. R1 trained on more images (14,922 against 11,612), the "
        "unseen subset is small, and it excludes only near-duplicate groups, not whole sessions, so "
        "photos from the same session can still be in both training sets.",
    ),
    "t4_missing_labels": (
        "Shows: R1 scores 0.652 on orig val with its own labels and 0.828 when each image shared with "
        "orig train gets the union of its train and val boxes, so missing labels in orig val cost "
        "about 0.18 mAP.",
        "Does not show: that the union ground truth is complete; it only repairs images present in "
        "both original splits.",
    ),
    "t5_mixed": (
        "Shows: R2 scores higher on the 260 v1 test images that hold both a real and a reflected "
        "object (mAP_n 0.890) than on the rest (0.770).",
        "Does not show: that R2 tells real from reflected without help from the photo style. All 260 "
        "images come from sessions sess_00 (235) and sess_01 (25), whose other 1,065 photos are in v1 "
        "train, so they are close to scenes the model was trained on.",
    ),
}

SPLITS_ORDER = ("train", "val", "test")
SOURCES_ORDER = ("phone", "web")
VERSIONS_ORDER = ("v1", "v2")

# Expected counts verified independently
EXPECTED_TOTAL_IMAGES = 19519
EXPECTED_TOTAL_BOXES = 32468

EXPECTED_SOURCE_COUNTS = {
    "phone": {"images": 12842, "boxes": 14799, "real_boxes": 1406, "reflected_boxes": 13393},
    "web": {"images": 6677, "boxes": 17669, "real_boxes": 17669, "reflected_boxes": 0},
}

EXPECTED_SPLIT_COUNTS = {
    "v1": {
        "train": {
            "images": 11612,
            "phone_real_boxes": 1065,
            "phone_reflected_boxes": 8037,
            "web_real_boxes": 10377,
            "web_reflected_boxes": 0,
            "images_both_natures": 1064,
        },
        "val": {
            "images": 1932,
            "phone_real_boxes": 81,
            "phone_reflected_boxes": 1340,
            "web_real_boxes": 1838,
            "web_reflected_boxes": 0,
            "images_both_natures": 81,
        },
        "test": {
            "images": 5975,
            "phone_real_boxes": 260,
            "phone_reflected_boxes": 4016,
            "web_real_boxes": 5454,
            "web_reflected_boxes": 0,
            "images_both_natures": 260,
        },
    },
    "v2": {
        "train": {
            "images": 11517,
            "phone_real_boxes": 289,
            "phone_reflected_boxes": 8208,
            "web_real_boxes": 10871,
            "web_reflected_boxes": 0,
            "images_both_natures": 289,
        },
        "val": {
            "images": 2205,
            "phone_real_boxes": 1117,
            "phone_reflected_boxes": 2013,
            "web_real_boxes": 1381,
            "web_reflected_boxes": 0,
            "images_both_natures": 1116,
        },
        "test": {
            "images": 5797,
            "phone_real_boxes": 0,
            "phone_reflected_boxes": 3172,
            "web_real_boxes": 5417,
            "web_reflected_boxes": 0,
            "images_both_natures": 0,
        },
    },
}


def format_markdown_table(headers: list[str], rows: list[list[str]], right_align_cols: set[int] | None = None) -> str:
    right_align_cols = right_align_cols or set()
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    seps = ["---:" if i in right_align_cols else "---" for i in range(len(headers))]
    lines.append("| " + " | ".join(seps) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def format_mean_std_cell(mean_str: str, std_str: str) -> str:
    mean_val = float(mean_str)
    std_val = float(std_str)
    return f"{mean_val:.3f} \u00b1 {std_val:.3f}"


def format_n_images_cell(mean_str: str, std_str: str) -> str:
    mean_val = float(mean_str)
    std_val = float(std_str) if std_str != "" else 0.0
    if std_val == 0.0 and mean_val.is_integer():
        return str(int(mean_val))
    return f"{mean_val:.1f} \u00b1 {std_val:.1f}"


def build_leakage_tables() -> Path:
    """Part A: Read results/leakage/t0..t5_*.csv and write Markdown tables."""
    sections = [
        "# Leakage analysis summary tables",
        "",
        "Rounded directly from `results/leakage/t0..t5_*.csv` without recomputation.",
        "",
    ]

    for csv_name in TABLE_FILES:
        csv_path = RESULTS_DIR / csv_name
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing expected CSV file: {csv_path}")

        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            if "run" not in fieldnames:
                raise ValueError(f"Column 'run' not found in {csv_path}")
            run_idx = fieldnames.index("run")
            group_cols = fieldnames[:run_idx]

            groups: dict[tuple[str, ...], dict[str, dict[str, str]]] = collections.OrderedDict()
            for row in reader:
                key = tuple(row[c] for c in group_cols)
                row_type = row["row_type"]
                if key not in groups:
                    groups[key] = {}
                if row_type in ("mean", "std", "empty"):
                    groups[key][row_type] = row

        md_headers = group_cols + ["n_images"] + list(REPORT_METRICS)
        md_rows = []
        for key, typed_rows in groups.items():
            prefix = list(key)
            if "empty" in typed_rows:
                md_rows.append(prefix + ["0"] + ["\u2014"] * len(REPORT_METRICS))
            elif "mean" in typed_rows and "std" in typed_rows:
                mean_row = typed_rows["mean"]
                std_row = typed_rows["std"]
                n_img_cell = format_n_images_cell(mean_row["n_images"], std_row["n_images"])
                metric_cells = [
                    format_mean_std_cell(mean_row[col], std_row[col])
                    for col in REPORT_METRICS
                ]
                md_rows.append(prefix + [n_img_cell] + metric_cells)
            else:
                raise ValueError(
                    f"Incomplete summary rows for group {key} in {csv_name}: found {sorted(typed_rows.keys())}"
                )

        table_name = csv_path.stem
        right_align = set(range(len(group_cols), len(md_headers)))
        sections.append(f"## {table_name}")
        sections.append("")
        sections.append(
            "mAP = mean Average Precision averaged over IoU thresholds 0.50:0.95, "
            "mean \u00b1 standard deviation over 3 seeds."
        )
        sections.append("")
        sections.append(format_markdown_table(md_headers, md_rows, right_align_cols=right_align))
        sections.append("")
        for note in TABLE_NOTES[table_name]:
            sections.append(f"- {note}")
        sections.append("")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "leakage_tables.md"
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(sections))
    print(f"Part A: Wrote {len(TABLE_FILES)} tables to {out_path.relative_to(REPO_ROOT).as_posix()}")
    return out_path


def load_excluded_images(path: Path) -> set[str]:
    excluded = set()
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fn = row["file_name"].strip()
            if fn:
                excluded.add(fn)
    if len(excluded) != 5:
        raise AssertionError(f"Expected 5 excluded images in {path}, got {len(excluded)}")
    return excluded


def load_split_map(path: Path) -> dict[str, str]:
    split_map = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fn = row["file_name"].strip()
            sp = row["split"].strip()
            if fn in split_map:
                raise AssertionError(f"Duplicate file_name '{fn}' in {path}")
            split_map[fn] = sp
    return split_map


def classify_source(file_name: str) -> str:
    return "phone" if PHONE_PATTERN.search(file_name) else "web"


def classify_orientation(width: int, height: int) -> str:
    if height > width:
        return "portrait"
    if width > height:
        return "landscape"
    return "square"


def merge_rodd_annotations(excluded: set[str]) -> tuple[dict[str, dict], dict[str, set[tuple[int, tuple]]]]:
    """Merge train and val RODD annotations per file_name, deduplicate boxes, drop excluded."""
    images_by_fn: dict[str, dict] = {}
    boxes_by_fn: dict[str, set[tuple[int, tuple]]] = collections.defaultdict(set)

    for ann_name in ("instances_train2017.json", "instances_val2017.json"):
        ann_path = RODD_ANN_DIR / ann_name
        with open(ann_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        id_to_fn = {}
        for img in data["images"]:
            fn = img["file_name"]
            id_to_fn[img["id"]] = fn
            if fn in excluded:
                continue
            w = int(img["width"])
            h = int(img["height"])
            if fn in images_by_fn:
                prev = images_by_fn[fn]
                if prev["width"] != w or prev["height"] != h:
                    raise AssertionError(
                        f"Inconsistent image dimensions for {fn}: "
                        f"({prev['width']}, {prev['height']}) vs ({w}, {h})"
                    )
            else:
                images_by_fn[fn] = {
                    "width": w,
                    "height": h,
                    "source": classify_source(fn),
                    "orientation": classify_orientation(w, h),
                }
                boxes_by_fn[fn]  # ensure key exists even if 0 boxes

        for ann in data["annotations"]:
            fn = id_to_fn[ann["image_id"]]
            if fn in excluded:
                continue
            cat_id = int(ann["category_id"])
            bbox = tuple(ann["bbox"])
            boxes_by_fn[fn].add((cat_id, bbox))

    return images_by_fn, boxes_by_fn


def assert_equal(label: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise AssertionError(f"Count mismatch for {label}: expected {expected:,}, got {actual:,}")


def build_composition_tables() -> list[Path]:
    """Part B: Compute dataset composition tables, verify assertions, and write CSV/MD outputs."""
    excluded = load_excluded_images(SPLITS_DIR / "excluded_images.csv")
    images_by_fn, boxes_by_fn = merge_rodd_annotations(excluded)

    total_images = len(images_by_fn)
    total_boxes = sum(len(b) for b in boxes_by_fn.values())
    assert_equal("total images", total_images, EXPECTED_TOTAL_IMAGES)
    assert_equal("total boxes", total_boxes, EXPECTED_TOTAL_BOXES)

    # 1. Source composition
    source_stats = {
        src: {"images": 0, "boxes": 0, "real_boxes": 0, "reflected_boxes": 0}
        for src in SOURCES_ORDER
    }
    natures_by_fn: dict[str, set[int]] = {}
    box_counts_by_fn: dict[str, tuple[int, int]] = {}

    for fn, meta in images_by_fn.items():
        src = meta["source"]
        boxes = boxes_by_fn[fn]
        n_real = 0
        n_refl = 0
        natures = set()
        for cat_id, _ in boxes:
            nature = cat_id // 10
            natures.add(nature)
            if nature == 0:
                n_real += 1
            elif nature == 1:
                n_refl += 1
            else:
                raise AssertionError(f"Unexpected category_id {cat_id} in {fn}")
        natures_by_fn[fn] = natures
        box_counts_by_fn[fn] = (n_real, n_refl)

        s = source_stats[src]
        s["images"] += 1
        s["boxes"] += len(boxes)
        s["real_boxes"] += n_real
        s["reflected_boxes"] += n_refl

    for src in SOURCES_ORDER:
        for field, expected_val in EXPECTED_SOURCE_COUNTS[src].items():
            assert_equal(f"source={src} {field}", source_stats[src][field], expected_val)

    # 2. Split composition and 3. Orientation composition
    split_maps = {
        ver: load_split_map(SPLITS_DIR / ver / "split.csv")
        for ver in VERSIONS_ORDER
    }

    split_stats = {}
    orient_stats = {}

    for ver in VERSIONS_ORDER:
        smap = split_maps[ver]
        if set(smap.keys()) != set(images_by_fn.keys()):
            missing_in_split = len(set(images_by_fn.keys()) - set(smap.keys()))
            extra_in_split = len(set(smap.keys()) - set(images_by_fn.keys()))
            raise AssertionError(
                f"{ver} split.csv image set does not match merged RODD images "
                f"(missing={missing_in_split}, extra={extra_in_split})"
            )

        split_stats[ver] = {
            sp: {
                "images": 0,
                "phone_real_boxes": 0,
                "phone_reflected_boxes": 0,
                "web_real_boxes": 0,
                "web_reflected_boxes": 0,
                "images_both_natures": 0,
            }
            for sp in SPLITS_ORDER
        }
        orient_stats[ver] = {
            (sp, src): {"portrait": 0, "landscape": 0, "square": 0}
            for sp in SPLITS_ORDER
            for src in SOURCES_ORDER
        }

        for fn, sp in smap.items():
            if sp not in split_stats[ver]:
                raise AssertionError(f"Unexpected split '{sp}' for {fn} in {ver}")
            meta = images_by_fn[fn]
            src = meta["source"]
            orient = meta["orientation"]
            n_real, n_refl = box_counts_by_fn[fn]

            st = split_stats[ver][sp]
            st["images"] += 1
            st[f"{src}_real_boxes"] += n_real
            st[f"{src}_reflected_boxes"] += n_refl
            if natures_by_fn[fn] == {0, 1}:
                st["images_both_natures"] += 1

            orient_stats[ver][(sp, src)][orient] += 1

        # Verify expected split counts
        for sp in SPLITS_ORDER:
            for field, expected_val in EXPECTED_SPLIT_COUNTS[ver][sp].items():
                assert_equal(f"{ver} {sp} {field}", split_stats[ver][sp][field], expected_val)

        # Cross-check orientation totals against split and source image totals
        for sp in SPLITS_ORDER:
            orient_sp_total = sum(
                sum(orient_stats[ver][(sp, src)].values())
                for src in SOURCES_ORDER
            )
            assert_equal(f"{ver} {sp} orientation total", orient_sp_total, split_stats[ver][sp]["images"])
        for src in SOURCES_ORDER:
            orient_src_total = sum(
                sum(orient_stats[ver][(sp, src)].values())
                for sp in SPLITS_ORDER
            )
            assert_equal(f"{ver} {src} orientation total", orient_src_total, source_stats[src]["images"])

    # Write CSV files
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    written = []

    source_header = ["source", "images", "boxes", "real_boxes", "reflected_boxes"]
    source_rows = [
        [
            src,
            source_stats[src]["images"],
            source_stats[src]["boxes"],
            source_stats[src]["real_boxes"],
            source_stats[src]["reflected_boxes"],
        ]
        for src in SOURCES_ORDER
    ]
    p_source = REPORT_DIR / "composition_source.csv"
    write_csv(p_source, source_header, source_rows)
    written.append(p_source)

    splits_header = [
        "version",
        "split",
        "images",
        "phone_real_boxes",
        "phone_reflected_boxes",
        "web_real_boxes",
        "web_reflected_boxes",
        "images_both_natures",
    ]
    splits_rows = []
    for ver in VERSIONS_ORDER:
        for sp in SPLITS_ORDER:
            st = split_stats[ver][sp]
            splits_rows.append([
                ver,
                sp,
                st["images"],
                st["phone_real_boxes"],
                st["phone_reflected_boxes"],
                st["web_real_boxes"],
                st["web_reflected_boxes"],
                st["images_both_natures"],
            ])
    p_splits = REPORT_DIR / "composition_splits.csv"
    write_csv(p_splits, splits_header, splits_rows)
    written.append(p_splits)

    orient_header = ["version", "split", "source", "portrait", "landscape", "square"]
    orient_rows = []
    for ver in VERSIONS_ORDER:
        for sp in SPLITS_ORDER:
            for src in SOURCES_ORDER:
                o = orient_stats[ver][(sp, src)]
                orient_rows.append([ver, sp, src, o["portrait"], o["landscape"], o["square"]])
    p_orient = REPORT_DIR / "composition_orientation.csv"
    write_csv(p_orient, orient_header, orient_rows)
    written.append(p_orient)

    # Write combined composition.md
    md_sections = [
        "# RODD dataset composition",
        "",
        f"Merged `instances_train2017.json` and `instances_val2017.json` per `file_name` "
        f"(deduplicating identical `(category_id, bbox)` boxes within each image and dropping "
        f"the 5 excluded images): **{total_images:,} images** and **{total_boxes:,} boxes**.",
        "",
        "## Composition by source (`composition_source.csv`)",
        "",
        "Source is `phone` if the file name matches `IMG_\\d{8}_\\d{6}`, otherwise `web`.",
        "",
        format_markdown_table(
            source_header,
            [[row[0]] + [f"{v:,}" for v in row[1:]] for row in source_rows],
            right_align_cols={1, 2, 3, 4},
        ),
        "",
        "## Composition by split (`composition_splits.csv`)",
        "",
        "Box nature is `category_id // 10` (0 = real, 1 = reflected).",
        "",
        format_markdown_table(
            splits_header,
            [[row[0], row[1]] + [f"{v:,}" for v in row[2:]] for row in splits_rows],
            right_align_cols={2, 3, 4, 5, 6, 7},
        ),
        "",
        "## Orientation by split and source (`composition_orientation.csv`)",
        "",
        "Orientation is `portrait` if height > width, `landscape` if width > height, and `square` otherwise.",
        "",
        format_markdown_table(
            orient_header,
            [[row[0], row[1], row[2]] + [f"{v:,}" for v in row[3:]] for row in orient_rows],
            right_align_cols={3, 4, 5},
        ),
        "",
    ]

    p_md = REPORT_DIR / "composition.md"
    with open(p_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md_sections))
    written.append(p_md)

    # Print verified summary numbers
    print("Part B: Dataset composition verified:")
    print(f"  Total: {total_images:,} images, {total_boxes:,} boxes")
    for src in SOURCES_ORDER:
        s = source_stats[src]
        print(
            f"  {src:5s}: {s['images']:,} images, {s['boxes']:,} boxes "
            f"({s['real_boxes']:,} real, {s['reflected_boxes']:,} reflected)"
        )
    for ver in VERSIONS_ORDER:
        img_str = " / ".join(f"{split_stats[ver][sp]['images']:,}" for sp in SPLITS_ORDER)
        pr_str = " / ".join(f"{split_stats[ver][sp]['phone_real_boxes']:,}" for sp in SPLITS_ORDER)
        pm_str = " / ".join(f"{split_stats[ver][sp]['phone_reflected_boxes']:,}" for sp in SPLITS_ORDER)
        wr_str = " / ".join(f"{split_stats[ver][sp]['web_real_boxes']:,}" for sp in SPLITS_ORDER)
        both_str = " / ".join(f"{split_stats[ver][sp]['images_both_natures']:,}" for sp in SPLITS_ORDER)
        print(
            f"  {ver} (train/val/test): images={img_str}; phone_real={pr_str}; "
            f"phone_refl={pm_str}; web_real={wr_str}; both_natures={both_str}"
        )
    print(
        "  Wrote: "
        + ", ".join(p.relative_to(REPO_ROOT).as_posix() for p in written)
    )
    return written


def main() -> None:
    build_leakage_tables()
    build_composition_tables()


if __name__ == "__main__":
    main()
