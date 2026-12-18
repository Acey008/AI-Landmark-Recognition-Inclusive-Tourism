# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:13:37 2026

@author: Samsung
"""


# ============================================================
# STEP 4.7.4
# FINAL CLEANED LONDON DATASET INTEGRITY AUDIT
# ============================================================

from pathlib import Path
import hashlib
import struct
import os

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

INPUT_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "cleaned_dataset"
)

MANIFEST_PATH = (
    INPUT_DIR
    / "cleaned_london_manifest.csv"
)

OUTPUT_DIR = (
    INPUT_DIR
    / "final_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_TOTAL = 1335
EXPECTED_CLASSES = 10

EXPECTED_KEEP = 1156
EXPECTED_RELABEL = 179

EXPECTED_SPLITS = {
    "training": 923,
    "validation": 210,
    "testing": 202
}

MIN_IMAGE_WIDTH = 64
MIN_IMAGE_HEIGHT = 64

print("=" * 70)
print("STEP 4.7.4 - FINAL CLEANED DATASET INTEGRITY AUDIT")
print("=" * 70)

print("\nManifest:", MANIFEST_PATH)
print("Output directory:", OUTPUT_DIR)


# ============================================================
# 2. LOAD CLEANED LONDON MANIFEST
# ============================================================

if not MANIFEST_PATH.is_file():

    raise FileNotFoundError(
        f"Manifest not found:\n{MANIFEST_PATH}"
    )

df = pd.read_csv(
    MANIFEST_PATH,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

if df.empty:

    raise ValueError(
        "The cleaned London manifest is empty."
    )

print("\n--- MANIFEST INFORMATION ---")

print("Manifest records:", len(df))

print("\nAvailable columns:")

for column in df.columns:

    print(" -", column)


# ============================================================
# 3. DEFINE ACTUAL MANIFEST COLUMNS
# ============================================================

# These column names match the actual cleaned manifest.

id_col = "review_image_id"

path_col = "path"

class_col = "final_class"

active_class_col = "class"

split_col = "split"

original_split_col = "original_split"

original_class_col = "original_class"

decision_col = "final_decision"

required_columns = [

    id_col,

    path_col,

    class_col,

    active_class_col,

    split_col,

    original_split_col,

    original_class_col,

    decision_col

]

missing_columns = [

    column

    for column in required_columns

    if column not in df.columns

]

if missing_columns:

    raise ValueError(

        "Required manifest columns are missing:\n"

        f"{missing_columns}"

    )

print("\n--- IDENTIFIED COLUMNS ---")

print("Image ID:", id_col)

print("Image path:", path_col)

print("Final class:", class_col)

print("Active class:", active_class_col)

print("Dataset split:", split_col)

print("Original split:", original_split_col)

print("Original class:", original_class_col)

print("Final decision:", decision_col)

print("\nRequired column identification: PASSED")


# ============================================================
# 4. NORMALISATION FUNCTIONS
# ============================================================

SPLIT_MAPPING = {

    "train": "training",

    "training": "training",

    "val": "validation",

    "valid": "validation",

    "validation": "validation",

    "test": "testing",

    "testing": "testing"

}


def normalise_split(value):

    value = str(value).strip().lower()

    return SPLIT_MAPPING.get(
        value,
        value
    )


def normalise_class(value):

    value = str(value).strip().lower()

    value = value.replace("_", " ")

    value = value.replace("-", " ")

    return " ".join(value.split())


def resolve_image_path(value):

    value = str(value).strip()

    if not value:

        raise ValueError(
            "Empty image path."
        )

    path = Path(value)

    if path.is_absolute():

        return path.resolve()

    candidates = [

        PROJECT_DIR / path,

        INPUT_DIR / path,

        PROJECT_DIR / "processed_data" / path

    ]

    existing_paths = {

        candidate.resolve()

        for candidate in candidates

        if candidate.is_file()

    }

    if len(existing_paths) > 1:

        raise ValueError(
            f"Ambiguous relative path: {value}"
        )

    if existing_paths:

        return next(iter(existing_paths))

    return candidates[0].resolve()


# Create temporary audit columns.

df["audit_image_id"] = (
    df[id_col]
    .astype(str)
    .str.strip()
)

df["audit_class"] = (
    df[class_col]
    .apply(normalise_class)
)

df["audit_active_class"] = (
    df[active_class_col]
    .apply(normalise_class)
)

df["audit_original_class"] = (
    df[original_class_col]
    .apply(normalise_class)
)

df["audit_split"] = (
    df[split_col]
    .apply(normalise_split)
)

df["audit_original_split"] = (
    df[original_split_col]
    .apply(normalise_split)
)

df["audit_decision"] = (
    df[decision_col]
    .astype(str)
    .str.strip()
    .str.upper()
)


# ============================================================
# 5. AUDIT RESULT TRACKING
# ============================================================

audit_results = []


def record_check(name, status, details):

    audit_results.append({

        "audit_check": name,

        "status": status,

        "details": str(details)

    })

    print(f"\n{name}: {status}")

    print(f"  {details}")


print("\n--- BASIC MANIFEST VALIDATION ---")


# ============================================================
# 6. VALIDATE TOTAL RECORD COUNT
# ============================================================

record_check(

    "Manifest record count",

    "PASS" if len(df) == EXPECTED_TOTAL else "FAIL",

    f"Expected: {EXPECTED_TOTAL}; actual: {len(df)}"

)


# ============================================================
# 7. CHECK MISSING MANIFEST VALUES
# ============================================================

missing_values = df[

    df["audit_image_id"].eq("")

    | df["audit_class"].eq("")

    | df["audit_original_class"].eq("")

    | df["audit_active_class"].eq("")

    | df["audit_split"].eq("")

    | df["audit_original_split"].eq("")

    | df["audit_decision"].eq("")

    | df[path_col].str.strip().eq("")

].copy()

record_check(

    "Required manifest values",

    "PASS" if missing_values.empty else "FAIL",

    f"Records with missing values: {len(missing_values)}"

)


# ============================================================
# 8. CHECK IMAGE ID UNIQUENESS
# ============================================================

duplicate_ids = df[

    df["audit_image_id"].duplicated(
        keep=False
    )

].copy()

record_check(

    "Image ID uniqueness",

    "PASS" if duplicate_ids.empty else "FAIL",

    f"Records with duplicate IDs: {len(duplicate_ids)}"

)


# ============================================================
# 9. VALIDATE FINAL CLEANING DECISIONS
# ============================================================

invalid_decisions = df[

    ~df["audit_decision"].isin(
        ["KEEP", "RELABEL"]
    )

].copy()

keep_count = int(

    df["audit_decision"].eq("KEEP").sum()

)

relabel_count = int(

    df["audit_decision"].eq("RELABEL").sum()

)

record_check(

    "Accepted cleaning decisions",

    "PASS" if invalid_decisions.empty else "FAIL",

    f"Invalid decisions: {len(invalid_decisions)}"

)

decision_counts_correct = (

    keep_count == EXPECTED_KEEP

    and relabel_count == EXPECTED_RELABEL

)

record_check(

    "Cleaning decision counts",

    "PASS" if decision_counts_correct else "FAIL",

    f"KEEP: {keep_count}; RELABEL: {relabel_count}"

)

# KEEP images must retain their original class.
# RELABEL images must have a changed class.

invalid_label_changes = df[

    (

        df["audit_decision"].eq("KEEP")

        & df["audit_class"].ne(
            df["audit_original_class"]
        )

    )

    |

    (

        df["audit_decision"].eq("RELABEL")

        & df["audit_class"].eq(
            df["audit_original_class"]
        )

    )

].copy()

record_check(

    "Cleaning decision label consistency",

    "PASS" if invalid_label_changes.empty else "FAIL",

    f"Inconsistent label changes: "
    f"{len(invalid_label_changes)}"

)


# ============================================================
# 10. CHECK FINAL CLASS CONSISTENCY
# ============================================================

class_mismatches = df[

    df["audit_class"].ne(
        df["audit_active_class"]
    )

].copy()

record_check(

    "Final and active class consistency",

    "PASS" if class_mismatches.empty else "FAIL",

    f"Class label mismatches: {len(class_mismatches)}"

)

actual_classes = sorted(

    class_name

    for class_name in df["audit_class"].unique()

    if class_name != ""

)

record_check(

    "Landmark class count",

    "PASS" if len(actual_classes) == EXPECTED_CLASSES
    else "FAIL",

    f"Expected: {EXPECTED_CLASSES}; "
    f"actual: {len(actual_classes)}"

)

print("\n--- FINAL LANDMARK CLASSES ---")

for number, class_name in enumerate(
    actual_classes,
    start=1
):

    print(
        f"{number}. {class_name.title()}"
    )


# ============================================================
# 11. VALIDATE DATASET SPLITS
# ============================================================

invalid_splits = df[

    ~df["audit_split"].isin(
        EXPECTED_SPLITS.keys()
    )

].copy()

record_check(

    "Valid dataset split names",

    "PASS" if invalid_splits.empty else "FAIL",

    f"Invalid split records: {len(invalid_splits)}"

)

split_counts = (

    df["audit_split"]

    .value_counts()

    .reindex(
        EXPECTED_SPLITS.keys(),
        fill_value=0
    )

)

print("\n--- SPLIT DISTRIBUTION ---")

for split, expected in EXPECTED_SPLITS.items():

    actual = int(
        split_counts[split]
    )

    record_check(

        f"{split.title()} image count",

        "PASS" if actual == expected else "FAIL",

        f"Expected: {expected}; actual: {actual}"

    )


# ============================================================
# 12. CHECK ORIGINAL SPLIT PRESERVATION
# ============================================================

split_changes = df[

    df["audit_original_split"].ne(
        df["audit_split"]
    )

].copy()

record_check(

    "Original split preservation",

    "PASS" if split_changes.empty else "FAIL",

    f"Changed split assignments: {len(split_changes)}"

)


# ============================================================
# 13. CHECK CLASS COVERAGE ACROSS SPLITS
# ============================================================

class_split = pd.crosstab(

    df["audit_class"],

    df["audit_split"]

)

class_split = class_split.reindex(

    index=actual_classes,

    columns=list(EXPECTED_SPLITS.keys()),

    fill_value=0

)

class_split.index.name = "class"

class_split.columns.name = None

class_split["total"] = class_split.sum(
    axis=1
)

missing_class_splits = []

for class_name, row in class_split.iterrows():

    for split in EXPECTED_SPLITS:

        if row[split] == 0:

            missing_class_splits.append({

                "class": class_name,

                "split": split

            })

missing_class_splits = pd.DataFrame(

    missing_class_splits,

    columns=[
        "class",
        "split"
    ]

)

print("\n--- CLASS-SPLIT DISTRIBUTION ---")

print(class_split.to_string())

record_check(

    "Class coverage across dataset splits",

    "PASS" if missing_class_splits.empty else "FAIL",

    f"Missing class-split combinations: "
    f"{len(missing_class_splits)}"

)


# ============================================================
# 14. IMAGE HASHING FUNCTIONS
# ============================================================

def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(

            lambda: file.read(1024 * 1024),

            b""

        ):

            sha256.update(block)

    return sha256.hexdigest()


def calculate_pixel_hash(image):

    image = (

        ImageOps.exif_transpose(image)

        .convert("RGB")

    )

    sha256 = hashlib.sha256()

    sha256.update(

        struct.pack(

            ">II",

            image.width,

            image.height

        )

    )

    sha256.update(
        image.tobytes()
    )

    return sha256.hexdigest()


# ============================================================
# 15. VERIFY EVERY IMAGE FILE
# ============================================================

print("\n--- IMAGE FILE INTEGRITY AUDIT ---")

image_records = []

for _, row in tqdm(

    df.iterrows(),

    total=len(df),

    desc="Auditing London images",

    unit="image"

):

    result = {

        "image_id": row["audit_image_id"],

        "class": row["audit_class"],

        "original_class": row["audit_original_class"],

        "split": row["audit_split"],

        "decision": row["audit_decision"],

        "manifest_path": row[path_col],

        "resolved_path": "",

        "path_key": "",

        "file_exists": False,

        "readable": False,

        "width": 0,

        "height": 0,

        "image_format": "",

        "image_mode": "",

        "file_size_bytes": 0,

        "file_sha256": "",

        "pixel_sha256": "",

        "small_image": False,

        "error": ""

    }

    try:

        image_path = resolve_image_path(
            row[path_col]
        )

        result["resolved_path"] = str(
            image_path
        )

        result["path_key"] = os.path.normcase(
            str(image_path)
        )

        result["file_exists"] = (
            image_path.is_file()
        )

        if not result["file_exists"]:

            raise FileNotFoundError(
                "Image file does not exist."
            )

        result["file_size_bytes"] = (
            image_path.stat().st_size
        )

        # Calculate exact file hash.

        result["file_sha256"] = (
            calculate_file_hash(image_path)
        )

        # Verify image structure.

        with Image.open(image_path) as image:

            image.verify()

        # Reopen and decode the complete image.

        with Image.open(image_path) as image:

            image.load()

            result["image_format"] = (
                image.format or ""
            )

            result["image_mode"] = image.mode

            corrected_image = (
                ImageOps.exif_transpose(image)
            )

            width, height = corrected_image.size

            result["width"] = width

            result["height"] = height

            result["pixel_sha256"] = (
                calculate_pixel_hash(image)
            )

            result["small_image"] = (

                width < MIN_IMAGE_WIDTH

                or height < MIN_IMAGE_HEIGHT

            )

            result["readable"] = True

    except Exception as error:

        result["error"] = str(error)

    image_records.append(result)

image_audit = pd.DataFrame(
    image_records
)

print("\nImage inspection completed.")


# ============================================================
# 16. IDENTIFY MISSING, CORRUPTED AND SMALL IMAGES
# ============================================================

missing_images = image_audit[

    ~image_audit["file_exists"]

].copy()

corrupted_images = image_audit[

    image_audit["file_exists"]

    & ~image_audit["readable"]

].copy()

small_images = image_audit[

    image_audit["readable"]

    & image_audit["small_image"]

].copy()

readable_images = image_audit[

    image_audit["readable"]

].copy()

print("\n--- IMAGE VALIDATION RESULTS ---")

record_check(

    "Image file existence",

    "PASS" if missing_images.empty else "FAIL",

    f"Missing or unresolved images: {len(missing_images)}"

)

record_check(

    "Image readability",

    "PASS" if len(readable_images) == len(df) else "FAIL",

    f"Readable: {len(readable_images)}; "
    f"corrupted or unreadable: {len(corrupted_images)}"

)

record_check(

    "Minimum image dimensions",

    "PASS" if small_images.empty else "WARNING",

    f"Images smaller than "
    f"{MIN_IMAGE_WIDTH} x {MIN_IMAGE_HEIGHT}: "
    f"{len(small_images)}"

)


# ============================================================
# 17. CHECK DUPLICATE IMAGE PATHS
# ============================================================

valid_paths = image_audit[

    image_audit["path_key"].ne("")

].copy()

duplicate_paths = valid_paths[

    valid_paths["path_key"].duplicated(
        keep=False
    )

].copy()

record_check(

    "Image path uniqueness",

    "PASS" if duplicate_paths.empty else "FAIL",

    f"Records sharing image paths: {len(duplicate_paths)}"

)


# ============================================================
# 18. EXACT DUPLICATE IMAGE DETECTION
# ============================================================

def find_duplicate_groups(data, hash_column):

    valid = data[

        data[hash_column].ne("")

    ].copy()

    records = []

    group_number = 0

    for hash_value, group in valid.groupby(
        hash_column
    ):

        if len(group) < 2:

            continue

        group_number += 1

        cross_split = (
            group["split"].nunique() > 1
        )

        conflicting_labels = (
            group["class"].nunique() > 1
        )

        for _, row in group.iterrows():

            records.append({

                "duplicate_group": group_number,

                "hash_type": hash_column,

                "hash_value": hash_value,

                "group_size": len(group),

                "image_id": row["image_id"],

                "class": row["class"],

                "split": row["split"],

                "image_path": row["resolved_path"],

                "cross_split": cross_split,

                "conflicting_labels": conflicting_labels

            })

    return pd.DataFrame(

        records,

        columns=[

            "duplicate_group",

            "hash_type",

            "hash_value",

            "group_size",

            "image_id",

            "class",

            "split",

            "image_path",

            "cross_split",

            "conflicting_labels"

        ]

    )


file_duplicates = find_duplicate_groups(

    image_audit,

    "file_sha256"

)

pixel_duplicates = find_duplicate_groups(

    readable_images,

    "pixel_sha256"

)

all_duplicates = pd.concat(

    [
        file_duplicates,
        pixel_duplicates
    ],

    ignore_index=True

)

file_duplicate_groups = (

    file_duplicates["duplicate_group"]

    .nunique()

)

pixel_duplicate_groups = (

    pixel_duplicates["duplicate_group"]

    .nunique()

)

print("\n--- EXACT DUPLICATE ANALYSIS ---")

record_check(

    "Byte-identical image duplicates",

    "PASS" if file_duplicates.empty else "WARNING",

    f"Duplicate groups: {file_duplicate_groups}"

)

record_check(

    "Pixel-identical image duplicates",

    "PASS" if pixel_duplicates.empty else "WARNING",

    f"Duplicate groups: {pixel_duplicate_groups}"

)


# ============================================================
# 19. CHECK CROSS-SPLIT DATA LEAKAGE
# ============================================================

cross_split_duplicates = all_duplicates.loc[

    all_duplicates["cross_split"].eq(True)

].copy()

leakage_image_count = (

    cross_split_duplicates["image_id"]

    .nunique()

)

record_check(

    "Exact duplicate cross-split leakage",

    "PASS" if cross_split_duplicates.empty else "FAIL",

    f"Unique image IDs involved: {leakage_image_count}"

)


# ============================================================
# 20. CHECK CONFLICTING LANDMARK LABELS
# ============================================================

conflicting_labels = all_duplicates.loc[

    all_duplicates["conflicting_labels"].eq(True)

].copy()

conflicting_image_count = (

    conflicting_labels["image_id"]

    .nunique()

)

record_check(

    "Duplicate image label consistency",

    "PASS" if conflicting_labels.empty else "FAIL",

    f"Unique image IDs with conflicting labels: "
    f"{conflicting_image_count}"

)


# ============================================================
# 21. IMAGE DIMENSION STATISTICS
# ============================================================

if not readable_images.empty:

    dimension_statistics = (

        readable_images

        .groupby("class")

        .agg(

            image_count=("image_id", "size"),

            min_width=("width", "min"),

            max_width=("width", "max"),

            mean_width=("width", "mean"),

            min_height=("height", "min"),

            max_height=("height", "max"),

            mean_height=("height", "mean"),

            mean_file_size=("file_size_bytes", "mean")

        )

        .round(2)

        .reset_index()

    )

else:

    dimension_statistics = pd.DataFrame(

        columns=[

            "class",

            "image_count",

            "min_width",

            "max_width",

            "mean_width",

            "min_height",

            "max_height",

            "mean_height",

            "mean_file_size"

        ]

    )

print("\n--- IMAGE DIMENSION STATISTICS ---")

print(

    dimension_statistics.to_string(
        index=False
    )

)


# ============================================================
# 22. IMAGE FORMAT DISTRIBUTION
# ============================================================

format_distribution = (

    readable_images["image_format"]

    .value_counts()

    .rename_axis("image_format")

    .reset_index(name="image_count")

)

print("\n--- IMAGE FORMAT DISTRIBUTION ---")

print(

    format_distribution.to_string(
        index=False
    )

)


# ============================================================
# 23. CREATE FINAL AUDIT SUMMARY
# ============================================================

audit_summary = pd.DataFrame(
    audit_results
)

passed_checks = int(

    audit_summary["status"].eq("PASS").sum()

)

failed_checks = int(

    audit_summary["status"].eq("FAIL").sum()

)

warning_checks = int(

    audit_summary["status"].eq("WARNING").sum()

)

unchecked_checks = int(

    audit_summary["status"].eq("NOT_CHECKED").sum()

)

if failed_checks > 0:

    final_status = (
        "FAILED - CORRECTIONS REQUIRED"
    )

elif warning_checks > 0 or unchecked_checks > 0:

    final_status = (
        "REVIEW REQUIRED"
    )

else:

    final_status = (
        "EXACT INTEGRITY AUDIT PASSED"
    )

print("\n--- AUDIT SUMMARY ---")

print(

    audit_summary.to_string(
        index=False
    )

)


# ============================================================
# 24. SAVE ALL AUDIT CSV REPORTS
# ============================================================

output_files = {

    "01_complete_image_audit.csv":
        image_audit,

    "02_missing_images.csv":
        missing_images,

    "03_corrupted_images.csv":
        corrupted_images,

    "04_small_images.csv":
        small_images,

    "05_duplicate_image_ids.csv":
        duplicate_ids,

    "06_duplicate_image_paths.csv":
        duplicate_paths,

    "07_exact_file_duplicates.csv":
        file_duplicates,

    "08_exact_pixel_duplicates.csv":
        pixel_duplicates,

    "09_cross_split_duplicates.csv":
        cross_split_duplicates,

    "10_conflicting_labels.csv":
        conflicting_labels,

    "11_class_split_distribution.csv":
        class_split.reset_index(),

    "12_image_dimension_statistics.csv":
        dimension_statistics,

    "13_image_format_distribution.csv":
        format_distribution,

    "14_missing_class_splits.csv":
        missing_class_splits,

    "15_missing_manifest_values.csv":
        missing_values,

    "16_invalid_splits.csv":
        invalid_splits,

    "17_changed_split_assignments.csv":
        split_changes,

    "18_final_audit_summary.csv":
        audit_summary,

    "20_invalid_cleaning_decisions.csv":
        invalid_decisions,

    "21_class_label_mismatches.csv":
        class_mismatches,

    "22_invalid_label_changes.csv":
        invalid_label_changes

}

print("\n--- SAVING AUDIT REPORTS ---")

for filename, data in output_files.items():

    output_path = OUTPUT_DIR / filename

    data.to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig"

    )

    print(

        f"SAVED: {filename} "

        f"| Records: {len(data)}"

    )


# ============================================================
# 25. GENERATE FINAL TEXT AUDIT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "19_final_dataset_audit_report.txt"

)

report_lines = [

    "=" * 70,

    "FINAL CLEANED LONDON DATASET INTEGRITY AUDIT",

    "=" * 70,

    "",

    "DATASET INFORMATION",

    f"Manifest records: {len(df)}",

    f"Landmark classes: {len(actual_classes)}",

    f"KEEP images: {keep_count}",

    f"RELABEL images: {relabel_count}",

    "",

    "IMAGE INTEGRITY RESULTS",

    f"Readable images: {len(readable_images)}",

    f"Missing images: {len(missing_images)}",

    f"Corrupted images: {len(corrupted_images)}",

    f"Small images: {len(small_images)}",

    f"Duplicate ID records: {len(duplicate_ids)}",

    f"Duplicate path records: {len(duplicate_paths)}",

    "",

    "DUPLICATE AND LEAKAGE ANALYSIS",

    f"Exact file duplicate groups: "
    f"{file_duplicate_groups}",

    f"Exact pixel duplicate groups: "
    f"{pixel_duplicate_groups}",

    f"Cross-split duplicate image IDs: "
    f"{leakage_image_count}",

    f"Conflicting label image IDs: "
    f"{conflicting_image_count}",

    "",

    "CLASS AND SPLIT DISTRIBUTION",

    class_split.to_string(),

    "",

    "AUDIT CHECK RESULTS",

    audit_summary.to_string(index=False),

    "",

    f"Passed checks: {passed_checks}",

    f"Failed checks: {failed_checks}",

    f"Warning checks: {warning_checks}",

    f"Unchecked checks: {unchecked_checks}",

    "",

    f"FINAL STATUS: {final_status}",

    "",

    "AUDIT LIMITATIONS",

    "This audit detects exact file and pixel duplicates.",

    "Resized, cropped or recompressed near-duplicates",

    "require a separate perceptual hashing audit.",

    "The audit covers the cleaned London dataset only.",

    "",

    "No original image files were modified.",

    "No images were automatically removed or relabelled.",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)

print("\nSAVED:", report_path.name)


# ============================================================
# 26. VERIFY ALL GENERATED OUTPUT FILES
# ============================================================

print("\n--- OUTPUT FILE VERIFICATION ---")

verified_output_count = 0

for filename, original_data in output_files.items():

    output_path = OUTPUT_DIR / filename

    if not output_path.is_file():

        raise FileNotFoundError(
            f"Missing output: {output_path}"
        )

    if output_path.stat().st_size == 0:

        raise ValueError(
            f"Empty output file: {output_path}"
        )

    saved_data = pd.read_csv(

        output_path,

        dtype=str,

        keep_default_na=False,

        encoding="utf-8-sig"

    )

    if len(saved_data) != len(original_data):

        raise ValueError(

            f"Record count mismatch: {filename}\n"

            f"Expected: {len(original_data)}\n"

            f"Actual: {len(saved_data)}"

        )

    verified_output_count += 1

    print(

        f"VERIFIED: {filename} "

        f"| Records: {len(saved_data)}"

    )

if not report_path.is_file():

    raise FileNotFoundError(
        "Final text audit report is missing."
    )

if report_path.stat().st_size == 0:

    raise ValueError(
        "Final text audit report is empty."
    )

verified_output_count += 1

print("VERIFIED:", report_path.name)

print("\nOutput file verification: PASSED")


# ============================================================
# 27. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.7.4 AUDIT EXECUTION COMPLETED")

print("=" * 70)

print("\n--- DATASET INFORMATION ---")

print("Manifest records:", len(df))

print("Landmark classes:", len(actual_classes))

print("KEEP images:", keep_count)

print("RELABEL images:", relabel_count)

print("\n--- DATASET SPLIT DISTRIBUTION ---")

for split in EXPECTED_SPLITS:

    print(

        f"{split.title()} images:",

        int(split_counts[split])

    )

print("\n--- IMAGE INTEGRITY RESULTS ---")

print("Readable images:", len(readable_images))

print("Missing images:", len(missing_images))

print("Corrupted images:", len(corrupted_images))

print("Small images:", len(small_images))

print("Duplicate ID records:", len(duplicate_ids))

print("Duplicate path records:", len(duplicate_paths))

print("\n--- LABEL VALIDATION RESULTS ---")

print("Invalid decisions:", len(invalid_decisions))

print("Class label mismatches:", len(class_mismatches))

print("Invalid label changes:", len(invalid_label_changes))

print("Changed split assignments:", len(split_changes))

print("\n--- DUPLICATE AND LEAKAGE RESULTS ---")

print(

    "Exact file duplicate groups:",

    file_duplicate_groups

)

print(

    "Exact pixel duplicate groups:",

    pixel_duplicate_groups

)

print(

    "Cross-split duplicate image IDs:",

    leakage_image_count

)

print(

    "Conflicting label image IDs:",

    conflicting_image_count

)

print("\n--- FINAL AUDIT CHECKS ---")

print("Passed checks:", passed_checks)

print("Failed checks:", failed_checks)

print("Warning checks:", warning_checks)

print("Unchecked checks:", unchecked_checks)

print("\nReports generated:", verified_output_count)

print("Output file verification: PASSED")

print("\nFINAL AUDIT STATUS:")

print(final_status)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nOriginal image files remain unchanged.")

print("=" * 70)
