# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:43:00 2026

@author: Samsung
"""


# ============================================================
# STEP 4.8
# EUROPEAN AND NEGATIVE DATASET INTEGRITY AUDIT
# INCLUDING CROSS-DATASET DUPLICATION CHECKS
# ============================================================


from pathlib import Path
import hashlib
import os
import re
import warnings

import pandas as pd
import numpy as np

from PIL import Image, ImageOps
from tqdm import tqdm

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED_DIR = PROJECT_DIR / "processed_data"

ORIGINAL_MANIFEST = (
    PROCESSED_DIR
    / "preprocessing_manifest.csv"
)

LONDON_MANIFEST = (
    PROCESSED_DIR
    / "cleaned_dataset"
    / "final_london_dataset"
    / "01_final_london_manifest.csv"
)

OUTPUT_DIR = (
    PROCESSED_DIR
    / "remaining_dataset_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_COUNTS = {
    "london_landmarks": 1319,
    "europe_landmarks": 7833,
    "negatives_train": 3774,
    "negatives_unseen": 75
}

EXPECTED_TOTAL = sum(
    EXPECTED_COUNTS.values()
)

DATASET_ORDER = [
    "london_landmarks",
    "europe_landmarks",
    "negatives_train",
    "negatives_unseen"
]

SHOW_PLOTS = False

DPI = 300

sns.set_theme(style="whitegrid")

plt.rcParams["font.family"] = "DejaVu Sans"

print("=" * 70)
print("STEP 4.8 - REMAINING DATASET INTEGRITY AUDIT")
print("=" * 70)

print("\nProject directory:")
print(PROJECT_DIR)

print("\nOutput directory:")
print(OUTPUT_DIR)


# ============================================================
# 2. COLUMN NORMALISATION
# ============================================================

def normalise_column(value):

    value = str(value).strip().lower()

    value = value.replace("\ufeff", "")

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    return value.strip("_")


def normalise_text(value):

    return normalise_column(value)


# ============================================================
# 3. ROBUST CSV LOADING
# ============================================================

def read_manifest(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Manifest not found:\n{path}"
        )

    last_error = None

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "cp1252",
        "latin1"
    ]:

        try:

            data = pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
                sep=None,
                engine="python"
            )

            if data.empty:

                raise ValueError(
                    f"Empty manifest: {path}"
                )

            data.columns = [
                normalise_column(col)
                for col in data.columns
            ]

            if data.columns.duplicated().any():

                raise ValueError(
                    "Duplicate column names after "
                    "normalisation."
                )

            print("\nLoaded:", path.name)
            print("Records:", len(data))

            print("Available columns:")

            for col in data.columns:

                print(" -", col)

            return data

        except UnicodeError as error:

            last_error = error

    raise ValueError(
        f"Unable to decode manifest: {path}"
    ) from last_error


# ============================================================
# 4. AUTOMATIC COLUMN IDENTIFICATION
# ============================================================

COLUMN_ALIASES = {

    "dataset": [

        "dataset",
        "dataset_name",
        "dataset_group",
        "dataset_type",
        "dataset_folder",
        "data_source",
        "source_dataset",
        "source_group",
        "group",
        "collection",
        "source"

    ],

    "split": [

        "split",
        "dataset_split",
        "data_split",
        "split_name",
        "split_key",
        "original_split",
        "subset",
        "partition",
        "set",
        "set_type"

    ],

    "class": [

        "final_class",
        "class",
        "class_name",
        "class_label",
        "label",
        "label_name",
        "landmark",
        "landmark_name",
        "landmark_class",
        "category",
        "category_name",
        "target",
        "original_class"

    ],

    "path": [

        "resolved_path",
        "path",
        "image_path",
        "file_path",
        "filepath",
        "image_filepath",
        "full_path",
        "absolute_path",
        "relative_path",
        "relative_file_path",
        "image_file",
        "source_path",
        "original_path",
        "original_image_path",
        "verified_image_path",
        "processed_path",
        "processed_image_path",
        "file_location",
        "image_location",
        "image"

    ],

    "filename": [

        "filename",
        "file_name",
        "image_name",
        "image_filename",
        "name",
        "file"

    ]

}


def find_column(data, field):

    for candidate in COLUMN_ALIASES[field]:

        candidate = normalise_column(candidate)

        if candidate in data.columns:

            return candidate

    return None


# ============================================================
# 5. DATASET IDENTIFICATION
# ============================================================

DATASET_ALIASES = {

    "london_landmarks": [

        "london_landmarks",
        "london_landmark",
        "london",
        "london_dataset",
        "london_classification"

    ],

    "europe_landmarks": [

        "europe_landmarks",
        "european_landmarks",
        "europe_landmark",
        "europe",
        "european",
        "europe_dataset",
        "european_dataset",
        "europe_classification"

    ],

    "negatives_train": [

        "negatives_train",
        "negative_train",
        "negatives_training",
        "negative_training",
        "train_negatives",
        "training_negatives"

    ],

    "negatives_unseen": [

        "negatives_unseen",
        "negative_unseen",
        "unseen_negatives",
        "unseen_negative",
        "negative_test",
        "negatives_test"

    ]

}


def identify_dataset(value):

    value = normalise_text(value)

    for dataset, aliases in (
        DATASET_ALIASES.items()
    ):

        if value in aliases:

            return dataset

    return ""


def dataset_from_path(value):

    parts = re.split(
        r"[\\/]+",
        str(value)
    )

    for part in reversed(parts[:-1]):

        dataset = identify_dataset(part)

        if dataset:

            return dataset

    return ""


# ============================================================
# 6. SPLIT IDENTIFICATION
# ============================================================

SPLIT_ALIASES = {

    "train": "training",
    "training": "training",

    "val": "validation",
    "valid": "validation",
    "validation": "validation",

    "test": "testing",
    "testing": "testing",

    "unseen": "unseen"

}


def identify_split(value):

    return SPLIT_ALIASES.get(
        normalise_text(value),
        ""
    )


def split_from_path(value):

    parts = re.split(
        r"[\\/]+",
        str(value)
    )

    for part in reversed(parts[:-1]):

        split = identify_split(part)

        if split:

            return split

    return ""


# ============================================================
# 7. IMAGE PATH IDENTIFICATION
# ============================================================

IMAGE_EXTENSIONS = {

    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".gif",
    ".jfif",
    ".avif",
    ".heic"

}


def looks_like_image_path(value):

    value = str(value).strip()

    if not value:

        return False

    suffix = Path(value).suffix.lower()

    return suffix in IMAGE_EXTENSIONS


def detect_path_column(data):

    known_column = find_column(
        data,
        "path"
    )

    if known_column is not None:

        return known_column

    scores = {}

    for column in data.columns:

        sample = data[column].head(200)

        image_mask = sample.apply(
            looks_like_image_path
        )

        directory_mask = sample.str.contains(
            r"[\\/]",
            regex=True
        )

        score = (
            image_mask & directory_mask
        ).mean()

        scores[column] = score

    if scores:

        best_column = max(
            scores,
            key=scores.get
        )

        if scores[best_column] >= 0.8:

            return best_column

    return None


# ============================================================
# 8. RESOLVE WINDOWS FILE PATHS
# ============================================================

def resolve_image_path(value):

    value = str(value).strip()

    value = value.strip('"').strip("'")

    value = os.path.expandvars(value)

    if not value:

        raise ValueError(
            "Empty image path."
        )

    path = Path(value).expanduser()

    if path.is_absolute():

        return str(
            path.resolve()
        )

    candidates = [

        PROJECT_DIR / path,

        PROCESSED_DIR / path,

        PROJECT_DIR.parent / path

    ]

    existing = {

        str(candidate.resolve())

        for candidate in candidates

        if candidate.is_file()

    }

    if len(existing) > 1:

        raise ValueError(
            f"Ambiguous relative path: {value}"
        )

    if len(existing) == 1:

        return next(iter(existing))

    return str(
        candidates[0].resolve()
    )


# ============================================================
# 9. CLASS IDENTIFICATION FROM PATH
# ============================================================

def class_from_path(value):

    parts = re.split(
        r"[\\/]+",
        str(value)
    )

    if len(parts) < 2:

        return ""

    parent = parts[-2].strip()

    if identify_split(parent):

        return ""

    if identify_dataset(parent):

        return ""

    if normalise_text(parent) in {

        "images",
        "image",
        "data",
        "dataset",
        "raw_data"

    }:

        return ""

    return parent


# ============================================================
# 10. STANDARDISE MANIFEST STRUCTURE
# ============================================================

def standardise_manifest(
    data,
    manifest_name,
    forced_dataset=None
):

    data = data.copy()

    dataset_col = find_column(
        data,
        "dataset"
    )

    split_col = find_column(
        data,
        "split"
    )

    class_col = find_column(
        data,
        "class"
    )

    path_col = detect_path_column(data)

    filename_col = find_column(
        data,
        "filename"
    )

    print(
        f"\n--- COLUMN MAPPING: "
        f"{manifest_name} ---"
    )

    print("Dataset column:", dataset_col)
    print("Split column:", split_col)
    print("Class column:", class_col)
    print("Path column:", path_col)
    print("Filename column:", filename_col)

    if path_col is None:

        raise ValueError(

            f"Cannot identify an image path "
            f"column in {manifest_name}.\n"

            f"Available columns: "
            f"{data.columns.tolist()}\n"

            "A full or relative image path "
            "is required."

        )

    raw_paths = data[path_col].copy()

    # Support manifests where the path column
    # contains a directory and filename is separate.

    if filename_col is not None:

        for index in data.index:

            value = str(
                raw_paths.loc[index]
            ).strip()

            filename = str(
                data.loc[index, filename_col]
            ).strip()

            if (
                value
                and filename
                and not looks_like_image_path(value)
                and looks_like_image_path(filename)
            ):

                raw_paths.loc[index] = str(

                    Path(value) / filename

                )

    if raw_paths.str.strip().eq("").any():

        raise ValueError(
            f"Empty image paths in {manifest_name}."
        )

    # Save source values before standardising.

    data["source_manifest"] = manifest_name

    data["source_path"] = raw_paths

    data["source_dataset"] = (

        data[dataset_col].copy()

        if dataset_col is not None

        else ""

    )

    data["source_split"] = (

        data[split_col].copy()

        if split_col is not None

        else ""

    )

    data["source_class"] = (

        data[class_col].copy()

        if class_col is not None

        else ""

    )

    # Standardise dataset names.

    if forced_dataset is not None:

        data["dataset"] = forced_dataset

    else:

        dataset_values = []

        for _, row in data.iterrows():

            from_column = identify_dataset(
                row["source_dataset"]
            )

            from_path = dataset_from_path(
                row["source_path"]
            )

            if (
                from_column
                and from_path
                and from_column != from_path
            ):

                raise ValueError(

                    "Dataset identification conflict:\n"

                    f"{row['source_path']}\n"

                    f"Column: {from_column}\n"

                    f"Path: {from_path}"

                )

            dataset_values.append(

                from_column or from_path

            )

        data["dataset"] = dataset_values

    unknown = data[
        data["dataset"].eq("")
    ]

    if not unknown.empty:

        unknown_path = (

            OUTPUT_DIR
            / f"unidentified_{manifest_name}.csv"

        )

        unknown.to_csv(
            unknown_path,
            index=False,
            encoding="utf-8-sig"
        )

        raise ValueError(

            f"Cannot identify the dataset for "

            f"{len(unknown)} records.\n"

            f"Diagnostic report: {unknown_path}"

        )

    # Standardise splits and classes.

    split_values = []
    class_values = []

    for _, row in data.iterrows():

        dataset = row["dataset"]

        if dataset == "negatives_train":

            split = "training"

            label = "non_landmark"

        elif dataset == "negatives_unseen":

            split = "unseen"

            label = "non_landmark"

        else:

            split = identify_split(
                row["source_split"]
            )

            if not split:

                split = split_from_path(
                    row["source_path"]
                )

            label = str(
                row["source_class"]
            ).strip()

            if not label:

                label = class_from_path(
                    row["source_path"]
                )

        split_values.append(split)

        class_values.append(label)

    data["split"] = split_values

    data["class"] = class_values

    data["path"] = raw_paths

    data["resolved_path"] = (

        data["path"].apply(
            resolve_image_path
        )

    )

    invalid = data[

        data["split"].eq("")

        | data["class"].eq("")

    ]

    if not invalid.empty:

        diagnostic_path = (

            OUTPUT_DIR
            / f"invalid_{manifest_name}.csv"

        )

        invalid.to_csv(

            diagnostic_path,

            index=False,

            encoding="utf-8-sig"

        )

        raise ValueError(

            f"{len(invalid)} records have "

            "unidentified splits or classes.\n"

            f"Diagnostic report: {diagnostic_path}"

        )

    print(
        "Manifest standardisation: PASSED"
    )

    return data


# ============================================================
# 11. LOAD ORIGINAL AND FINAL LONDON MANIFESTS
# ============================================================

original_raw = read_manifest(
    ORIGINAL_MANIFEST
)

london_raw = read_manifest(
    LONDON_MANIFEST
)

original = standardise_manifest(

    original_raw,

    "original_manifest"

)

london = standardise_manifest(

    london_raw,

    "final_london_manifest",

    forced_dataset="london_landmarks"

)

if len(london) != EXPECTED_COUNTS[
    "london_landmarks"
]:

    raise ValueError(

        f"Expected 1319 final London images, "

        f"found {len(london)}.\n"

        "Verify Step 4.7.7."

    )


# ============================================================
# 12. COMBINE REQUIRED DATASETS
# ============================================================

remaining = original[

    original["dataset"].isin([

        "europe_landmarks",

        "negatives_train",

        "negatives_unseen"

    ])

].copy()

combined = pd.concat(

    [london, remaining],

    ignore_index=True,

    sort=False

).fillna("")

combined = combined.sort_values(

    [
        "dataset",
        "split",
        "resolved_path"
    ]

).reset_index(drop=True)

combined["audit_id"] = [

    f"AUDIT_{i:06d}"

    for i in range(
        1,
        len(combined) + 1
    )

]

print("\n--- COMBINED DATASET COUNTS ---")

actual_counts = (

    combined["dataset"]

    .value_counts()

    .reindex(
        DATASET_ORDER,
        fill_value=0
    )

)

print(actual_counts.to_string())

count_errors = []

for dataset, expected in (
    EXPECTED_COUNTS.items()
):

    actual = int(
        actual_counts.get(dataset, 0)
    )

    if actual != expected:

        count_errors.append(

            f"{dataset}: expected {expected}, "

            f"found {actual}"

        )

if count_errors:

    raise ValueError(

        "Dataset count mismatch:\n"

        + "\n".join(count_errors)

        + "\nCheck the input manifests."

    )

if len(combined) != EXPECTED_TOTAL:

    raise ValueError(
        "Combined dataset count mismatch."
    )

print("\nTotal images:", len(combined))

print("Dataset count validation: PASSED")

combined.to_csv(

    OUTPUT_DIR
    / "00_standardised_input_manifest.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 13. HASHING FUNCTIONS
# ============================================================

def calculate_file_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(

            lambda: file.read(1024 * 1024),

            b""

        ):

            sha.update(block)

    return sha.hexdigest()


def calculate_pixel_hash(image):

    sha = hashlib.sha256()

    sha.update(

        str(image.size).encode("utf-8")

    )

    sha.update(

        image.mode.encode("utf-8")

    )

    sha.update(image.tobytes())

    return sha.hexdigest()


# ============================================================
# 14. AUDIT ALL IMAGE FILES
# ============================================================

audit_records = []

print("\n--- STARTING IMAGE INTEGRITY AUDIT ---")

for _, row in tqdm(

    combined.iterrows(),

    total=len(combined),

    desc="Auditing images",

    unit="image"

):

    path = Path(
        row["resolved_path"]
    )

    record = {

        "audit_id": row["audit_id"],

        "file_exists": path.is_file(),

        "readable": False,

        "width": 0,

        "height": 0,

        "image_format": "",

        "image_mode": "",

        "file_size_bytes": 0,

        "sha256": "",

        "pixel_sha256": "",

        "brightness": np.nan,

        "contrast": np.nan,

        "audit_status": "FAILED",

        "error": ""

    }

    try:

        if not path.is_file():

            raise FileNotFoundError(path)

        record["file_size_bytes"] = (

            path.stat().st_size

        )

        record["sha256"] = (

            calculate_file_hash(path)

        )

        with warnings.catch_warnings():

            warnings.simplefilter(

                "error",

                Image.DecompressionBombWarning

            )

            with Image.open(path) as image:

                image.verify()

            with Image.open(path) as image:

                record["image_format"] = (

                    image.format or ""

                )

                record["image_mode"] = (

                    image.mode

                )

                rgb = ImageOps.exif_transpose(

                    image

                ).convert("RGB")

                rgb.load()

                record["width"] = rgb.width

                record["height"] = rgb.height

                record["pixel_sha256"] = (

                    calculate_pixel_hash(rgb)

                )

                grayscale = rgb.convert("L")

                grayscale.thumbnail(

                    (256, 256),

                    Image.Resampling.LANCZOS

                )

                pixels = np.asarray(

                    grayscale,

                    dtype=np.float32

                )

                record["brightness"] = round(

                    float(pixels.mean()),

                    4

                )

                record["contrast"] = round(

                    float(pixels.std()),

                    4

                )

        record["readable"] = True

        record["audit_status"] = "PASSED"

    except Exception as error:

        record["error"] = (

            f"{type(error).__name__}: {error}"

        )

    audit_records.append(record)


# ============================================================
# 15. MERGE AUDIT RESULTS
# ============================================================

audit_results = pd.DataFrame(
    audit_records
)

# Remove old metadata columns that would
# conflict with the newly calculated values.

overlapping_columns = [

    col

    for col in audit_results.columns

    if col in combined.columns

    and col != "audit_id"

]

combined_for_merge = combined.rename(

    columns={

        col: f"previous_{col}"

        for col in overlapping_columns

    }

)

audit = combined_for_merge.merge(

    audit_results,

    on="audit_id",

    how="left",

    validate="one_to_one"

)

if len(audit) != len(combined):

    raise ValueError(
        "Audit record count mismatch."
    )

valid = audit[

    audit["audit_status"].eq("PASSED")

].copy()

failed = audit[

    audit["audit_status"].ne("PASSED")

].copy()

if len(valid) + len(failed) != len(audit):

    raise ValueError(
        "Integrity counts do not reconcile."
    )

print("\n--- IMAGE INTEGRITY RESULTS ---")

print("Total audited images:", len(audit))

print("Readable images:", len(valid))

print("Failed images:", len(failed))

print(

    "Missing files:",

    int((~audit["file_exists"]).sum())

)

if valid.empty:

    audit.to_csv(

        OUTPUT_DIR
        / "01_complete_dataset_audit.csv",

        index=False,

        encoding="utf-8-sig"

    )

    raise ValueError(

        "No readable images found. "

        "Check the manifest paths."

    )


# ============================================================
# 16. EXACT DUPLICATE DETECTION
# ============================================================

print("\n--- EXACT DUPLICATE DETECTION ---")

parent = {

    image_id: image_id

    for image_id in valid["audit_id"]

}


def find_root(image_id):

    while parent[image_id] != image_id:

        parent[image_id] = parent[
            parent[image_id]
        ]

        image_id = parent[image_id]

    return image_id


def union_images(a, b):

    root_a = find_root(a)

    root_b = find_root(b)

    if root_a != root_b:

        parent[root_b] = root_a


valid["normalised_path"] = (

    valid["resolved_path"]

    .apply(os.path.normcase)

)

for column in [

    "sha256",

    "pixel_sha256",

    "normalised_path"

]:

    if valid[column].eq("").any():

        raise ValueError(

            f"Missing duplicate-check "

            f"values in {column}."

        )

    for _, group in valid.groupby(
        column
    ):

        ids = group["audit_id"].tolist()

        if len(ids) > 1:

            for image_id in ids[1:]:

                union_images(

                    ids[0],

                    image_id

                )

valid["duplicate_root"] = (

    valid["audit_id"].apply(find_root)

)


# ============================================================
# 17. CREATE EXACT DUPLICATE GROUPS
# ============================================================

duplicate_records = []

group_number = 0

for _, group in valid.groupby(

    "duplicate_root"

):

    if len(group) < 2:

        continue

    group_number += 1

    group_id = (

        f"DUP_{group_number:05d}"

    )

    cross_dataset = (

        group["dataset"].nunique() > 1

    )

    cross_split = (

        group["split"].nunique() > 1

    )

    cross_class = (

        group["class"]

        .apply(normalise_text)

        .nunique() > 1

    )

    if cross_class:

        priority = "CRITICAL"

    elif cross_split or cross_dataset:

        priority = "HIGH"

    else:

        priority = "NORMAL"

    for _, row in group.iterrows():

        duplicate_records.append({

            "duplicate_group": group_id,

            "audit_id": row["audit_id"],

            "dataset": row["dataset"],

            "split": row["split"],

            "class": row["class"],

            "resolved_path":
                row["resolved_path"],

            "sha256": row["sha256"],

            "pixel_sha256":
                row["pixel_sha256"],

            "width": row["width"],

            "height": row["height"],

            "group_size": len(group),

            "cross_dataset": cross_dataset,

            "cross_split": cross_split,

            "cross_class": cross_class,

            "review_priority": priority

        })

duplicate_columns = [

    "duplicate_group",

    "audit_id",

    "dataset",

    "split",

    "class",

    "resolved_path",

    "sha256",

    "pixel_sha256",

    "width",

    "height",

    "group_size",

    "cross_dataset",

    "cross_split",

    "cross_class",

    "review_priority"

]

duplicates = pd.DataFrame(

    duplicate_records,

    columns=duplicate_columns

)

cross_split_duplicates = duplicates[

    duplicates["cross_split"].eq(True)

].copy()

cross_dataset_duplicates = duplicates[

    duplicates["cross_dataset"].eq(True)

].copy()

cross_class_duplicates = duplicates[

    duplicates["cross_class"].eq(True)

].copy()

print("Exact duplicate groups:", group_number)

print("Images in duplicate groups:", len(duplicates))

print(

    "Cross-split duplicate groups:",

    cross_split_duplicates[
        "duplicate_group"
    ].nunique()

)

print(

    "Cross-dataset duplicate groups:",

    cross_dataset_duplicates[
        "duplicate_group"
    ].nunique()

)

print(

    "Cross-class duplicate groups:",

    cross_class_duplicates[
        "duplicate_group"
    ].nunique()

)


# ============================================================
# 18. CREATE DUPLICATE REVIEW TEMPLATE
# ============================================================

duplicate_review = duplicates.copy()

duplicate_review["review_decision"] = ""

duplicate_review["review_reason"] = ""

# Allowed review decisions:
#
# KEEP
# EXCLUDE
#
# No duplicate images are automatically
# excluded by this script.


# ============================================================
# 19. IMAGE QUALITY FLAGS
# ============================================================

quality_flags = valid[

    (valid["width"] < 64)

    | (valid["height"] < 64)

    | (valid["brightness"] < 10)

    | (valid["brightness"] > 245)

    | (valid["contrast"] < 5)

].copy()


def get_quality_reason(row):

    reasons = []

    if (
        row["width"] < 64
        or row["height"] < 64
    ):

        reasons.append("LOW_RESOLUTION")

    if row["brightness"] < 10:

        reasons.append("VERY_DARK")

    if row["brightness"] > 245:

        reasons.append("VERY_BRIGHT")

    if row["contrast"] < 5:

        reasons.append("LOW_CONTRAST")

    return "; ".join(reasons)


quality_flags["quality_flag_reason"] = [

    get_quality_reason(row)

    for _, row in quality_flags.iterrows()

]

print("\nQuality-flagged images:", len(quality_flags))

# Quality flags are diagnostic.
# Nighttime images must not be removed
# simply because they are dark.


# ============================================================
# 20. DATASET SUMMARY
# ============================================================

dataset_summary = audit.groupby(

    "dataset"

).agg(

    total_images=("audit_id", "count"),

    readable_images=("readable", "sum")

).reindex(

    DATASET_ORDER,

    fill_value=0

).reset_index()

dataset_summary["failed_images"] = (

    dataset_summary["total_images"]

    - dataset_summary["readable_images"]

)

dataset_summary["readable_percentage"] = (

    dataset_summary["readable_images"]

    / dataset_summary["total_images"]

    * 100

).round(2)

print("\n--- DATASET SUMMARY ---")

print(

    dataset_summary.to_string(

        index=False

    )

)


# ============================================================
# 21. IMAGE QUALITY SUMMARY
# ============================================================

quality_summary = valid.groupby(

    "dataset"

).agg(

    image_count=("audit_id", "count"),

    mean_width=("width", "mean"),

    mean_height=("height", "mean"),

    mean_brightness=("brightness", "mean"),

    brightness_std=("brightness", "std"),

    min_brightness=("brightness", "min"),

    max_brightness=("brightness", "max"),

    mean_contrast=("contrast", "mean")

).round(2).reset_index()

print("\n--- IMAGE QUALITY SUMMARY ---")

print(

    quality_summary.to_string(

        index=False

    )

)


# ============================================================
# 22. CLASS AND SPLIT DISTRIBUTION
# ============================================================

class_split_summary = (

    valid.groupby([

        "dataset",

        "class",

        "split"

    ])

    .size()

    .reset_index(

        name="image_count"

    )

)

if class_split_summary[
    "image_count"
].sum() != len(valid):

    raise ValueError(

        "Class and split distribution "

        "does not reconcile."

    )

class_coverage = []

for dataset in [

    "london_landmarks",

    "europe_landmarks"

]:

    dataset_rows = valid[

        valid["dataset"].eq(dataset)

    ]

    all_classes = set(

        combined.loc[

            combined["dataset"].eq(dataset),

            "class"

        ].apply(normalise_text)

    )

    for split in [

        "training",

        "validation",

        "testing"

    ]:

        present_classes = set(

            dataset_rows.loc[

                dataset_rows["split"].eq(split),

                "class"

            ].apply(normalise_text)

        )

        missing_classes = sorted(

            all_classes - present_classes

        )

        class_coverage.append({

            "dataset": dataset,

            "split": split,

            "expected_classes": len(all_classes),

            "present_classes":
                len(present_classes),

            "missing_classes":
                "; ".join(missing_classes),

            "coverage_status": (

                "PASSED"

                if not missing_classes

                else "REVIEW_REQUIRED"

            )

        })

class_coverage = pd.DataFrame(
    class_coverage
)

print("\n--- CLASS COVERAGE ---")

print(

    class_coverage.to_string(

        index=False

    )

)


# ============================================================
# 23. OVERALL AUDIT SUMMARY
# ============================================================

overall_summary = pd.DataFrame({

    "metric": [

        "Expected images",

        "Total images audited",

        "Readable images",

        "Failed images",

        "Missing files",

        "Exact duplicate groups",

        "Images in duplicate groups",

        "Cross-split duplicate groups",

        "Cross-dataset duplicate groups",

        "Cross-class duplicate groups",

        "Quality-flagged images",

        "Class coverage warnings"

    ],

    "value": [

        EXPECTED_TOTAL,

        len(audit),

        len(valid),

        len(failed),

        int((~audit["file_exists"]).sum()),

        group_number,

        len(duplicates),

        cross_split_duplicates[
            "duplicate_group"
        ].nunique(),

        cross_dataset_duplicates[
            "duplicate_group"
        ].nunique(),

        cross_class_duplicates[
            "duplicate_group"
        ].nunique(),

        len(quality_flags),

        int(

            class_coverage[
                "coverage_status"
            ].ne("PASSED").sum()

        )

    ]

})

print("\n--- OVERALL AUDIT SUMMARY ---")

print(

    overall_summary.to_string(

        index=False

    )

)


# ============================================================
# 24. SAVE CSV REPORTS
# ============================================================

output_tables = {

    "01_complete_dataset_audit.csv":
        audit,

    "02_readable_images_manifest.csv":
        valid,

    "03_failed_images.csv":
        failed,

    "04_exact_duplicate_groups.csv":
        duplicates,

    "05_cross_split_duplicates.csv":
        cross_split_duplicates,

    "06_cross_dataset_duplicates.csv":
        cross_dataset_duplicates,

    "07_cross_class_duplicates.csv":
        cross_class_duplicates,

    "08_duplicate_review_template.csv":
        duplicate_review,

    "09_image_quality_flags.csv":
        quality_flags,

    "10_dataset_summary.csv":
        dataset_summary,

    "11_image_quality_summary.csv":
        quality_summary,

    "12_class_split_distribution.csv":
        class_split_summary,

    "13_overall_audit_summary.csv":
        overall_summary,

    "19_class_coverage_report.csv":
        class_coverage

}

print("\n--- SAVING CSV REPORTS ---")

for filename, data in output_tables.items():

    output_path = OUTPUT_DIR / filename

    # Preserve an existing review template
    # if its image identities and groups match.

    if (

        filename == "08_duplicate_review_template.csv"

        and output_path.exists()

    ):

        existing = pd.read_csv(

            output_path,

            dtype=str,

            keep_default_na=False,

            encoding="utf-8-sig"

        )

        identity_columns = [

            "duplicate_group",

            "audit_id",

            "resolved_path",

            "sha256",

            "pixel_sha256"

        ]

        same_review = (

            all(

                col in existing.columns

                for col in identity_columns

            )

            and len(existing) == len(data)

        )

        if same_review:

            old_identity = existing[

                identity_columns

            ].sort_values(

                "audit_id"

            ).reset_index(drop=True)

            new_identity = data[

                identity_columns

            ].astype(str).sort_values(

                "audit_id"

            ).reset_index(drop=True)

            same_review = old_identity.equals(

                new_identity

            )

        if same_review:

            print("PRESERVED:", filename)

            continue

        # Archive an outdated template.

        backup_number = 1

        while True:

            backup_path = OUTPUT_DIR / (

                f"08_duplicate_review_backup_"

                f"{backup_number:03d}.csv"

            )

            if not backup_path.exists():

                break

            backup_number += 1

        output_path.rename(backup_path)

        print(

            "Previous review archived:",

            backup_path.name

        )

    data.to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig"

    )

    print(

        f"SAVED: {filename} | "

        f"Records: {len(data)}"

    )


# ============================================================
# 25. VISUALISATION HELPER
# ============================================================

DATASET_LABELS = {

    "london_landmarks":
        "London Landmarks",

    "europe_landmarks":
        "European Landmarks",

    "negatives_train":
        "Negative Training",

    "negatives_unseen":
        "Negative Unseen"

}


def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / filename,

        dpi=DPI,

        bbox_inches="tight",

        facecolor="white"

    )

    if SHOW_PLOTS:

        plt.show()

    plt.close(fig)

    print("SAVED:", filename)


# ============================================================
# 26. DATASET DISTRIBUTION GRAPH
# ============================================================

plot_data = dataset_summary.copy()

plot_data["dataset_label"] = (

    plot_data["dataset"].map(

        DATASET_LABELS

    )

)

fig, ax = plt.subplots(

    figsize=(11, 6)

)

bars = ax.bar(

    plot_data["dataset_label"],

    plot_data["total_images"],

    color=[

        "#2563EB",

        "#64748B",

        "#2E8B57",

        "#D97706"

    ]

)

ax.bar_label(

    bars,

    padding=5,

    fmt="%d"

)

ax.set_title(

    "Dataset Distribution After London Cleaning",

    fontsize=15,

    fontweight="bold"

)

ax.set_xlabel("Dataset")

ax.set_ylabel("Number of Images")

ax.set_ylim(

    0,

    plot_data["total_images"].max() * 1.15

)

ax.tick_params(

    axis="x",

    rotation=15

)

save_plot(

    fig,

    "14_dataset_distribution.png"

)


# ============================================================
# 27. BRIGHTNESS DISTRIBUTION GRAPH
# ============================================================

plot_valid = valid.copy()

plot_valid["dataset_label"] = (

    plot_valid["dataset"].map(

        DATASET_LABELS

    )

)

fig, ax = plt.subplots(

    figsize=(11, 6)

)

sns.boxplot(

    data=plot_valid,

    x="dataset_label",

    y="brightness",

    order=[

        DATASET_LABELS[dataset]

        for dataset in DATASET_ORDER

    ],

    color="#60A5FA",

    ax=ax

)

ax.set_title(

    "Image Brightness Distribution by Dataset",

    fontsize=15,

    fontweight="bold"

)

ax.set_xlabel("Dataset")

ax.set_ylabel("Mean Grayscale Intensity")

ax.set_ylim(0, 255)

ax.tick_params(

    axis="x",

    rotation=15

)

save_plot(

    fig,

    "15_brightness_distribution.png"

)


# ============================================================
# 28. IMAGE RESOLUTION DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(

    figsize=(10, 7)

)

sns.scatterplot(

    data=plot_valid,

    x="width",

    y="height",

    hue="dataset_label",

    alpha=0.45,

    s=20,

    ax=ax

)

ax.set_title(

    "Image Resolution Distribution",

    fontsize=15,

    fontweight="bold"

)

ax.set_xlabel("Image Width (pixels)")

ax.set_ylabel("Image Height (pixels)")

ax.legend(title="Dataset")

save_plot(

    fig,

    "16_image_resolution_distribution.png"

)


# ============================================================
# 29. DUPLICATE GROUP SUMMARY GRAPH
# ============================================================

duplicate_categories = [

    "All Groups",

    "Cross-Split",

    "Cross-Dataset",

    "Cross-Class"

]

duplicate_counts = [

    group_number,

    cross_split_duplicates[
        "duplicate_group"
    ].nunique(),

    cross_dataset_duplicates[
        "duplicate_group"
    ].nunique(),

    cross_class_duplicates[
        "duplicate_group"
    ].nunique()

]

fig, ax = plt.subplots(

    figsize=(10, 6)

)

bars = ax.bar(

    duplicate_categories,

    duplicate_counts,

    color=[

        "#64748B",

        "#D97706",

        "#2563EB",

        "#C94C4C"

    ]

)

ax.bar_label(

    bars,

    padding=5,

    fmt="%d"

)

ax.set_title(

    "Exact Duplicate Group Summary",

    fontsize=15,

    fontweight="bold"

)

ax.set_xlabel("Duplicate Category")

ax.set_ylabel("Number of Groups")

ax.set_ylim(

    0,

    max(1, max(duplicate_counts) * 1.2)

)

save_plot(

    fig,

    "17_duplicate_group_summary.png"

)


# ============================================================
# 30. ADDITIONAL IMAGE INTEGRITY GRAPH
# ============================================================

fig, ax = plt.subplots(

    figsize=(11, 6)

)

positions = np.arange(

    len(dataset_summary)

)

bar_width = 0.35

bars1 = ax.bar(

    positions - bar_width / 2,

    dataset_summary["readable_images"],

    width=bar_width,

    label="Readable",

    color="#2E8B57"

)

bars2 = ax.bar(

    positions + bar_width / 2,

    dataset_summary["failed_images"],

    width=bar_width,

    label="Failed",

    color="#C94C4C"

)

ax.bar_label(

    bars1,

    padding=3,

    fmt="%d"

)

ax.bar_label(

    bars2,

    padding=3,

    fmt="%d"

)

ax.set_xticks(positions)

ax.set_xticklabels(

    plot_data["dataset_label"],

    rotation=15

)

ax.set_title(

    "Image Integrity Audit Results",

    fontsize=15,

    fontweight="bold"

)

ax.set_ylabel("Number of Images")

ax.legend()

save_plot(

    fig,

    "20_image_integrity_results.png"

)


# ============================================================
# 31. DETERMINE AUDIT REVIEW STATUS
# ============================================================

coverage_warnings = int(

    class_coverage[
        "coverage_status"
    ].ne("PASSED").sum()

)

review_required = (

    len(failed) > 0

    or group_number > 0

    or len(quality_flags) > 0

    or coverage_warnings > 0

)

if review_required:

    review_status = "REVIEW_REQUIRED"

else:

    review_status = "NO_EXACT_ISSUES_DETECTED"

# Even when no exact issues are detected,
# perceptual near-duplicate checks may
# still be required.


# ============================================================
# 32. SAVE FINAL TEXT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "18_dataset_audit_report.txt"

)

report_lines = [

    "=" * 70,

    "STEP 4.8 - DATASET INTEGRITY AUDIT",

    "=" * 70,

    "",

    "OVERALL AUDIT SUMMARY",

    overall_summary.to_string(index=False),

    "",

    "DATASET SUMMARY",

    dataset_summary.to_string(index=False),

    "",

    "IMAGE QUALITY SUMMARY",

    quality_summary.to_string(index=False),

    "",

    "CLASS COVERAGE",

    class_coverage.to_string(index=False),

    "",

    "AUDIT REVIEW STATUS",

    review_status,

    "",

    "METHODOLOGY",

    "Manifest column names were normalised.",

    "Alternative column names were detected.",

    "Missing dataset and split information was",

    "inferred from recognised folder names.",

    "Final cleaned London manifest was used.",

    "Images were opened and decoded using Pillow.",

    "SHA-256 file hashes were calculated.",

    "Decoded RGB pixel hashes were calculated.",

    "Cross-split and cross-dataset duplicates",

    "were identified for manual review.",

    "",

    "LIMITATIONS",

    "Exact hashing does not detect every resized",

    "cropped or recompressed near-duplicate.",

    "Quality flags are diagnostic only.",

    "Dark images may be valid nighttime images.",

    "European landmark labels were not manually",

    "verified during this integrity audit.",

    "No automatic duplicate exclusions were made.",

    "No original image files were modified.",

    "",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)

print("\nSAVED:", report_path.name)


# ============================================================
# 33. VERIFY GENERATED CSV REPORTS
# ============================================================

verified_csv_files = 0

for filename, original_data in (
    output_tables.items()
):

    path = OUTPUT_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(path)

    saved = pd.read_csv(

        path,

        dtype=str,

        keep_default_na=False,

        encoding="utf-8-sig"

    )

    if len(saved) != len(original_data):

        raise ValueError(

            f"Saved row count mismatch: "

            f"{filename}"

        )

    verified_csv_files += 1

    print("VERIFIED:", filename)

standardised_path = (

    OUTPUT_DIR

    / "00_standardised_input_manifest.csv"

)

standardised_saved = pd.read_csv(

    standardised_path,

    dtype=str,

    keep_default_na=False,

    encoding="utf-8-sig"

)

if len(standardised_saved) != len(combined):

    raise ValueError(

        "Standardised manifest count mismatch."

    )

verified_csv_files += 1


# ============================================================
# 34. VERIFY GENERATED VISUALISATIONS
# ============================================================

expected_graphs = [

    "14_dataset_distribution.png",

    "15_brightness_distribution.png",

    "16_image_resolution_distribution.png",

    "17_duplicate_group_summary.png",

    "20_image_integrity_results.png"

]

verified_graphs = 0

for filename in expected_graphs:

    path = OUTPUT_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image.verify()

    verified_graphs += 1

    print("VERIFIED:", filename)

if not report_path.is_file():

    raise FileNotFoundError(report_path)

if report_path.stat().st_size == 0:

    raise ValueError(

        "Audit text report is empty."

    )


# ============================================================
# 35. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.8 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- DATASET COUNTS ---")

for dataset in DATASET_ORDER:

    print(

        f"{dataset}: "

        f"{actual_counts[dataset]}"

    )

print("\nTotal images audited:", len(audit))

print("Readable images:", len(valid))

print("Failed images:", len(failed))

print(

    "Missing files:",

    int((~audit["file_exists"]).sum())

)

print("\n--- DUPLICATE AUDIT ---")

print(

    "Exact duplicate groups:",

    group_number

)

print(

    "Images in duplicate groups:",

    len(duplicates)

)

print(

    "Cross-split duplicate groups:",

    cross_split_duplicates[
        "duplicate_group"
    ].nunique()

)

print(

    "Cross-dataset duplicate groups:",

    cross_dataset_duplicates[
        "duplicate_group"
    ].nunique()

)

print(

    "Cross-class duplicate groups:",

    cross_class_duplicates[
        "duplicate_group"
    ].nunique()

)

print("\n--- QUALITY AUDIT ---")

print(

    "Quality-flagged images:",

    len(quality_flags)

)

print(

    "Class coverage warnings:",

    coverage_warnings

)

print("\n--- GENERATED OUTPUTS ---")

print("CSV reports:", verified_csv_files)

print("Visualisations:", verified_graphs)

print("Text reports: 1")

print(

    "Total verified output files:",

    verified_csv_files

    + verified_graphs

    + 1

)

print("Graph resolution:", DPI, "DPI")

print("Output verification: PASSED")

print("\n--- AUDIT REVIEW STATUS ---")

print(review_status)

if review_required:

    print(

        "\nReview flagged records before "

        "final model-ready preparation."

    )

print(

    "\nExact hashing alone does not establish "

    "complete near-duplicate isolation."

)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nNo original images were deleted.")

print("No original images were modified.")

print("=" * 70)
