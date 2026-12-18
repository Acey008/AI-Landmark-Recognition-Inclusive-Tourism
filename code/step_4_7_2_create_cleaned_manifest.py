# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 17:01:59 2026

@author: Samsung
"""


# -*- coding: utf-8 -*-
"""
STEP 4.7.2 - CREATE CLEANED LONDON MANIFEST

Purpose:
    1. Load the original preprocessing manifest.
    2. Load the final London review decisions.
    3. Load the verified image mapping.
    4. Match images using verified image paths.
    5. Apply KEEP, REMOVE and RELABEL decisions.
    6. Preserve the original dataset splits.
    7. Create cleaned and excluded manifests.
    8. Generate class and split statistics.

Original images and input CSV files are not modified.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import pandas as pd
import os
import re


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED_DIR = PROJECT_DIR / "processed_data"

LABEL_CLEANING_DIR = PROCESSED_DIR / "label_cleaning"

FINAL_REVIEW_DIR = LABEL_CLEANING_DIR / "final_review"

ORIGINAL_MANIFEST = (
    PROCESSED_DIR / "preprocessing_manifest.csv"
)

FINAL_REVIEW_FILE = (
    FINAL_REVIEW_DIR / "final_london_review_decisions.csv"
)

VERIFIED_MAPPING_FILE = (
    LABEL_CLEANING_DIR / "verified_image_mapping.csv"
)

OUTPUT_DIR = PROCESSED_DIR / "cleaned_dataset"

EXPECTED_LONDON_COUNT = 1764
EXPECTED_ACCEPTED_COUNT = 1335
EXPECTED_EXCLUDED_COUNT = 429


# ============================================================
# 3. START MESSAGE AND INPUT FILE VALIDATION
# ============================================================

print("=" * 70)
print("STEP 4.7.2 - CREATE CLEANED LONDON MANIFEST")
print("=" * 70)

print("\nOriginal manifest:", ORIGINAL_MANIFEST)
print("Final review:", FINAL_REVIEW_FILE)
print("Verified mapping:", VERIFIED_MAPPING_FILE)

required_files = [
    ORIGINAL_MANIFEST,
    FINAL_REVIEW_FILE,
    VERIFIED_MAPPING_FILE
]

for file_path in required_files:

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )

print("\nInput file validation: PASSED")


# ============================================================
# 4. LOAD INPUT CSV FILES
# ============================================================

manifest = pd.read_csv(
    ORIGINAL_MANIFEST,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

review = pd.read_csv(
    FINAL_REVIEW_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

mapping = pd.read_csv(
    VERIFIED_MAPPING_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

print("\n--- INPUT RECORD COUNTS ---")

print("Original manifest records:", len(manifest))
print("Final review records:", len(review))
print("Verified mapping records:", len(mapping))


# ============================================================
# 5. NORMALISE COLUMN NAMES
# ============================================================

def normalise_columns(df):

    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names detected."
        )

    return df


manifest = normalise_columns(manifest)
review = normalise_columns(review)
mapping = normalise_columns(mapping)

print("\nManifest columns:", manifest.columns.tolist())
print("\nReview columns:", review.columns.tolist())
print("\nMapping columns:", mapping.columns.tolist())


# ============================================================
# 6. IDENTIFY REQUIRED COLUMNS
# ============================================================

def identify_column(df, candidates, description):

    for candidate in candidates:

        if candidate in df.columns:

            return candidate

    raise ValueError(
        f"Cannot identify {description}.\n"
        f"Available columns: {df.columns.tolist()}"
    )


# Original manifest columns

dataset_col = identify_column(
    manifest,
    ["dataset", "dataset_name", "dataset_group"],
    "manifest dataset column"
)

split_col = identify_column(
    manifest,
    ["split", "dataset_split", "subset"],
    "manifest split column"
)

class_col = identify_column(
    manifest,
    ["class", "class_name", "label", "landmark"],
    "manifest class column"
)

manifest_path_col = identify_column(
    manifest,
    [
        "path",
        "image_path",
        "file_path",
        "filepath",
        "full_path",
        "absolute_path"
    ],
    "manifest image path column"
)


# Verified mapping path column
# IMPORTANT CORRECTION:
# verified_image_path is now explicitly recognised.

mapping_path_col = identify_column(
    mapping,
    [
        "verified_image_path",
        "path",
        "image_path",
        "file_path",
        "filepath",
        "full_path",
        "original_path"
    ],
    "verified mapping path column"
)


# Review columns

review_decision_col = identify_column(
    review,
    ["final_decision", "decision"],
    "final review decision column"
)

review_class_col = identify_column(
    review,
    [
        "final_class",
        "suggested_class",
        "corrected_class",
        "new_class"
    ],
    "final review class column"
)

review_reason_col = identify_column(
    review,
    [
        "final_reason",
        "final_notes",
        "reason",
        "notes"
    ],
    "final review reason column"
)

for name, df in [
    ("Final review", review),
    ("Verified mapping", mapping)
]:

    if "image_id" not in df.columns:

        raise ValueError(
            f"{name} does not contain image_id."
        )

    if "original_class" not in df.columns:

        raise ValueError(
            f"{name} does not contain original_class."
        )

print("\n--- IDENTIFIED COLUMNS ---")

print("Dataset column:", dataset_col)
print("Split column:", split_col)
print("Class column:", class_col)
print("Manifest path column:", manifest_path_col)
print("Verified mapping path column:", mapping_path_col)
print("Review decision column:", review_decision_col)
print("Review final class column:", review_class_col)
print("Review reason column:", review_reason_col)

print("\nColumn identification: PASSED")


# ============================================================
# 7. NORMALISATION FUNCTIONS
# ============================================================

def normalise_label(value):

    value = str(value).strip().lower()

    value = value.replace("'", "")
    value = value.replace("’", "")

    value = re.sub(r"[^a-z0-9]+", "_", value)

    return value.strip("_")


def normalise_image_id(value):

    value = str(value).strip()

    if re.fullmatch(r"\d+(\.0+)?", value):

        value = str(int(value.split(".")[0]))

        return value.zfill(4)

    return value


def normalise_path(value):

    value = str(value).strip().strip('"')

    if not value:

        return ""

    value = value.replace("\\", os.sep)
    value = value.replace("/", os.sep)

    path = Path(value)

    if not path.is_absolute():

        path = PROJECT_DIR / path

    return os.path.normcase(
        os.path.normpath(
            str(path.resolve())
        )
    )


# ============================================================
# 8. EXTRACT LONDON LANDMARK RECORDS
# ============================================================

london = manifest[
    manifest[dataset_col].apply(normalise_label)
    == "london_landmarks"
].copy()

print("\n--- LONDON MANIFEST ---")

print("London records:", len(london))

if len(london) != EXPECTED_LONDON_COUNT:

    raise ValueError(
        f"Expected {EXPECTED_LONDON_COUNT} London records, "
        f"but found {len(london)}."
    )

if len(review) != EXPECTED_LONDON_COUNT:

    raise ValueError(
        "Final review record count is incorrect."
    )

if len(mapping) != EXPECTED_LONDON_COUNT:

    raise ValueError(
        "Verified mapping record count is incorrect."
    )

print("London record count validation: PASSED")


# ============================================================
# 9. PREPARE IMAGE IDS AND PATH KEYS
# ============================================================

review["image_id"] = (
    review["image_id"]
    .apply(normalise_image_id)
)

mapping["image_id"] = (
    mapping["image_id"]
    .apply(normalise_image_id)
)

london["path_key"] = (
    london[manifest_path_col]
    .apply(normalise_path)
)

mapping["path_key"] = (
    mapping[mapping_path_col]
    .apply(normalise_path)
)

for name, df in [
    ("Final review", review),
    ("Verified mapping", mapping)
]:

    if df["image_id"].eq("").any():

        raise ValueError(
            f"Empty image IDs detected in {name}."
        )

    if df["image_id"].duplicated().any():

        duplicates = df.loc[
            df["image_id"].duplicated(keep=False),
            "image_id"
        ]

        raise ValueError(
            f"Duplicate IDs in {name}:\n"
            f"{duplicates.tolist()}"
        )

for name, df in [
    ("London manifest", london),
    ("Verified mapping", mapping)
]:

    if df["path_key"].eq("").any():

        raise ValueError(
            f"Empty image paths detected in {name}."
        )

    if df["path_key"].duplicated().any():

        raise ValueError(
            f"Duplicate image paths detected in {name}."
        )

if set(review["image_id"]) != set(mapping["image_id"]):

    raise ValueError(
        "Final review IDs and verified mapping IDs do not match."
    )

print("\nImage ID validation: PASSED")
print("Image path uniqueness validation: PASSED")


# ============================================================
# 10. MATCH VERIFIED MAPPING WITH ORIGINAL MANIFEST
# ============================================================

mapping_small = mapping[
    [
        "image_id",
        "path_key",
        "original_class"
    ]
].copy()

mapping_small = mapping_small.rename(
    columns={
        "image_id": "review_image_id",
        "original_class": "mapping_original_class"
    }
)

# Preserve the original manifest columns.
original_columns = [
    col for col in london.columns
    if col != "path_key"
]

merged = london.merge(
    mapping_small,
    on="path_key",
    how="left",
    validate="one_to_one",
    indicator="mapping_match"
)

unmatched = merged[
    merged["mapping_match"] != "both"
]

print("\n--- VERIFIED MAPPING MATCH ---")

print("Matched records:", len(merged) - len(unmatched))
print("Unmatched records:", len(unmatched))

if not unmatched.empty:

    print("\nExample unmatched manifest paths:")

    print(
        unmatched[[manifest_path_col]]
        .head(10)
        .to_string(index=False)
    )

    print("\nExample verified mapping paths:")

    print(
        mapping[[mapping_path_col]]
        .head(10)
        .to_string(index=False)
    )

    raise ValueError(
        "Some London manifest paths could not be matched "
        "with verified image mapping paths."
    )

merged = merged.drop(columns=["mapping_match"])

print("Verified image mapping: PASSED")


# ============================================================
# 11. PREPARE FINAL REVIEW DECISIONS
# ============================================================

review_small = pd.DataFrame({

    "review_image_id": review["image_id"],

    "review_original_class": review["original_class"],

    "final_decision": (
        review[review_decision_col]
        .str.strip()
        .str.upper()
    ),

    "review_final_class": review[review_class_col],

    "final_reason": review[review_reason_col]

})

if "decision_source" in review.columns:

    review_small["decision_source"] = (
        review["decision_source"]
    )

else:

    review_small["decision_source"] = ""


# ============================================================
# 12. MERGE FINAL REVIEW DECISIONS
# ============================================================

merged = merged.merge(
    review_small,
    on="review_image_id",
    how="left",
    validate="one_to_one",
    indicator="review_match"
)

missing_review = merged[
    merged["review_match"] != "both"
]

if not missing_review.empty:

    raise ValueError(
        f"{len(missing_review)} images have no final review."
    )

merged = merged.drop(columns=["review_match"])

if len(merged) != EXPECTED_LONDON_COUNT:

    raise ValueError(
        "Unexpected record count after merging."
    )

print("\nFinal review decision matching: PASSED")


# ============================================================
# 13. VALIDATE ORIGINAL CLASS CONSISTENCY
# ============================================================

manifest_classes = (
    merged[class_col]
    .apply(normalise_label)
)

mapping_classes = (
    merged["mapping_original_class"]
    .apply(normalise_label)
)

review_classes = (
    merged["review_original_class"]
    .apply(normalise_label)
)

class_mismatch = merged[
    (manifest_classes != mapping_classes)
    |
    (manifest_classes != review_classes)
]

if not class_mismatch.empty:

    print("\nClass mismatches:")

    print(
        class_mismatch[
            [
                "review_image_id",
                class_col,
                "mapping_original_class",
                "review_original_class"
            ]
        ].head(20).to_string(index=False)
    )

    raise ValueError(
        "Original class labels are inconsistent."
    )

print("Original class consistency: PASSED")


# ============================================================
# 14. VALIDATE FINAL DECISIONS
# ============================================================

valid_decisions = {
    "KEEP",
    "REMOVE",
    "RELABEL"
}

invalid_decisions = merged[
    ~merged["final_decision"].isin(valid_decisions)
]

if not invalid_decisions.empty:

    print(
        invalid_decisions[
            ["review_image_id", "final_decision"]
        ].to_string(index=False)
    )

    raise ValueError(
        "Invalid or unresolved final review decisions found."
    )

print("\n--- FINAL DECISION DISTRIBUTION ---")

print(
    merged["final_decision"]
    .value_counts()
    .to_string()
)

print("\nFinal decision validation: PASSED")


# ============================================================
# 15. CREATE FINAL CLASS LABELS
# ============================================================

merged["original_class"] = merged[class_col]

merged["original_split"] = merged[split_col]

merged["final_class"] = merged[class_col]

# Build a lookup using the existing dataset class names.

class_lookup = {}

for label in london[class_col].unique():

    key = normalise_label(label)

    if key in class_lookup and class_lookup[key] != label:

        raise ValueError(
            f"Ambiguous normalised class name: {key}"
        )

    class_lookup[key] = label


# KEEP decisions retain their original class.

keep_mask = merged["final_decision"].eq("KEEP")

# Reject conflicting explicit final labels on KEEP rows.

keep_target = merged["review_final_class"].apply(
    normalise_label
)

keep_original = merged["original_class"].apply(
    normalise_label
)

conflicting_keep = merged[
    keep_mask
    & keep_target.ne("")
    & keep_target.ne(keep_original)
]

if not conflicting_keep.empty:

    raise ValueError(
        "KEEP decisions contain conflicting final class labels."
    )


# RELABEL decisions receive the reviewed class.

relabel_mask = merged["final_decision"].eq("RELABEL")

for index in merged.index[relabel_mask]:

    target_class = merged.at[
        index,
        "review_final_class"
    ]

    target_key = normalise_label(target_class)

    if target_key not in class_lookup:

        raise ValueError(
            "Invalid relabel target for image "
            f"{merged.at[index, 'review_image_id']}: "
            f"{target_class}"
        )

    if target_key == normalise_label(
        merged.at[index, "original_class"]
    ):

        raise ValueError(
            "RELABEL decision does not change the class "
            f"for image {merged.at[index, 'review_image_id']}."
        )

    merged.at[index, "final_class"] = (
        class_lookup[target_key]
    )


# REMOVE decisions have no accepted final class.

remove_mask = merged["final_decision"].eq("REMOVE")

merged.loc[remove_mask, "final_class"] = ""

print("\nFinal class assignment: PASSED")


# ============================================================
# 16. CREATE CLEANED AND EXCLUDED DATAFRAMES
# ============================================================

cleaned = merged[
    merged["final_decision"].isin(
        ["KEEP", "RELABEL"]
    )
].copy()

excluded = merged[
    merged["final_decision"].eq("REMOVE")
].copy()

# Update the active class column only for accepted images.

cleaned[class_col] = cleaned["final_class"]

print("\n--- CLEANING SUMMARY ---")

print("Original London images:", len(london))
print("KEEP images:", int(keep_mask.sum()))
print("RELABEL images:", int(relabel_mask.sum()))
print("REMOVE images:", int(remove_mask.sum()))
print("Accepted images:", len(cleaned))
print("Excluded images:", len(excluded))

if len(cleaned) + len(excluded) != len(london):

    raise ValueError(
        "Cleaned and excluded counts do not reconcile."
    )

if set(cleaned["review_image_id"]).intersection(
    excluded["review_image_id"]
):

    raise ValueError(
        "An image appears in both cleaned and excluded data."
    )

if len(cleaned) != EXPECTED_ACCEPTED_COUNT:

    raise ValueError(
        f"Expected {EXPECTED_ACCEPTED_COUNT} accepted images, "
        f"but found {len(cleaned)}. "
        "Check the final review decisions."
    )

if len(excluded) != EXPECTED_EXCLUDED_COUNT:

    raise ValueError(
        f"Expected {EXPECTED_EXCLUDED_COUNT} excluded images, "
        f"but found {len(excluded)}. "
        "Check the final review decisions."
    )

print("\nCleaning count validation: PASSED")


# ============================================================
# 17. VALIDATE IMAGE FILE EXISTENCE
# ============================================================

missing_files = []

for _, row in cleaned.iterrows():

    image_path = Path(row["path_key"])

    if not image_path.is_file():

        missing_files.append(
            {
                "image_id": row["review_image_id"],
                "path": str(image_path)
            }
        )

print("\n--- IMAGE FILE VALIDATION ---")

print("Accepted image paths checked:", len(cleaned))
print("Missing accepted images:", len(missing_files))

if missing_files:

    print(
        pd.DataFrame(missing_files)
        .head(20)
        .to_string(index=False)
    )

    raise FileNotFoundError(
        "Some accepted image files do not exist."
    )

print("Image file existence check: PASSED")


# ============================================================
# 18. VALIDATE ORIGINAL DATASET SPLITS
# ============================================================

# Support both full and abbreviated split names.

split_mapping = {
    "train": "train",
    "training": "train",
    "val": "val",
    "validation": "val",
    "valid": "val",
    "test": "test",
    "testing": "test"
}


def normalise_split(value):

    value = str(value).strip().lower()

    return split_mapping.get(value, "")


# Create temporary normalised split keys.
# Original split values remain unchanged.

merged["split_key"] = (
    merged[split_col].apply(normalise_split)
)

cleaned["split_key"] = (
    cleaned[split_col].apply(normalise_split)
)

excluded["split_key"] = (
    excluded[split_col].apply(normalise_split)
)


# Validate recognised split names.

invalid_splits = merged[
    merged["split_key"].eq("")
]

if not invalid_splits.empty:

    raise ValueError(
        "Invalid dataset split values detected:\n"
        f"{invalid_splits[split_col].unique().tolist()}"
    )


# Confirm that original splits have not changed.

if not cleaned[split_col].equals(
    cleaned["original_split"]
):

    raise ValueError(
        "Original dataset splits have been modified."
    )


# Create individual cleaned split manifests.

train_df = cleaned[
    cleaned["split_key"].eq("train")
].copy()

val_df = cleaned[
    cleaned["split_key"].eq("val")
].copy()

test_df = cleaned[
    cleaned["split_key"].eq("test")
].copy()


# Validate split record counts.

if (
    len(train_df)
    + len(val_df)
    + len(test_df)
    != len(cleaned)
):

    raise ValueError(
        "Dataset split counts do not reconcile."
    )


if min(
    len(train_df),
    len(val_df),
    len(test_df)
) == 0:

    raise ValueError(
        "At least one cleaned dataset split is empty."
    )


# Display original split names.

print("\n--- ORIGINAL SPLIT NAMES ---")

print(
    london[split_col]
    .value_counts()
    .to_string()
)


# Display cleaned split distribution.

print("\n--- CLEANED SPLIT DISTRIBUTION ---")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print(
    "Total cleaned images:",
    len(train_df) + len(val_df) + len(test_df)
)

print("\nSplit name normalisation: PASSED")
print("Original split preservation: PASSED")
print("Dataset split validation: PASSED")


# ============================================================
# 20. CREATE CLASS DISTRIBUTION STATISTICS
# ============================================================

print("\n--- CLASS DISTRIBUTION STATISTICS ---")

# Define original landmark classes.

original_class_set = set(
    london[class_col]
    .dropna()
    .astype(str)
    .unique()
)

if not original_class_set:
    raise ValueError(
        "No original London landmark classes found."
    )

# Identify final accepted landmark classes.

final_class_set = set(
    cleaned[class_col]
    .dropna()
    .astype(str)
    .unique()
)

# Include all original and final classes.

all_classes = sorted(
    original_class_set.union(final_class_set)
)

class_summary = pd.DataFrame(
    index=all_classes
)

class_summary.index.name = "class"

# Original image counts.

class_summary["original_count"] = (
    london[class_col]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Final cleaned image counts.

class_summary["cleaned_count"] = (
    cleaned[class_col]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Normalise review decisions for statistics.

review_decisions = (
    merged["final_decision"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# Count images retained with original labels.

keep_records = merged.loc[
    review_decisions.eq("KEEP")
].copy()

class_summary["keep_count"] = (
    keep_records["original_class"]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Count images removed from each original class.

remove_records = merged.loc[
    review_decisions.eq("REMOVE")
].copy()

class_summary["removed_count"] = (
    remove_records["original_class"]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Count images relabelled from each original class.

relabel_records = merged.loc[
    review_decisions.eq("RELABEL")
].copy()

class_summary["relabelled_out"] = (
    relabel_records["original_class"]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Count images relabelled into each final class.

class_summary["relabelled_in"] = (
    relabel_records["final_class"]
    .value_counts()
    .reindex(all_classes, fill_value=0)
)

# Calculate net change in each class.

class_summary["net_change"] = (
    class_summary["cleaned_count"]
    - class_summary["original_count"]
)

# Calculate original-image retention percentage.

class_summary["retention_percentage"] = (
    (
        class_summary["original_count"]
        - class_summary["removed_count"]
    )
    .div(
        class_summary["original_count"]
        .replace(0, float("nan"))
    )
    .mul(100)
    .fillna(0)
    .round(2)
)

# Calculate removal percentage.

class_summary["removal_percentage"] = (
    class_summary["removed_count"]
    .div(
        class_summary["original_count"]
        .replace(0, float("nan"))
    )
    .mul(100)
    .fillna(0)
    .round(2)
)

# Convert count columns to integers.

count_columns = [
    "original_count",
    "cleaned_count",
    "keep_count",
    "removed_count",
    "relabelled_out",
    "relabelled_in",
    "net_change"
]

class_summary[count_columns] = (
    class_summary[count_columns]
    .fillna(0)
    .astype(int)
)

# Validate class-level accounting.

expected_original_counts = (
    class_summary["keep_count"]
    + class_summary["relabelled_out"]
    + class_summary["removed_count"]
)

expected_cleaned_counts = (
    class_summary["keep_count"]
    + class_summary["relabelled_in"]
)

if not expected_original_counts.equals(
    class_summary["original_count"]
):
    raise ValueError(
        "Original class count validation failed. "
        "Check original class naming consistency."
    )

if not expected_cleaned_counts.equals(
    class_summary["cleaned_count"]
):
    raise ValueError(
        "Cleaned class count validation failed. "
        "Check final class naming consistency."
    )

if class_summary["original_count"].sum() != len(london):
    raise ValueError(
        "Original class distribution total is incorrect."
    )

if class_summary["cleaned_count"].sum() != len(cleaned):
    raise ValueError(
        "Cleaned class distribution total is incorrect."
    )

if class_summary["removed_count"].sum() != len(excluded):
    raise ValueError(
        "Removed class distribution total is incorrect."
    )

print(
    "\nOriginal landmark classes:",
    len(original_class_set)
)

print(
    "Final landmark classes:",
    len(final_class_set)
)

print("\n", class_summary.to_string())

print("\nClass distribution validation: PASSED")


# ============================================================
# 21. CREATE SPLIT DISTRIBUTION STATISTICS
# ============================================================

print("\n--- SPLIT DISTRIBUTION STATISTICS ---")

# Standardised split names for statistics only.
# Original dataset split assignments are not changed.

statistics_split_mapping = {
    "train": "training",
    "training": "training",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "testing",
    "testing": "testing"
}


def get_statistics_split(dataframe):

    if "split_key" in dataframe.columns:
        values = dataframe["split_key"]
    else:
        values = dataframe[split_col]

    normalised = (
        values.astype(str)
        .str.strip()
        .str.lower()
        .map(statistics_split_mapping)
    )

    if normalised.isna().any():
        invalid_values = values[
            normalised.isna()
        ].unique().tolist()

        raise ValueError(
            "Invalid split values detected: "
            f"{invalid_values}"
        )

    return normalised


original_split_values = get_statistics_split(merged)

cleaned_split_values = get_statistics_split(cleaned)

excluded_split_values = get_statistics_split(excluded)

split_order = [
    "training",
    "validation",
    "testing"
]

split_summary = pd.DataFrame(
    index=split_order
)

split_summary.index.name = "split"

split_summary["original_count"] = (
    original_split_values
    .value_counts()
    .reindex(split_order, fill_value=0)
)

split_summary["cleaned_count"] = (
    cleaned_split_values
    .value_counts()
    .reindex(split_order, fill_value=0)
)

split_summary["removed_count"] = (
    excluded_split_values
    .value_counts()
    .reindex(split_order, fill_value=0)
)

split_summary["retention_percentage"] = (
    split_summary["cleaned_count"]
    .div(
        split_summary["original_count"]
        .replace(0, float("nan"))
    )
    .mul(100)
    .fillna(0)
    .round(2)
)

split_summary["removal_percentage"] = (
    split_summary["removed_count"]
    .div(
        split_summary["original_count"]
        .replace(0, float("nan"))
    )
    .mul(100)
    .fillna(0)
    .round(2)
)

split_summary["cleaned_dataset_percentage"] = (
    split_summary["cleaned_count"]
    .div(max(len(cleaned), 1))
    .mul(100)
    .round(2)
)

# Validate split-level accounting.

if not (
    split_summary["cleaned_count"]
    + split_summary["removed_count"]
).equals(split_summary["original_count"]):

    raise ValueError(
        "Split-level image count validation failed."
    )

if split_summary["original_count"].sum() != len(london):
    raise ValueError(
        "Original split distribution total is incorrect."
    )

if split_summary["cleaned_count"].sum() != len(cleaned):
    raise ValueError(
        "Cleaned split distribution total is incorrect."
    )

if split_summary["removed_count"].sum() != len(excluded):
    raise ValueError(
        "Excluded split distribution total is incorrect."
    )

print("\n", split_summary.to_string())

print("\nSplit distribution validation: PASSED")


# ============================================================
# 22. CREATE CLASS-WISE SPLIT DISTRIBUTION
# ============================================================

print("\n--- CLEANED CLASS-WISE SPLIT DISTRIBUTION ---")

class_split_distribution = pd.crosstab(
    cleaned[class_col],
    cleaned_split_values
)

class_split_distribution = (
    class_split_distribution
    .reindex(
        index=all_classes,
        columns=split_order,
        fill_value=0
    )
)

class_split_distribution.index.name = "class"

class_split_distribution.columns.name = None

class_split_distribution["total"] = (
    class_split_distribution[split_order]
    .sum(axis=1)
)

if (
    class_split_distribution["total"].sum()
    != len(cleaned)
):
    raise ValueError(
        "Class-wise split distribution total is incorrect."
    )

if not class_split_distribution["total"].equals(
    class_summary["cleaned_count"]
):
    raise ValueError(
        "Class-wise split counts do not match "
        "cleaned class counts."
    )

print(
    "\n",
    class_split_distribution.to_string()
)

# Identify classes missing from any dataset split.

missing_class_splits = []

for class_name in all_classes:

    for split_name in split_order:

        if (
            class_split_distribution.loc[
                class_name, split_name
            ] == 0
        ):

            missing_class_splits.append(
                (class_name, split_name)
            )

if missing_class_splits:

    print(
        "\nWARNING: Some classes have no images "
        "in one or more splits."
    )

    for class_name, split_name in missing_class_splits:

        print(
            f"Class: {class_name} | "
            f"Split: {split_name}"
        )

else:

    print(
        "\nAll landmark classes are represented "
        "in all three dataset splits."
    )

print(
    "\nClass-wise split distribution validation: PASSED"
)


# ============================================================
# 23. CREATE INDIVIDUAL SPLIT MANIFESTS
# ============================================================

print("\n--- CREATE INDIVIDUAL SPLIT MANIFESTS ---")

train_manifest = cleaned.loc[
    cleaned_split_values.eq("training")
].copy()

val_manifest = cleaned.loc[
    cleaned_split_values.eq("validation")
].copy()

test_manifest = cleaned.loc[
    cleaned_split_values.eq("testing")
].copy()

# Validate total split counts.

total_split_images = (
    len(train_manifest)
    + len(val_manifest)
    + len(test_manifest)
)

if total_split_images != len(cleaned):

    raise ValueError(
        "Individual split manifests do not match "
        "the cleaned manifest total."
    )

# Validate that every cleaned record belongs
# to exactly one split.

split_membership = (
    cleaned_split_values.eq("training").astype(int)
    + cleaned_split_values.eq("validation").astype(int)
    + cleaned_split_values.eq("testing").astype(int)
)

if not split_membership.eq(1).all():

    raise ValueError(
        "Invalid or overlapping split assignments detected."
    )

print("Training manifest records:", len(train_manifest))

print("Validation manifest records:", len(val_manifest))

print("Testing manifest records:", len(test_manifest))

print("Total split records:", total_split_images)

print("\nIndividual split manifest validation: PASSED")


# ============================================================
# 24. CREATE OVERALL CLEANING SUMMARY
# ============================================================

print("\n--- OVERALL CLEANING SUMMARY ---")

original_total = len(london)

cleaned_total = len(cleaned)

excluded_total = len(excluded)

keep_total = int(
    review_decisions.eq("KEEP").sum()
)

relabel_total = int(
    review_decisions.eq("RELABEL").sum()
)

remove_total = int(
    review_decisions.eq("REMOVE").sum()
)

retention_percentage = round(
    cleaned_total / max(original_total, 1) * 100,
    2
)

removal_percentage = round(
    excluded_total / max(original_total, 1) * 100,
    2
)

relabel_percentage = round(
    relabel_total / max(original_total, 1) * 100,
    2
)

overall_summary = pd.DataFrame({

    "metric": [

        "Original London images",
        "KEEP images",
        "RELABEL images",
        "REMOVE images",
        "Accepted images",
        "Excluded images",
        "Original landmark classes",
        "Final landmark classes",
        "Training images",
        "Validation images",
        "Testing images",
        "Retention percentage",
        "Removal percentage",
        "Relabel percentage"

    ],

    "value": [

        original_total,
        keep_total,
        relabel_total,
        remove_total,
        cleaned_total,
        excluded_total,
        len(original_class_set),
        len(final_class_set),
        len(train_manifest),
        len(val_manifest),
        len(test_manifest),
        retention_percentage,
        removal_percentage,
        relabel_percentage

    ]

})

print("\n", overall_summary.to_string(index=False))


# ============================================================
# 25. FINAL DATASET VALIDATION
# ============================================================

print("\n--- FINAL DATASET VALIDATION ---")

# Check that all original records are accounted for.

if original_total != cleaned_total + excluded_total:

    raise ValueError(
        "Accepted and excluded counts do not match "
        "the original London dataset."
    )

# Check that all review decisions are accounted for.

if original_total != (
    keep_total + relabel_total + remove_total
):

    raise ValueError(
        "Review decision counts do not match "
        "the original dataset."
    )

# Check accepted decisions.

if cleaned_total != keep_total + relabel_total:

    raise ValueError(
        "Accepted image count does not match "
        "KEEP plus RELABEL."
    )

# Check excluded decisions.

if excluded_total != remove_total:

    raise ValueError(
        "Excluded image count does not match REMOVE."
    )

# Check missing final labels.

if cleaned[class_col].isna().any():

    raise ValueError(
        "Missing class labels detected in cleaned manifest."
    )

if (
    cleaned[class_col]
    .astype(str)
    .str.strip()
    .eq("")
    .any()
):

    raise ValueError(
        "Empty class labels detected in cleaned manifest."
    )

# Check that final classes belong to the original
# London landmark class set.

unexpected_classes = (
    final_class_set - original_class_set
)

if unexpected_classes:

    raise ValueError(
        "Unexpected final landmark classes detected: "
        f"{sorted(unexpected_classes)}"
    )

# Check image IDs when available.

if "image_id" in cleaned.columns:

    if cleaned["image_id"].isna().any():

        raise ValueError(
            "Missing image IDs detected."
        )

    if cleaned["image_id"].duplicated().any():

        raise ValueError(
            "Duplicate image IDs detected "
            "in cleaned manifest."
        )

    if "image_id" in excluded.columns:

        accepted_ids = set(
            cleaned["image_id"].astype(str)
        )

        excluded_ids = set(
            excluded["image_id"].astype(str)
        )

        if accepted_ids.intersection(excluded_ids):

            raise ValueError(
                "Some image IDs appear in both "
                "accepted and excluded manifests."
            )

    print("Image ID validation: PASSED")

print("Original record accounting: PASSED")

print("Review decision accounting: PASSED")

print("Accepted image accounting: PASSED")

print("Excluded image accounting: PASSED")

print("Final class label validation: PASSED")

print("Final dataset validation: PASSED")


# ============================================================
# 26. PREPARE OUTPUT DIRECTORY
# ============================================================

from pathlib import Path

OUTPUT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop"
    r"\Landmark_Project\processed_data\cleaned_dataset"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("\n--- OUTPUT DIRECTORY ---")

print(OUTPUT_DIR)


# ============================================================
# 27. DEFINE OUTPUT FILE PATHS
# ============================================================

cleaned_manifest_path = (
    OUTPUT_DIR / "cleaned_london_manifest.csv"
)

excluded_manifest_path = (
    OUTPUT_DIR / "excluded_london_manifest.csv"
)

train_manifest_path = (
    OUTPUT_DIR / "cleaned_london_train_manifest.csv"
)

val_manifest_path = (
    OUTPUT_DIR / "cleaned_london_val_manifest.csv"
)

test_manifest_path = (
    OUTPUT_DIR / "cleaned_london_test_manifest.csv"
)

class_summary_path = (
    OUTPUT_DIR / "london_class_cleaning_summary.csv"
)

split_summary_path = (
    OUTPUT_DIR / "london_split_cleaning_summary.csv"
)

class_split_path = (
    OUTPUT_DIR / "london_class_split_distribution.csv"
)

overall_summary_path = (
    OUTPUT_DIR / "london_overall_cleaning_summary.csv"
)


# ============================================================
# 28. SAVE CLEANED MANIFESTS AND STATISTICS
# ============================================================

print("\n--- SAVING OUTPUT FILES ---")

# Save complete cleaned London manifest.

cleaned.to_csv(
    cleaned_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

# Save excluded London manifest.

excluded.to_csv(
    excluded_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

# Save training manifest.

train_manifest.to_csv(
    train_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

# Save validation manifest.

val_manifest.to_csv(
    val_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

# Save testing manifest.

test_manifest.to_csv(
    test_manifest_path,
    index=False,
    encoding="utf-8-sig"
)

# Save class cleaning summary.

class_summary.to_csv(
    class_summary_path,
    index=True,
    encoding="utf-8-sig"
)

# Save split cleaning summary.

split_summary.to_csv(
    split_summary_path,
    index=True,
    encoding="utf-8-sig"
)

# Save class-wise split distribution.

class_split_distribution.to_csv(
    class_split_path,
    index=True,
    encoding="utf-8-sig"
)

# Save overall cleaning summary.

overall_summary.to_csv(
    overall_summary_path,
    index=False,
    encoding="utf-8-sig"
)

print("All nine CSV output files saved.")


# ============================================================
# 29. VERIFY SAVED OUTPUT FILES
# ============================================================

print("\n--- VERIFY SAVED OUTPUT FILES ---")

expected_output_files = {

    cleaned_manifest_path: len(cleaned),

    excluded_manifest_path: len(excluded),

    train_manifest_path: len(train_manifest),

    val_manifest_path: len(val_manifest),

    test_manifest_path: len(test_manifest),

    class_summary_path: len(class_summary),

    split_summary_path: len(split_summary),

    class_split_path: len(class_split_distribution),

    overall_summary_path: len(overall_summary)

}

verified_output_count = 0

for file_path, expected_rows in expected_output_files.items():

    if not file_path.exists():

        raise FileNotFoundError(
            f"Output file missing: {file_path}"
        )

    if file_path.stat().st_size == 0:

        raise ValueError(
            f"Output file is empty: {file_path}"
        )

    saved_dataframe = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    actual_rows = len(saved_dataframe)

    if actual_rows != expected_rows:

        raise ValueError(
            f"Saved record count mismatch: "
            f"{file_path.name}\n"
            f"Expected: {expected_rows}\n"
            f"Actual: {actual_rows}"
        )

    verified_output_count += 1

    print(
        f"VERIFIED: {file_path.name} "
        f"| Records: {actual_rows}"
    )

print(
    "\nVerified output files:",
    verified_output_count
)

print("Output file verification: PASSED")


# ============================================================
# 30. PRINT FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.7.2 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- FINAL LONDON DATASET SUMMARY ---")

print("Original London images:", original_total)

print("KEEP images:", keep_total)

print("RELABEL images:", relabel_total)

print("REMOVE images:", remove_total)

print("Final accepted images:", cleaned_total)

print("Final excluded images:", excluded_total)

print("Original landmark classes:", len(original_class_set))

print("Final landmark classes:", len(final_class_set))

print("\n--- FINAL SPLIT DISTRIBUTION ---")

print("Training images:", len(train_manifest))

print("Validation images:", len(val_manifest))

print("Testing images:", len(test_manifest))

print("Total cleaned images:", cleaned_total)

print("\n--- CLEANING PERCENTAGES ---")

print(
    f"Dataset retention: {retention_percentage:.2f}%"
)

print(
    f"Dataset removal: {removal_percentage:.2f}%"
)

print(
    f"Images relabelled: {relabel_percentage:.2f}%"
)

print("\n--- VALIDATION STATUS ---")

print("Class distribution validation: PASSED")

print("Split distribution validation: PASSED")

print("Class-wise split validation: PASSED")

print("Final dataset validation: PASSED")

print("Output file verification: PASSED")

print("\n--- OUTPUT INFORMATION ---")

print("Output files generated:", verified_output_count)

print("Output directory:", OUTPUT_DIR)

print("\nOriginal image files have not been deleted.")

print("\nCleaned London manifests are ready.")

print("=" * 70)
