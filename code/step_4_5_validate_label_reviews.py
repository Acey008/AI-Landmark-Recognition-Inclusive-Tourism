# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:31:27 2026

@author: Samsung
"""


# ============================================================
# STEP 4.5 - DETAILED LABEL REVIEW VALIDATION
# London Landmark Classification and Verification Project
# ============================================================

from pathlib import Path
import pandas as pd
import re

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

REVIEW_DIR = PROJECT_DIR / "processed_data" / "label_cleaning"

MASTER_FILE = REVIEW_DIR / "master_label_review.csv"

VALIDATED_FILE = REVIEW_DIR / "validated_label_review.csv"

ISSUES_FILE = REVIEW_DIR / "detailed_validation_issues.csv"

UNCERTAIN_FILE = REVIEW_DIR / "uncertain_images_review.csv"

RELABEL_FILE = REVIEW_DIR / "proposed_relabel_images.csv"

REMOVE_FILE = REVIEW_DIR / "proposed_remove_images.csv"

DISTRIBUTION_FILE = REVIEW_DIR / "provisional_class_distribution.csv"

print("=" * 70)
print("STEP 4.5 - DETAILED LABEL REVIEW VALIDATION")
print("=" * 70)

# ============================================================
# 2. LOAD MASTER REVIEW FILE
# ============================================================

if not MASTER_FILE.is_file():
    raise FileNotFoundError(
        f"Master review file not found:\n{MASTER_FILE}"
    )

df = pd.read_csv(
    MASTER_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

print(f"\nMaster review records loaded: {len(df)}")

required_columns = [
    "image_id",
    "original_class",
    "decision",
    "suggested_class",
    "reason"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# ============================================================
# 3. DEFINE VALID LANDMARK CLASSES
# ============================================================

valid_classes = [
    "big_ben",
    "british_museum",
    "buckingham_palace",
    "london_eye",
    "natural_history_museum",
    "st_pauls_cathedral",
    "the_shard",
    "tower_bridge",
    "tower_of_london",
    "westminster_abbey"
]

valid_decisions = {
    "KEEP",
    "RELABEL",
    "REMOVE",
    "REVIEW"
}

# Alternative spellings of the same landmark

class_aliases = {
    "st_paul_s_cathedral": "st_pauls_cathedral",
    "saint_pauls_cathedral": "st_pauls_cathedral",
    "saint_paul_s_cathedral": "st_pauls_cathedral",
    "st_paul_cathedral": "st_pauls_cathedral",
    "shard": "the_shard",
    "the_tower_of_london": "tower_of_london",
    "the_london_eye": "london_eye",
    "the_british_museum": "british_museum",
    "the_natural_history_museum": "natural_history_museum"
}

# ============================================================
# 4. CLASS NAME STANDARDISATION FUNCTION
# ============================================================

def standardise_class_name(value):

    value = str(value).strip().lower()

    value = value.replace("'", "")
    value = value.replace("’", "")

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    value = value.strip("_")

    return class_aliases.get(value, value)

# Preserve original values

df["original_class_raw"] = df["original_class"]

df["suggested_class_raw"] = df["suggested_class"]

df["original_class"] = (
    df["original_class"]
    .apply(standardise_class_name)
)

df["suggested_class"] = (
    df["suggested_class"]
    .apply(standardise_class_name)
)

df["decision"] = (
    df["decision"]
    .str.strip()
    .str.upper()
)

df["image_id"] = (
    df["image_id"]
    .str.strip()
    .str.zfill(4)
)

print("\nStandardised landmark classes:")

for class_name in sorted(df["original_class"].unique()):
    print(f" - {class_name}")

# ============================================================
# 5. DETAILED VALIDATION
# ============================================================

issues = []

df["validation_status"] = "PASS"

df["provisional_class"] = ""

def record_issue(index, row, issue_type, details):

    issues.append({
        "image_id": row["image_id"],
        "original_class": row["original_class"],
        "decision": row["decision"],
        "suggested_class": row["suggested_class"],
        "issue_type": issue_type,
        "details": details
    })

    df.at[index, "validation_status"] = "CHECK"


duplicate_mask = df["image_id"].duplicated(keep=False)

for index, row in df.iterrows():

    original_class = row["original_class"]

    suggested_class = row["suggested_class"]

    decision = row["decision"]

    # Check image ID

    if not re.fullmatch(r"\d{4}", row["image_id"]):

        record_issue(
            index, row,
            "INVALID_IMAGE_ID",
            "Image ID is incorrectly formatted"
        )

    if duplicate_mask.loc[index]:

        record_issue(
            index, row,
            "DUPLICATE_IMAGE_ID",
            "Image ID appears more than once"
        )

    # Check original class

    if original_class not in valid_classes:

        record_issue(
            index, row,
            "INVALID_ORIGINAL_CLASS",
            "Original class is not a recognised landmark"
        )

    # Check decision

    if decision not in valid_decisions:

        record_issue(
            index, row,
            "INVALID_DECISION",
            "Unsupported review decision"
        )

        continue

    # KEEP decisions

    if decision == "KEEP":

        df.at[index, "provisional_class"] = original_class

        if suggested_class not in ("", original_class):

            record_issue(
                index, row,
                "KEEP_CLASS_CONFLICT",
                "KEEP decision has a different suggested class"
            )

    # RELABEL decisions

    elif decision == "RELABEL":

        if not suggested_class:

            record_issue(
                index, row,
                "MISSING_TARGET_CLASS",
                "RELABEL decision has no target class"
            )

        elif suggested_class not in valid_classes:

            record_issue(
                index, row,
                "INVALID_TARGET_CLASS",
                "Suggested class is outside the ten landmark classes"
            )

        elif suggested_class == original_class:

            record_issue(
                index, row,
                "SAME_CLASS_RELABEL",
                "Original and suggested classes are identical"
            )

        else:

            df.at[index, "provisional_class"] = suggested_class

    # REMOVE decisions

    elif decision == "REMOVE":

        df.at[index, "provisional_class"] = ""

    # REVIEW decisions

    elif decision == "REVIEW":

        df.at[index, "provisional_class"] = ""

# ============================================================
# 6. CHECK OVERALL DATASET COVERAGE
# ============================================================

expected_ids = {
    str(i).zfill(4)
    for i in range(1, 1765)
}

actual_ids = set(df["image_id"])

missing_ids = sorted(expected_ids - actual_ids)

unexpected_ids = sorted(actual_ids - expected_ids)

for image_id in missing_ids:

    issues.append({
        "image_id": image_id,
        "original_class": "",
        "decision": "",
        "suggested_class": "",
        "issue_type": "MISSING_IMAGE_ID",
        "details": "Expected image ID is missing"
    })

for image_id in unexpected_ids:

    issues.append({
        "image_id": image_id,
        "original_class": "",
        "decision": "",
        "suggested_class": "",
        "issue_type": "UNEXPECTED_IMAGE_ID",
        "details": "Image ID is outside expected range"
    })

    df.loc[
        df["image_id"] == image_id,
        "validation_status"
    ] = "CHECK"

# ============================================================
# 7. SEPARATE REVIEW DECISIONS
# ============================================================

uncertain_df = df[
    df["decision"] == "REVIEW"
].copy()

relabel_df = df[
    df["decision"] == "RELABEL"
].copy()

remove_df = df[
    df["decision"] == "REMOVE"
].copy()

accepted_df = df[
    df["decision"].isin(["KEEP", "RELABEL"])
    & (df["validation_status"] == "PASS")
    & df["provisional_class"].isin(valid_classes)
].copy()

# ============================================================
# 8. PROVISIONAL CLASS DISTRIBUTION
# ============================================================

distribution_df = pd.DataFrame({
    "landmark_class": valid_classes
})

original_counts = df["original_class"].value_counts()

provisional_counts = (
    accepted_df["provisional_class"].value_counts()
)

distribution_df["original_count"] = (
    distribution_df["landmark_class"]
    .map(original_counts)
    .fillna(0)
    .astype(int)
)

distribution_df["provisional_count"] = (
    distribution_df["landmark_class"]
    .map(provisional_counts)
    .fillna(0)
    .astype(int)
)

distribution_df["count_change"] = (
    distribution_df["provisional_count"]
    - distribution_df["original_count"]
)

print("\n" + "=" * 70)
print("PROVISIONAL CLASS DISTRIBUTION")
print("=" * 70)

print(distribution_df.to_string(index=False))

# ============================================================
# 9. RELABELLING TRANSITION SUMMARY
# ============================================================

valid_relabels = relabel_df[
    relabel_df["validation_status"] == "PASS"
]

print("\n" + "=" * 70)
print("VALID RELABELLING TRANSITIONS")
print("=" * 70)

if not valid_relabels.empty:

    transitions = (
        valid_relabels.groupby([
            "original_class",
            "suggested_class"
        ])
        .size()
        .reset_index(name="image_count")
    )

    print(transitions.to_string(index=False))

else:

    print("No valid relabelling transitions found.")

# ============================================================
# 10. CREATE VALIDATION ISSUES REPORT
# ============================================================

issues_df = pd.DataFrame(
    issues,
    columns=[
        "image_id",
        "original_class",
        "decision",
        "suggested_class",
        "issue_type",
        "details"
    ]
)

# ============================================================
# 11. SAVE OUTPUT FILES
# ============================================================

output_files = {
    VALIDATED_FILE: df,
    ISSUES_FILE: issues_df,
    UNCERTAIN_FILE: uncertain_df,
    RELABEL_FILE: relabel_df,
    REMOVE_FILE: remove_df,
    DISTRIBUTION_FILE: distribution_df
}

for file_path, output_df in output_files.items():

    output_df.to_csv(
        file_path,
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 12. FINAL VALIDATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL DETAILED VALIDATION REPORT")
print("=" * 70)

print(f"Total reviewed images       : {len(df)}")

print(
    f"Standardised classes        : "
    f"{df['original_class'].nunique()}"
)

print(
    f"KEEP decisions              : "
    f"{(df['decision'] == 'KEEP').sum()}"
)

print(f"RELABEL decisions           : {len(relabel_df)}")

print(f"Valid RELABEL decisions     : {len(valid_relabels)}")

print(f"REMOVE decisions            : {len(remove_df)}")

print(f"REVIEW decisions            : {len(uncertain_df)}")

print(f"Provisionally accepted      : {len(accepted_df)}")

print(
    f"Records requiring validation: "
    f"{(df['validation_status'] == 'CHECK').sum()}"
)

print(f"Total validation issues     : {len(issues_df)}")

print(f"Missing image IDs           : {len(missing_ids)}")

print(f"Unexpected image IDs        : {len(unexpected_ids)}")

if not issues_df.empty:

    print("\nDetected validation issues:\n")

    print(issues_df.to_string(index=False))

print("\nGenerated output files:\n")

for file_path in output_files:

    print(f" - {file_path.name}")

if issues_df.empty and len(df) == 1764:

    print("\nSTATUS: DETAILED CSV VALIDATION PASSED")

else:

    print("\nSTATUS: VALIDATION ISSUES REQUIRE RESOLUTION")

print("\nOriginal review files remain unchanged.")

print("Original dataset images remain unchanged.")

print("Image manifest matching is still pending.")

print("\n" + "=" * 70)
print("STEP 4.5 COMPLETED")
print("=" * 70)
