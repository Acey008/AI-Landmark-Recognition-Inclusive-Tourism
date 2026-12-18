# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:26:35 2026

@author: Samsung
"""


# ============================================================
# STEP 4.4 - CONSOLIDATE MANUAL LABEL REVIEW DECISIONS
# London Landmark Classification and Verification Project
# ============================================================

from pathlib import Path
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

REVIEW_DIR = PROJECT_DIR / "processed_data" / "label_cleaning"

MASTER_FILE = REVIEW_DIR / "master_label_review.csv"

SUMMARY_FILE = REVIEW_DIR / "label_review_summary.csv"

ISSUES_FILE = REVIEW_DIR / "consolidation_issues.csv"

print("=" * 70)
print("STEP 4.4 - CONSOLIDATE MANUAL LABEL REVIEWS")
print("=" * 70)

if not REVIEW_DIR.is_dir():
    raise FileNotFoundError(
        f"Review folder not found:\n{REVIEW_DIR}"
    )

# ============================================================
# 2. EXPECTED REVIEW FILES
# ============================================================

expected_files = {
    "tower_bridge_review_decisions.csv": 200,
    "tower_of_london_review_decisions.csv": 200,
    "buckingham_palace_review_decisions.csv": 200,
    "british_museum_review_decisions.csv": 124,
    "westminster_abbey_review_decisions.csv": 200,
    "big_ben_review_decisions.csv": 200,
    "london_eye_review_decisions.csv": 200,
    "st_pauls_cathedral_review_decisions.csv": 200,
    "the_shard_review_decisions.csv": 133,
    "natural_history_museum_review_decisions.csv": 107
}

expected_total = sum(expected_files.values())

required_columns = [
    "image_id",
    "batch",
    "original_class",
    "decision",
    "suggested_class",
    "reason"
]

valid_decisions = {
    "KEEP",
    "REMOVE",
    "RELABEL",
    "REVIEW"
}

# ============================================================
# 3. CHECK FILE AVAILABILITY
# ============================================================

print("\nChecking review files...\n")

missing_files = []

for filename in expected_files:

    file_path = REVIEW_DIR / filename

    if file_path.is_file():
        print(f"[FOUND]   {filename}")
    else:
        print(f"[MISSING] {filename}")
        missing_files.append(filename)

if missing_files:
    raise FileNotFoundError(
        "One or more required review files are missing."
    )

print("\nAll ten review files found.")

# ============================================================
# 4. LOAD AND STANDARDISE REVIEW FILES
# ============================================================

all_reviews = []
issues = []

print("\nLoading review decisions...\n")

for filename, expected_count in expected_files.items():

    file_path = REVIEW_DIR / filename

    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    # Standardise column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{filename} has missing columns: "
            f"{missing_columns}"
        )

    df = df[required_columns].copy()

    # Remove unnecessary whitespace
    for col in required_columns:
        df[col] = df[col].str.strip()

    # Standardise numeric image IDs
    df["image_id"] = df["image_id"].str.replace(
        r"^(\d+)\.0+$", r"\1", regex=True
    )

    numeric_ids = df["image_id"].str.fullmatch(r"\d+")

    df.loc[numeric_ids, "image_id"] = (
        df.loc[numeric_ids, "image_id"]
        .str.zfill(4)
    )

    # Standardise decisions
    df["decision"] = df["decision"].str.upper()

    # Preserve source filename for traceability
    df["source_file"] = filename

    actual_count = len(df)

    print(
        f"{filename}: "
        f"{actual_count}/{expected_count} records"
    )

    # Check individual file counts
    if actual_count != expected_count:

        issues.append({
            "issue_type": "FILE_COUNT_MISMATCH",
            "image_id": "",
            "source_file": filename,
            "details": (
                f"Expected {expected_count}, "
                f"found {actual_count}"
            )
        })

    all_reviews.append(df)

# ============================================================
# 5. CONSOLIDATE ALL REVIEW RECORDS
# ============================================================

master_df = pd.concat(
    all_reviews,
    ignore_index=True
)

master_df = master_df.sort_values(
    by="image_id"
).reset_index(drop=True)

print("\n" + "=" * 70)
print("CONSOLIDATION RESULTS")
print("=" * 70)

print(f"Expected records : {expected_total}")
print(f"Actual records   : {len(master_df)}")

# ============================================================
# 6. VALIDATE IMAGE IDs
# ============================================================

invalid_ids = master_df[
    ~master_df["image_id"].str.fullmatch(r"\d{4}")
]

duplicate_ids = master_df[
    master_df["image_id"].duplicated(keep=False)
]

for _, row in invalid_ids.iterrows():

    issues.append({
        "issue_type": "INVALID_IMAGE_ID",
        "image_id": row["image_id"],
        "source_file": row["source_file"],
        "details": "Image ID is missing or incorrectly formatted"
    })

for _, row in duplicate_ids.iterrows():

    issues.append({
        "issue_type": "DUPLICATE_IMAGE_ID",
        "image_id": row["image_id"],
        "source_file": row["source_file"],
        "details": "Image ID appears more than once"
    })

# Expected sequential image IDs
expected_ids = {
    str(i).zfill(4)
    for i in range(1, expected_total + 1)
}

actual_ids = set(master_df["image_id"])

missing_ids = sorted(expected_ids - actual_ids)
unexpected_ids = sorted(actual_ids - expected_ids)

for image_id in missing_ids:

    issues.append({
        "issue_type": "MISSING_IMAGE_ID",
        "image_id": image_id,
        "source_file": "",
        "details": "Expected image ID not found"
    })

for image_id in unexpected_ids:

    issues.append({
        "issue_type": "UNEXPECTED_IMAGE_ID",
        "image_id": image_id,
        "source_file": "",
        "details": "Image ID outside expected range"
    })

print(f"Invalid ID records   : {len(invalid_ids)}")
print(f"Duplicate ID records : {len(duplicate_ids)}")
print(f"Missing IDs          : {len(missing_ids)}")
print(f"Unexpected IDs       : {len(unexpected_ids)}")

# ============================================================
# 7. VALIDATE REVIEW DECISIONS
# ============================================================

invalid_decisions = master_df[
    ~master_df["decision"].isin(valid_decisions)
]

for _, row in invalid_decisions.iterrows():

    issues.append({
        "issue_type": "INVALID_DECISION",
        "image_id": row["image_id"],
        "source_file": row["source_file"],
        "details": row["decision"]
    })

# Check RELABEL records without a suggested class
missing_relabels = master_df[
    (master_df["decision"] == "RELABEL")
    & (master_df["suggested_class"] == "")
]

for _, row in missing_relabels.iterrows():

    issues.append({
        "issue_type": "MISSING_SUGGESTED_CLASS",
        "image_id": row["image_id"],
        "source_file": row["source_file"],
        "details": "RELABEL decision without a suggested class"
    })

print(f"Invalid decisions    : {len(invalid_decisions)}")
print(f"Missing relabels     : {len(missing_relabels)}")

# ============================================================
# 8. OVERALL REVIEW SUMMARY
# ============================================================

decision_order = [
    "KEEP",
    "RELABEL",
    "REMOVE",
    "REVIEW"
]

decision_counts = (
    master_df["decision"]
    .value_counts()
    .reindex(decision_order, fill_value=0)
)

print("\n" + "=" * 70)
print("OVERALL REVIEW DECISION SUMMARY")
print("=" * 70)

for decision, count in decision_counts.items():

    percentage = (
        count / len(master_df) * 100
        if len(master_df) else 0
    )

    print(
        f"{decision:<12}: "
        f"{count:>5} images "
        f"({percentage:.2f}%)"
    )

# ============================================================
# 9. CLASS-WISE REVIEW SUMMARY
# ============================================================

summary_df = pd.crosstab(
    master_df["original_class"],
    master_df["decision"]
)

summary_df = summary_df.reindex(
    columns=decision_order,
    fill_value=0
)

summary_df["TOTAL"] = (
    master_df.groupby("original_class").size()
)

summary_df["KEEP_PERCENT"] = (
    summary_df["KEEP"]
    / summary_df["TOTAL"]
    * 100
).round(2)

summary_df["RELABEL_PERCENT"] = (
    summary_df["RELABEL"]
    / summary_df["TOTAL"]
    * 100
).round(2)

summary_df["REMOVE_PERCENT"] = (
    summary_df["REMOVE"]
    / summary_df["TOTAL"]
    * 100
).round(2)

summary_df["REVIEW_PERCENT"] = (
    summary_df["REVIEW"]
    / summary_df["TOTAL"]
    * 100
).round(2)

summary_df = summary_df.reset_index()

print("\n" + "=" * 70)
print("CLASS-WISE REVIEW SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

# ============================================================
# 10. SAVE OUTPUT FILES
# ============================================================

master_df.to_csv(
    MASTER_FILE,
    index=False,
    encoding="utf-8-sig"
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

issues_df = pd.DataFrame(
    issues,
    columns=[
        "issue_type",
        "image_id",
        "source_file",
        "details"
    ]
)

issues_df.to_csv(
    ISSUES_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("FINAL CONSOLIDATION REPORT")
print("=" * 70)

print(f"Review files loaded  : {len(all_reviews)}")
print(f"Expected images      : {expected_total}")
print(f"Consolidated images  : {len(master_df)}")
print(f"Unique image IDs     : {master_df['image_id'].nunique()}")
print(f"Original class names : {master_df['original_class'].nunique()}")
print(f"Validation issues    : {len(issues_df)}")

print("\nGenerated output files:")

print(f"\n1. {MASTER_FILE}")
print(f"\n2. {SUMMARY_FILE}")
print(f"\n3. {ISSUES_FILE}")

if issues_df.empty and len(master_df) == expected_total:

    print("\nSTATUS: BASIC VALIDATION PASSED")

else:

    print("\nSTATUS: REVIEW REQUIRED")
    print("\nDetected issues:")
    print(issues_df.to_string(index=False))

print("\nOriginal dataset images remain unchanged.")

print("\n" + "=" * 70)
print("STEP 4.4 COMPLETED")
print("=" * 70)
