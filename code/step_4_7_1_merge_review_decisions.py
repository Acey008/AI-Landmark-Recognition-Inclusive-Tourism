# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 17:00:18 2026

@author: Samsung
"""

# ============================================================
# STEP 4.7.1 - MERGE AND VALIDATE FINAL REVIEW DECISIONS
# ============================================================

from pathlib import Path
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

CLEANING_DIR = (
    PROJECT_DIR / "processed_data" / "label_cleaning"
)

SECOND_REVIEW_DIR = CLEANING_DIR / "second_stage_review"

OUTPUT_DIR = CLEANING_DIR / "final_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 4.7.1 - MERGE AND VALIDATE REVIEW DECISIONS")
print("=" * 70)

# ============================================================
# 2. FIND ALL REVIEW FILES
# ============================================================

first_files = sorted(
    CLEANING_DIR.glob("*_review_decisions.csv")
)

second_files = sorted(
    SECOND_REVIEW_DIR.glob("*_second_review.csv")
)

print("\nFirst-stage files found:", len(first_files))
print("Second-stage files found:", len(second_files))

if len(first_files) != 10:
    raise ValueError(
        "Expected exactly 10 first-stage review files."
    )

if len(second_files) != 10:
    raise ValueError(
        "Expected exactly 10 second-stage review files."
    )

# ============================================================
# 3. LOAD AND NORMALISE CSV FILES
# ============================================================

def load_review_files(files, required_columns):

    frames = []

    for file in files:

        df = pd.read_csv(
            file,
            dtype=str,
            keep_default_na=False
        )

        df.columns = df.columns.str.strip().str.lower()

        missing = set(required_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{file.name}: Missing columns {missing}"
            )

        for column in df.columns:
            df[column] = df[column].str.strip()

        # Preserve leading zeros in image IDs
        df["image_id"] = df["image_id"].str.zfill(4)

        df["source_review_file"] = file.name

        frames.append(df)

        print(f"{file.name}: {len(df)} records")

    return pd.concat(frames, ignore_index=True)


print("\n--- FIRST-STAGE REVIEW FILES ---")

first = load_review_files(
    first_files,
    [
        "image_id",
        "original_class",
        "decision",
        "suggested_class",
        "reason"
    ]
)

print("\n--- SECOND-STAGE REVIEW FILES ---")

second = load_review_files(
    second_files,
    [
        "image_id",
        "original_class",
        "final_decision",
        "suggested_class",
        "final_notes"
    ]
)

# ============================================================
# 4. NORMALISE DECISIONS AND CLASS NAMES
# ============================================================

def normalise_class(series):

    return (
        series.str.strip()
        .str.lower()
        .str.replace(r"['’]", "", regex=True)
        .str.replace(r"[\s-]+", "_", regex=True)
    )


first["decision"] = first["decision"].str.upper()

second["final_decision"] = (
    second["final_decision"].str.upper()
)

for df in [first, second]:

    df["original_class"] = normalise_class(
        df["original_class"]
    )

    df["suggested_class"] = normalise_class(
        df["suggested_class"]
    )

print("\n--- RECORD COUNTS ---")

print("First-stage records:", len(first))
print("Second-stage records:", len(second))

# ============================================================
# 5. VALIDATE RECORDS
# ============================================================

if len(first) != 1764:
    raise ValueError(
        f"Expected 1764 first-stage records, found {len(first)}"
    )

for name, df in [
    ("First stage", first),
    ("Second stage", second)
]:

    invalid_ids = ~df["image_id"].str.fullmatch(r"\d{4}")

    if invalid_ids.any():
        raise ValueError(f"{name}: Invalid image IDs.")

    duplicates = df[df["image_id"].duplicated(keep=False)]

    if not duplicates.empty:

        print(duplicates)

        raise ValueError(
            f"{name}: Duplicate image IDs detected."
        )

valid_first = {"KEEP", "REMOVE", "RELABEL", "REVIEW"}
valid_final = {"KEEP", "REMOVE", "RELABEL"}

invalid_first = set(first["decision"]) - valid_first

invalid_second = (
    set(second["final_decision"]) - valid_final
)

if invalid_first:
    raise ValueError(
        f"Invalid first-stage decisions: {invalid_first}"
    )

if invalid_second:
    raise ValueError(
        f"Invalid second-stage decisions: {invalid_second}"
    )

print("\nDuplicate ID check: PASSED")
print("Decision validity check: PASSED")

# ============================================================
# 6. VERIFY SECOND-STAGE REVIEW COVERAGE
# ============================================================

expected_ids = set(
    first.loc[
        first["decision"] == "REVIEW",
        "image_id"
    ]
)

actual_ids = set(second["image_id"])

missing_ids = expected_ids - actual_ids
unexpected_ids = actual_ids - expected_ids

print("\n--- SECOND-STAGE COVERAGE ---")

print("Expected review records:", len(expected_ids))
print("Actual review records:", len(actual_ids))
print("Missing IDs:", len(missing_ids))
print("Unexpected IDs:", len(unexpected_ids))

if missing_ids or unexpected_ids:

    print("Missing:", sorted(missing_ids))
    print("Unexpected:", sorted(unexpected_ids))

    raise ValueError(
        "Second-stage review coverage mismatch."
    )

print("Second-stage coverage check: PASSED")

# ============================================================
# 7. VERIFY ORIGINAL CLASS CONSISTENCY
# ============================================================

class_check = first[
    ["image_id", "original_class"]
].merge(
    second[["image_id", "original_class"]],
    on="image_id",
    suffixes=("_first", "_second"),
    validate="one_to_one"
)

class_mismatch = class_check[
    class_check["original_class_first"]
    != class_check["original_class_second"]
]

if not class_mismatch.empty:

    print(class_mismatch)

    raise ValueError(
        "Original class mismatch between review stages."
    )

print("Original class consistency: PASSED")

# ============================================================
# 8. MERGE FIRST AND SECOND-STAGE DECISIONS
# ============================================================

first = first.rename(
    columns={
        "decision": "first_decision",
        "suggested_class": "first_suggested_class",
        "reason": "first_reason",
        "source_review_file": "first_review_file"
    }
)

second = second.rename(
    columns={
        "final_decision": "second_decision",
        "suggested_class": "second_suggested_class",
        "final_notes": "second_reason",
        "source_review_file": "second_review_file"
    }
)

merged = first.merge(
    second[
        [
            "image_id",
            "second_decision",
            "second_suggested_class",
            "second_reason",
            "second_review_file"
        ]
    ],
    on="image_id",
    how="left",
    validate="one_to_one"
)

merged = merged.fillna("")

# ============================================================
# 9. RESOLVE FINAL DECISIONS
# ============================================================

merged["final_decision"] = merged["first_decision"]

merged["final_suggested_class"] = (
    merged["first_suggested_class"]
)

merged["final_reason"] = merged["first_reason"]

merged["decision_source"] = "first_stage"

review_mask = merged["first_decision"] == "REVIEW"

merged.loc[
    review_mask, "final_decision"
] = merged.loc[review_mask, "second_decision"]

merged.loc[
    review_mask, "final_suggested_class"
] = merged.loc[review_mask, "second_suggested_class"]

merged.loc[
    review_mask, "final_reason"
] = merged.loc[review_mask, "second_reason"]

merged.loc[
    review_mask, "decision_source"
] = "second_stage"

# ============================================================
# 10. ASSIGN FINAL CLASS LABELS
# ============================================================

merged["final_class"] = merged["original_class"]

relabel_mask = merged["final_decision"] == "RELABEL"
remove_mask = merged["final_decision"] == "REMOVE"

merged.loc[
    relabel_mask, "final_class"
] = merged.loc[
    relabel_mask, "final_suggested_class"
]

merged.loc[remove_mask, "final_class"] = ""

merged["include_in_cleaned_dataset"] = (
    merged["final_decision"].isin(["KEEP", "RELABEL"])
)

# ============================================================
# 11. VALIDATE FINAL LABELS
# ============================================================

valid_classes = set(first["original_class"])

if len(valid_classes) != 10:
    raise ValueError("Expected exactly 10 landmark classes.")

invalid_labels = merged[
    merged["include_in_cleaned_dataset"]
    & ~merged["final_class"].isin(valid_classes)
]

if not invalid_labels.empty:

    print(
        invalid_labels[
            ["image_id", "original_class", "final_class"]
        ]
    )

    raise ValueError("Invalid final class labels detected.")

invalid_relabels = merged[
    relabel_mask
    & (merged["original_class"] == merged["final_class"])
]

if not invalid_relabels.empty:
    raise ValueError("RELABEL records contain unchanged labels.")

unresolved = merged[
    ~merged["final_decision"].isin(valid_final)
]

if not unresolved.empty:
    raise ValueError("Unresolved review decisions remain.")

if len(merged) != len(first):
    raise ValueError("Record count changed during merging.")

print("\nFinal label validation: PASSED")
print("Unresolved decisions:", len(unresolved))

# ============================================================
# 12. GENERATE FINAL STATISTICS
# ============================================================

decision_summary = (
    merged["final_decision"]
    .value_counts()
    .reindex(["KEEP", "REMOVE", "RELABEL"], fill_value=0)
    .rename_axis("decision")
    .reset_index(name="count")
)

decision_summary["percentage"] = (
    decision_summary["count"] / len(merged) * 100
).round(2)

class_summary = pd.crosstab(
    merged["original_class"],
    merged["final_decision"]
).reindex(
    columns=["KEEP", "REMOVE", "RELABEL"],
    fill_value=0
)

class_summary["TOTAL"] = class_summary.sum(axis=1)

class_distribution = pd.DataFrame({

    "original_count":
        merged["original_class"].value_counts(),

    "cleaned_count":
        merged.loc[
            merged["include_in_cleaned_dataset"],
            "final_class"
        ].value_counts()

}).fillna(0).astype(int)

class_distribution["difference"] = (
    class_distribution["cleaned_count"]
    - class_distribution["original_count"]
)

class_distribution["retention_percentage"] = (
    class_distribution["cleaned_count"]
    / class_distribution["original_count"] * 100
).round(2)

# ============================================================
# 13. SAVE OUTPUT FILES
# ============================================================

merged = merged.sort_values("image_id")

merged.to_csv(
    OUTPUT_DIR / "final_london_review_decisions.csv",
    index=False
)

decision_summary.to_csv(
    OUTPUT_DIR / "final_decision_summary.csv",
    index=False
)

class_summary.to_csv(
    OUTPUT_DIR / "final_class_decision_summary.csv"
)

class_distribution.to_csv(
    OUTPUT_DIR / "final_class_distribution.csv",
    index_label="landmark_class"
)

merged.loc[relabel_mask.reindex(merged.index)].to_csv(
    OUTPUT_DIR / "final_relabelled_images.csv",
    index=False
)

merged.loc[remove_mask.reindex(merged.index)].to_csv(
    OUTPUT_DIR / "final_removed_images.csv",
    index=False
)

# ============================================================
# 14. PRINT FINAL RESULTS
# ============================================================

total = len(merged)

accepted = int(
    merged["include_in_cleaned_dataset"].sum()
)

removed = total - accepted

print("\n" + "=" * 70)
print("FINAL DECISION SUMMARY")
print("=" * 70)

print(decision_summary.to_string(index=False))

print("\n--- CLASS-WISE DECISIONS ---")
print(class_summary.to_string())

print("\n--- ORIGINAL VS CLEANED CLASS DISTRIBUTION ---")
print(class_distribution.to_string())

print("\n--- FINAL DATASET SUMMARY ---")

print("Original images:", total)
print("Accepted images:", accepted)
print("Excluded images:", removed)
print("Retention percentage:", round(accepted / total * 100, 2))
print("Exclusion percentage:", round(removed / total * 100, 2))
print("Unresolved images:", len(unresolved))

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(" -", file.name)

print("\n" + "=" * 70)
print("STEP 4.7.1 COMPLETED SUCCESSFULLY")
print("=" * 70)