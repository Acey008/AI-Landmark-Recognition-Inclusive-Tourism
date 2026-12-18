# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:56:03 2026

@author: Samsung
"""


# ============================================================
# STEP 4.8.1 - REVIEW DATASET INTEGRITY AUDIT RESULTS
# Spyder 6 - Windows
# ============================================================

from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

AUDIT_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "remaining_dataset_audit"
)

print("=" * 70)
print("STEP 4.8.1 - REVIEW DATASET INTEGRITY AUDIT")
print("=" * 70)


# ============================================================
# 2. LOAD AUDIT REPORTS
# ============================================================

def load_report(filename):

    path = AUDIT_DIR / filename

    if not path.is_file():

        raise FileNotFoundError(
            f"Report not found:\n{path}"
        )

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


overall = load_report(
    "13_overall_audit_summary.csv"
)

dataset = load_report(
    "10_dataset_summary.csv"
)

quality = load_report(
    "11_image_quality_summary.csv"
)

duplicates = load_report(
    "04_exact_duplicate_groups.csv"
)

cross_split = load_report(
    "05_cross_split_duplicates.csv"
)

cross_dataset = load_report(
    "06_cross_dataset_duplicates.csv"
)

cross_class = load_report(
    "07_cross_class_duplicates.csv"
)

failed = load_report(
    "03_failed_images.csv"
)

quality_flags = load_report(
    "09_image_quality_flags.csv"
)

coverage = load_report(
    "19_class_coverage_report.csv"
)

distribution = load_report(
    "12_class_split_distribution.csv"
)

print("\nAll audit reports loaded successfully.")


# ============================================================
# 3. OVERALL AUDIT SUMMARY
# ============================================================

print("\n--- OVERALL AUDIT SUMMARY ---")

print(
    overall.to_string(index=False)
)


# ============================================================
# 4. DATASET INTEGRITY SUMMARY
# ============================================================

print("\n--- DATASET INTEGRITY SUMMARY ---")

print(
    dataset.to_string(index=False)
)


# ============================================================
# 5. IMAGE QUALITY SUMMARY
# ============================================================

print("\n--- IMAGE QUALITY SUMMARY ---")

print(
    quality.to_string(index=False)
)


# ============================================================
# 6. FAILED IMAGE REVIEW
# ============================================================

print("\n--- FAILED IMAGE REVIEW ---")

print("Failed images:", len(failed))

if failed.empty:

    print("No failed images detected.")

else:

    columns = [
        "audit_id",
        "dataset",
        "split",
        "class",
        "error"
    ]

    columns = [
        col for col in columns
        if col in failed.columns
    ]

    print(
        failed[columns].to_string(index=False)
    )


# ============================================================
# 7. EXACT DUPLICATE REVIEW
# ============================================================

print("\n--- EXACT DUPLICATE REVIEW ---")

print(
    "Total duplicate groups:",
    duplicates["duplicate_group"].nunique()
)

print(
    "Images involved:",
    len(duplicates)
)

if not duplicates.empty:

    print("\nDuplicate images by dataset:")

    print(
        duplicates["dataset"].value_counts()
    )

    print("\nDuplicate review priorities:")

    print(
        duplicates.groupby("review_priority")[
            "duplicate_group"
        ].nunique()
    )

    print("\nDuplicate group sizes:")

    group_sizes = duplicates.groupby(
        "duplicate_group"
    ).size()

    print(
        group_sizes.value_counts().sort_index()
    )

else:

    print("No exact duplicates detected.")


# ============================================================
# 8. CROSS-SPLIT DATA LEAKAGE REVIEW
# ============================================================

print("\n--- CROSS-SPLIT DUPLICATES ---")

print(
    "Cross-split duplicate groups:",
    cross_split["duplicate_group"].nunique()
)

print(
    "Images involved:",
    len(cross_split)
)

if not cross_split.empty:

    print(
        cross_split[
            [
                "duplicate_group",
                "audit_id",
                "dataset",
                "split",
                "class"
            ]
        ].to_string(index=False)
    )

else:

    print("No exact cross-split duplicates.")


# ============================================================
# 9. CROSS-DATASET DUPLICATE REVIEW
# ============================================================

print("\n--- CROSS-DATASET DUPLICATES ---")

print(
    "Cross-dataset duplicate groups:",
    cross_dataset["duplicate_group"].nunique()
)

print(
    "Images involved:",
    len(cross_dataset)
)

if not cross_dataset.empty:

    print(
        cross_dataset[
            [
                "duplicate_group",
                "audit_id",
                "dataset",
                "split",
                "class"
            ]
        ].to_string(index=False)
    )

else:

    print("No exact cross-dataset duplicates.")


# ============================================================
# 10. CROSS-CLASS DUPLICATE REVIEW
# ============================================================

print("\n--- CROSS-CLASS DUPLICATES ---")

print(
    "Cross-class duplicate groups:",
    cross_class["duplicate_group"].nunique()
)

print(
    "Images involved:",
    len(cross_class)
)

if not cross_class.empty:

    print(
        cross_class[
            [
                "duplicate_group",
                "audit_id",
                "dataset",
                "split",
                "class"
            ]
        ].to_string(index=False)
    )

else:

    print("No exact cross-class duplicates.")


# ============================================================
# 11. IMAGE QUALITY FLAGS
# ============================================================

print("\n--- IMAGE QUALITY FLAGS ---")

print(
    "Total flagged images:",
    len(quality_flags)
)

if not quality_flags.empty:

    print("\nQuality flags by dataset:")

    print(
        quality_flags["dataset"].value_counts()
    )

    print("\nQuality flag combinations:")

    print(
        quality_flags[
            "quality_flag_reason"
        ].value_counts()
    )

    print("\nIndividual quality flag counts:")

    individual_flags = (
        quality_flags["quality_flag_reason"]
        .str.split(";")
        .explode()
        .str.strip()
    )

    print(
        individual_flags.value_counts()
    )

else:

    print("No image quality flags detected.")


# ============================================================
# 12. CLASS COVERAGE REVIEW
# ============================================================

print("\n--- CLASS COVERAGE REVIEW ---")

print(
    coverage.to_string(index=False)
)

coverage_warnings = coverage[
    coverage["coverage_status"] != "PASSED"
]

print(
    "\nClass coverage warnings:",
    len(coverage_warnings)
)


# ============================================================
# 13. DATASET SPLIT DISTRIBUTION
# ============================================================

print("\n--- DATASET SPLIT DISTRIBUTION ---")

distribution["image_count"] = pd.to_numeric(
    distribution["image_count"],
    errors="raise"
)

split_summary = pd.pivot_table(

    distribution,

    index="dataset",

    columns="split",

    values="image_count",

    aggfunc="sum",

    fill_value=0

)

split_summary["total"] = (
    split_summary.sum(axis=1)
)

print(split_summary.to_string())


# ============================================================
# 14. DETERMINE NEXT ACTION
# ============================================================

duplicate_groups = (
    duplicates["duplicate_group"].nunique()
)

print("\n--- REQUIRED NEXT ACTIONS ---")

if len(failed) > 0:

    print(
        "REVIEW REQUIRED: Failed images."
    )

if duplicate_groups > 0:

    print(
        "REVIEW REQUIRED: Exact duplicate groups."
    )

if not cross_split.empty:

    print(
        "HIGH PRIORITY: Cross-split data leakage."
    )

if not cross_dataset.empty:

    print(
        "HIGH PRIORITY: Cross-dataset duplication."
    )

if not cross_class.empty:

    print(
        "CRITICAL: Conflicting class labels."
    )

if not quality_flags.empty:

    print(
        "REVIEW REQUIRED: Image quality flags."
    )

if not coverage_warnings.empty:

    print(
        "REVIEW REQUIRED: Missing class coverage."
    )

if (
    failed.empty
    and duplicates.empty
    and quality_flags.empty
    and coverage_warnings.empty
):

    print(
        "No exact integrity issues detected."
    )

print(
    "\nNear-duplicate leakage assessment "
    "is still required for the remaining datasets."
)


# ============================================================
# 15. SAVE REVIEW SUMMARY
# ============================================================

review_summary = pd.DataFrame({

    "metric": [

        "Failed images",

        "Exact duplicate groups",

        "Images in duplicate groups",

        "Cross-split duplicate groups",

        "Cross-dataset duplicate groups",

        "Cross-class duplicate groups",

        "Quality-flagged images",

        "Class coverage warnings"

    ],

    "value": [

        len(failed),

        duplicate_groups,

        len(duplicates),

        cross_split[
            "duplicate_group"
        ].nunique(),

        cross_dataset[
            "duplicate_group"
        ].nunique(),

        cross_class[
            "duplicate_group"
        ].nunique(),

        len(quality_flags),

        len(coverage_warnings)

    ]

})

output_path = (
    AUDIT_DIR
    / "21_integrity_review_summary.csv"
)

review_summary.to_csv(

    output_path,

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 16. FINAL COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.8.1 COMPLETED SUCCESSFULLY")

print("=" * 70)

print(
    review_summary.to_string(index=False)
)

print("\nReview summary saved to:")

print(output_path)

print("\nNo images were deleted.")

print("No images were modified.")

print("No dataset splits were changed.")

print("=" * 70)
