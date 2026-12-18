# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 17:21:26 2026

@author: Samsung
"""


# ============================================================
# STEP 4.8.2.3 - APPLY FINAL QUALITY VERIFICATION DECISIONS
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

REVIEW_DIR = AUDIT_DIR / "manual_verification"

OUTPUT_DIR = AUDIT_DIR / "quality_verified_dataset"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_READABLE = 13000
EXPECTED_QUALITY_FLAGS = 27
EXPECTED_FAILED = 1
EXPECTED_FINAL = 12998

print("=" * 70)
print("STEP 4.8.2.3 - APPLY FINAL QUALITY DECISIONS")
print("=" * 70)


# ============================================================
# 2. SAFE CSV LOADING
# ============================================================

def load_csv(path, required_columns):

    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    data = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    data.columns = (
        data.columns
        .str.strip()
        .str.lower()
    )

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name} missing columns: {missing}\n"
            f"Available columns: {data.columns.tolist()}"
        )

    print(
        f"Loaded: {path.name} | "
        f"Records: {len(data)}"
    )

    return data


# ============================================================
# 3. LOAD REQUIRED REPORTS
# ============================================================

readable = load_csv(

    AUDIT_DIR
    / "02_readable_images_manifest.csv",

    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path"
    ]

)

quality = load_csv(

    REVIEW_DIR
    / "03_image_quality_review.csv",

    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "quality_flag_reason",
        "resolved_path"
    ]

)

failed = load_csv(

    REVIEW_DIR
    / "failed_image_review"
    / "04_failed_image_review.csv",

    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path",
        "error"
    ]

)

coverage = load_csv(

    REVIEW_DIR
    / "05_class_coverage_warnings.csv",

    [
        "dataset",
        "split",
        "expected_classes",
        "present_classes",
        "missing_classes",
        "coverage_status"
    ]

)

duplicates = load_csv(

    AUDIT_DIR
    / "04_exact_duplicate_groups.csv",

    ["duplicate_group"]

)


# ============================================================
# 4. VALIDATE INPUT COUNTS
# ============================================================

expected_counts = [

    ("Readable images", readable, EXPECTED_READABLE),

    ("Quality flags", quality, EXPECTED_QUALITY_FLAGS),

    ("Failed images", failed, EXPECTED_FAILED)

]

for name, data, expected in expected_counts:

    if len(data) != expected:

        raise ValueError(
            f"{name}: expected {expected}, "
            f"found {len(data)}."
        )

if not duplicates.empty:

    raise ValueError(
        "Exact duplicates require resolution "
        "before continuing."
    )

if len(coverage) != 2:

    raise ValueError(
        "Class coverage warnings have changed."
    )

print("\nInput count validation: PASSED")


# ============================================================
# 5. VALIDATE IMAGE IDENTITIES
# ============================================================

for name, data in [

    ("Readable manifest", readable),

    ("Quality review", quality),

    ("Failed review", failed)

]:

    data["audit_id"] = (
        data["audit_id"].str.strip()
    )

    if data["audit_id"].eq("").any():

        raise ValueError(
            f"{name} contains empty audit IDs."
        )

    if data["audit_id"].duplicated().any():

        raise ValueError(
            f"{name} contains duplicate audit IDs."
        )

readable_ids = set(readable["audit_id"])

quality_ids = set(quality["audit_id"])

failed_ids = set(failed["audit_id"])

if not quality_ids.issubset(readable_ids):

    raise ValueError(
        "Some quality review IDs are missing "
        "from the readable manifest."
    )

if failed_ids & readable_ids:

    raise ValueError(
        "Failed images are unexpectedly present "
        "in the readable manifest."
    )

if failed_ids & quality_ids:

    raise ValueError(
        "Failed and quality review IDs overlap."
    )

print("Image identity validation: PASSED")


# ============================================================
# 6. DEFINE MANUAL QUALITY DECISIONS
# ============================================================

quality_decisions = {

    # European landmarks - Sheet 001

    "AUDIT_000975": (
        "KEEP",
        "Recognisable nighttime landmark."
    ),

    "AUDIT_000977": (
        "KEEP",
        "Visible palace architecture."
    ),

    "AUDIT_001336": (
        "KEEP",
        "Visible illuminated cathedral features."
    ),

    "AUDIT_002250": (
        "KEEP",
        "Visible castle structure."
    ),

    "AUDIT_002315": (
        "KEEP",
        "Recognisable illuminated bridge."
    ),

    "AUDIT_002316": (
        "KEEP",
        "Visible bridge arches."
    ),

    "AUDIT_002327": (
        "KEEP",
        "Visible nighttime bridge features."
    ),

    "AUDIT_002929": (
        "KEEP",
        "Recognisable illuminated Eiffel Tower."
    ),

    "AUDIT_003024": (
        "KEEP",
        "Visible Eiffel Tower structure."
    ),

    "AUDIT_003062": (
        "EXCLUDE",
        "Extreme darkness and insufficient "
        "distinguishable landmark structure."
    ),

    "AUDIT_003072": (
        "KEEP",
        "Useful illuminated landmark features."
    ),

    "AUDIT_003168": (
        "KEEP",
        "Visible illuminated museum architecture."
    ),

    # European landmarks - Sheet 002

    "AUDIT_005177": (
        "KEEP",
        "Visible Reichstag architecture."
    ),

    "AUDIT_006111": (
        "KEEP",
        "Recognisable illuminated basilica."
    ),

    "AUDIT_006842": (
        "KEEP",
        "Recognisable TV Tower structure."
    ),

    "AUDIT_006844": (
        "KEEP",
        "Visible illuminated TV Tower."
    ),

    # London landmarks - Sheet 003

    "AUDIT_008309": (
        "KEEP",
        "Recognisable illuminated London Eye."
    ),

    "AUDIT_008326": (
        "KEEP",
        "Useful nighttime London Eye photograph."
    ),

    # Negative training - Sheet 004

    "AUDIT_009159": (
        "KEEP",
        "Valid non-landmark butterfly ornament."
    ),

    "AUDIT_009290": (
        "KEEP",
        "Valid butterfly image."
    ),

    "AUDIT_010755": (
        "KEEP",
        "Valid non-landmark butterfly image."
    ),

    "AUDIT_011004": (
        "KEEP",
        "Valid non-landmark insect illustration."
    ),

    "AUDIT_009522": (
        "KEEP",
        "Visible butterfly against dark background."
    ),

    "AUDIT_011198": (
        "KEEP",
        "Visible butterfly with useful features."
    ),

    "AUDIT_012890": (
        "KEEP",
        "Recognisable black cat."
    ),

    "AUDIT_012906": (
        "KEEP",
        "Visible cat features despite darkness."
    ),

    "AUDIT_011226": (
        "EXCLUDE",
        "Completely black image with zero brightness."
    )

}


# ============================================================
# 7. DEFINE FAILED IMAGE DECISION
# ============================================================

failed_decisions = {

    "AUDIT_012960": (

        "EXCLUDE",

        "Image exceeds Pillow pixel safety "
        "threshold; excluded without disabling "
        "decompression bomb protection."

    )

}


# ============================================================
# 8. VALIDATE MANUAL DECISION COVERAGE
# ============================================================

if set(quality_decisions) != quality_ids:

    missing = quality_ids - set(quality_decisions)

    unexpected = set(quality_decisions) - quality_ids

    raise ValueError(
        f"Quality decision ID mismatch.\n"
        f"Missing: {sorted(missing)}\n"
        f"Unexpected: {sorted(unexpected)}"
    )

if set(failed_decisions) != failed_ids:

    raise ValueError(
        "Failed image decision ID mismatch."
    )

print("Manual decision coverage: PASSED")


# ============================================================
# 9. APPLY QUALITY REVIEW DECISIONS
# ============================================================

quality_final = quality.copy()

quality_final["review_decision"] = (

    quality_final["audit_id"].map(
        lambda image_id:
        quality_decisions[image_id][0]
    )

)

quality_final["review_reason"] = (

    quality_final["audit_id"].map(
        lambda image_id:
        quality_decisions[image_id][1]
    )

)

quality_final["corrected_class"] = ""

quality_final["review_status"] = "COMPLETED"

quality_final["review_type"] = "IMAGE_QUALITY"

quality_final["review_source"] = (
    "AI-assisted contact sheet review"
)

print("\n--- QUALITY REVIEW DECISIONS ---")

print(
    quality_final["review_decision"].value_counts()
)


# ============================================================
# 10. APPLY FAILED IMAGE DECISION
# ============================================================

failed_final = failed.copy()

failed_final["review_decision"] = (

    failed_final["audit_id"].map(
        lambda image_id:
        failed_decisions[image_id][0]
    )

)

failed_final["review_reason"] = (

    failed_final["audit_id"].map(
        lambda image_id:
        failed_decisions[image_id][1]
    )

)

failed_final["review_status"] = "COMPLETED"

failed_final["review_type"] = "FAILED_IMAGE"

failed_final["review_source"] = (
    "Image safety audit review"
)


# ============================================================
# 11. COMBINE ALL REVIEW DECISIONS
# ============================================================

all_decisions = pd.concat(

    [
        quality_final,
        failed_final
    ],

    ignore_index=True,
    sort=False

).fillna("")

if len(all_decisions) != 28:

    raise ValueError(
        "Expected 28 manual review decisions."
    )

if all_decisions["audit_id"].duplicated().any():

    raise ValueError(
        "Duplicate IDs in final review decisions."
    )

if not all_decisions["review_decision"].isin(
    ["KEEP", "EXCLUDE"]
).all():

    raise ValueError(
        "Invalid final review decision."
    )

keep_count = int(

    all_decisions["review_decision"]
    .eq("KEEP")
    .sum()

)

exclude_count = int(

    all_decisions["review_decision"]
    .eq("EXCLUDE")
    .sum()

)

if keep_count != 25 or exclude_count != 3:

    raise ValueError(
        "Final decision count mismatch."
    )

print("\n--- COMBINED REVIEW DECISIONS ---")

print("KEEP:", keep_count)
print("EXCLUDE:", exclude_count)


# ============================================================
# 12. IDENTIFY QUALITY EXCLUSIONS
# ============================================================

quality_excluded_ids = set(

    quality_final.loc[

        quality_final["review_decision"]
        .eq("EXCLUDE"),

        "audit_id"

    ]

)

if len(quality_excluded_ids) != 2:

    raise ValueError(
        "Expected exactly two readable exclusions."
    )

all_excluded_ids = (
    quality_excluded_ids | failed_ids
)

print("\n--- EXCLUDED IMAGE IDS ---")

for image_id in sorted(all_excluded_ids):

    print(image_id)


# ============================================================
# 13. ANNOTATE READABLE MANIFEST
# ============================================================

annotated = readable.copy()

annotated["quality_review_decision"] = (
    "NOT_FLAGGED"
)

annotated["quality_review_reason"] = ""

annotated["quality_review_status"] = (
    "NO_QUALITY_FLAG"
)

decision_lookup = (

    quality_final
    .set_index("audit_id")
    ["review_decision"]

)

reason_lookup = (

    quality_final
    .set_index("audit_id")
    ["review_reason"]

)

flagged_mask = (

    annotated["audit_id"].isin(quality_ids)

)

annotated.loc[

    flagged_mask,

    "quality_review_decision"

] = annotated.loc[

    flagged_mask,

    "audit_id"

].map(decision_lookup)

annotated.loc[

    flagged_mask,

    "quality_review_reason"

] = annotated.loc[

    flagged_mask,

    "audit_id"

].map(reason_lookup)

annotated.loc[

    flagged_mask,

    "quality_review_status"

] = "MANUALLY_REVIEWED"


# ============================================================
# 14. CREATE QUALITY-VERIFIED MANIFEST
# ============================================================

verified = annotated[

    ~annotated["audit_id"].isin(
        quality_excluded_ids
    )

].copy().reset_index(drop=True)

verified["quality_verification_status"] = (
    "PASSED"
)

verified["near_duplicate_audit_status"] = (
    "PENDING_COMBINED_ASSESSMENT"
)

if len(verified) != EXPECTED_FINAL:

    raise ValueError(
        f"Expected {EXPECTED_FINAL} images, "
        f"found {len(verified)}."
    )

if set(verified["audit_id"]) & all_excluded_ids:

    raise ValueError(
        "Excluded images remain in verified manifest."
    )

print("\nQuality-verified manifest created.")

print("Accepted images:", len(verified))


# ============================================================
# 15. CREATE EXCLUDED IMAGE MANIFEST
# ============================================================

excluded = all_decisions[

    all_decisions["review_decision"]
    .eq("EXCLUDE")

].copy().reset_index(drop=True)

excluded["exclusion_stage"] = "STEP_4_8_2_3"

if len(excluded) != 3:

    raise ValueError(
        "Excluded manifest count mismatch."
    )


# ============================================================
# 16. VERIFY ORIGINAL SPLITS AND LABELS
# ============================================================

comparison_columns = [

    "dataset",
    "split",
    "class",
    "resolved_path"

]

original_lookup = (

    readable.set_index("audit_id")
    [comparison_columns]

)

verified_lookup = (

    verified.set_index("audit_id")
    [comparison_columns]

)

expected_original = original_lookup.loc[

    verified_lookup.index

]

if not expected_original.equals(
    verified_lookup
):

    raise ValueError(
        "Original labels, paths or splits changed."
    )

print(
    "Original labels and split preservation: PASSED"
)


# ============================================================
# 17. VERIFY ACCEPTED IMAGE PATHS
# ============================================================

missing_paths = []

for image_path in verified["resolved_path"]:

    if not Path(image_path).is_file():

        missing_paths.append(image_path)

if missing_paths:

    print("\nMissing image paths:")

    for image_path in missing_paths[:20]:

        print(image_path)

    raise FileNotFoundError(
        f"{len(missing_paths)} accepted images "
        "could not be located."
    )

print("Accepted image path validation: PASSED")


# ============================================================
# 18. DATASET BEFORE AND AFTER SUMMARY
# ============================================================

dataset_summary = pd.DataFrame({

    "before_quality_cleaning":

        readable["dataset"].value_counts(),

    "after_quality_cleaning":

        verified["dataset"].value_counts()

}).fillna(0).astype(int)

dataset_summary["quality_exclusions"] = (

    dataset_summary["before_quality_cleaning"]

    - dataset_summary["after_quality_cleaning"]

)

dataset_summary.index.name = "dataset"

dataset_summary = dataset_summary.reset_index()

if dataset_summary[
    "quality_exclusions"
].sum() != 2:

    raise ValueError(
        "Dataset exclusion count mismatch."
    )

print("\n--- DATASET CLEANING SUMMARY ---")

print(
    dataset_summary.to_string(index=False)
)


# ============================================================
# 19. FINAL DATASET SPLIT DISTRIBUTION
# ============================================================

split_summary = pd.crosstab(

    verified["dataset"],

    verified["split"]

)

split_summary = split_summary.reindex(

    columns=[
        "training",
        "validation",
        "testing",
        "unseen"
    ],

    fill_value=0

)

split_summary["total"] = (

    split_summary.sum(axis=1)

)

if split_summary["total"].sum() != len(verified):

    raise ValueError(
        "Split distribution count mismatch."
    )

split_summary.index.name = "dataset"

split_summary.columns.name = None

print("\n--- QUALITY-VERIFIED SPLIT DISTRIBUTION ---")

print(split_summary.to_string())


# ============================================================
# 20. RECHECK LANDMARK CLASS COVERAGE
# ============================================================

coverage_records = []

for dataset_name in [

    "europe_landmarks",

    "london_landmarks"

]:

    dataset_rows = verified[

        verified["dataset"].eq(dataset_name)

    ]

    expected_classes = set(
        dataset_rows["class"]
    )

    if not expected_classes:

        raise ValueError(
            f"No classes found for {dataset_name}"
        )

    for split_name in [

        "training",

        "validation",

        "testing"

    ]:

        split_rows = dataset_rows[

            dataset_rows["split"].eq(split_name)

        ]

        present_classes = set(
            split_rows["class"]
        )

        missing_classes = sorted(

            expected_classes - present_classes

        )

        coverage_records.append({

            "dataset": dataset_name,

            "split": split_name,

            "expected_classes":
                len(expected_classes),

            "present_classes":
                len(present_classes),

            "missing_classes":
                "; ".join(missing_classes),

            "coverage_percentage": round(

                100 * len(present_classes)
                / len(expected_classes),

                2

            ),

            "coverage_status": (

                "PASSED"

                if not missing_classes

                else "REVIEW_REQUIRED"

            )

        })

coverage_final = pd.DataFrame(
    coverage_records
)

coverage_warnings = coverage_final[

    coverage_final["coverage_status"]
    .eq("REVIEW_REQUIRED")

].copy()

print("\n--- CLASS COVERAGE RECHECK ---")

print(
    coverage_final.to_string(index=False)
)


# ============================================================
# 21. PREPARE PENDING COVERAGE ACTIONS
# ============================================================

coverage_actions = coverage_warnings.copy()

coverage_actions["recommended_action"] = (

    "Investigate independent samples after "
    "combined near-duplicate leakage assessment."

)

coverage_actions["resolution_status"] = "PENDING"

coverage_actions["split_modified"] = "NO"


# ============================================================
# 22. OVERALL QUALITY VERIFICATION SUMMARY
# ============================================================

summary = pd.DataFrame({

    "metric": [

        "Images before integrity exclusions",

        "Readable images before quality cleaning",

        "Quality-flagged images reviewed",

        "Failed images reviewed",

        "Total manual review decisions",

        "KEEP decisions",

        "EXCLUDE decisions",

        "Readable quality exclusions",

        "Failed image exclusions",

        "Quality-verified images",

        "Remaining class coverage warnings",

        "Original images deleted",

        "Original splits modified"

    ],

    "value": [

        len(readable) + len(failed),

        len(readable),

        len(quality_final),

        len(failed_final),

        len(all_decisions),

        keep_count,

        exclude_count,

        len(quality_excluded_ids),

        len(failed_ids),

        len(verified),

        len(coverage_warnings),

        0,

        0

    ]

})


# ============================================================
# 23. SAVE ALL OUTPUT FILES
# ============================================================

outputs = {

    "01_final_quality_review_decisions.csv":
        quality_final,

    "02_final_failed_image_decisions.csv":
        failed_final,

    "03_all_final_review_decisions.csv":
        all_decisions,

    "04_quality_verified_combined_manifest.csv":
        verified,

    "05_quality_excluded_images_manifest.csv":
        excluded,

    "06_dataset_quality_cleaning_summary.csv":
        dataset_summary,

    "07_quality_verified_split_distribution.csv":
        split_summary.reset_index(),

    "08_class_coverage_recheck.csv":
        coverage_final,

    "09_pending_class_coverage_actions.csv":
        coverage_actions,

    "10_quality_verification_summary.csv":
        summary

}

print("\n--- SAVING OUTPUT FILES ---")

for filename, data in outputs.items():

    output_path = OUTPUT_DIR / filename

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
# 24. VERIFY SAVED OUTPUT FILES
# ============================================================

for filename, original_data in outputs.items():

    saved = pd.read_csv(

        OUTPUT_DIR / filename,

        dtype=str,

        keep_default_na=False,

        encoding="utf-8-sig"

    )

    if len(saved) != len(original_data):

        raise ValueError(
            f"Saved record count mismatch: "
            f"{filename}"
        )

    if saved.columns.tolist() != (
        original_data.columns.tolist()
    ):

        raise ValueError(
            f"Saved column mismatch: {filename}"
        )

print("\nOutput file verification: PASSED")


# ============================================================
# 25. SAVE FINAL TEXT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "11_quality_verification_report.txt"

)

report = [

    "=" * 70,

    "FINAL IMAGE QUALITY VERIFICATION REPORT",

    "=" * 70,

    "",

    summary.to_string(index=False),

    "",

    "DATASET SUMMARY",

    dataset_summary.to_string(index=False),

    "",

    "SPLIT DISTRIBUTION",

    split_summary.to_string(),

    "",

    "CLASS COVERAGE",

    coverage_final.to_string(index=False),

    "",

    "EXCLUDED IMAGES",

    excluded[

        [

            "audit_id",

            "dataset",

            "class",

            "review_reason"

        ]

    ].to_string(index=False),

    "",

    "LIMITATIONS AND PENDING ACTIONS",

    "",

    "Quality decisions are based on "
    "AI-assisted visual contact sheet review.",

    "Failed oversized image remains excluded.",

    "No Pillow safety limits were disabled.",

    "Original image files were preserved.",

    "Original class labels were preserved.",

    "Original dataset splits were preserved.",

    "Class coverage warnings remain pending.",

    "Combined near-duplicate assessment "
    "is still required.",

    "This is not yet the final model-ready dataset.",

    "",

    "=" * 70

]

report_path.write_text(

    "\n".join(report),

    encoding="utf-8"

)


# ============================================================
# 26. FINAL COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.8.2.3 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- FINAL VERIFICATION SUMMARY ---")

print(
    summary.to_string(index=False)
)

print("\n--- FINAL DATASET DISTRIBUTION ---")

print(split_summary.to_string())

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nCSV files generated:", len(outputs))

print("Text reports generated: 1")

print("Total output files: 11")

print("\nNo original images were deleted.")

print("No original images were modified.")

print("No dataset splits were changed.")

print("\nNEXT STEP:")

print(
    "STEP 4.8.3 - COMBINED NEAR-DUPLICATE "
    "AND DATA LEAKAGE ASSESSMENT"
)

print("=" * 70)
