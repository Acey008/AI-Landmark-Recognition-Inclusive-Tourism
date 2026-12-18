# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 17:02:09 2026

@author: Samsung
"""


# ============================================================
# STEP 4.8.2
# EXACT DUPLICATE AND IMAGE QUALITY VERIFICATION
# Spyder 6 - Windows
# ============================================================

from pathlib import Path
import textwrap

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

import matplotlib.pyplot as plt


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

OUTPUT_DIR = (
    AUDIT_DIR
    / "manual_verification"
)

DUPLICATE_DIR = (
    OUTPUT_DIR
    / "duplicate_contact_sheets"
)

QUALITY_DIR = (
    OUTPUT_DIR
    / "quality_contact_sheets"
)

FAILED_DIR = (
    OUTPUT_DIR
    / "failed_image_review"
)

for folder in [
    OUTPUT_DIR,
    DUPLICATE_DIR,
    QUALITY_DIR,
    FAILED_DIR
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

DPI = 200

DUPLICATE_IMAGES_PER_SHEET = 8

QUALITY_IMAGES_PER_SHEET = 12

THUMBNAIL_SIZE = (500, 400)

SHOW_PLOTS = False

plt.rcParams["font.family"] = "DejaVu Sans"

print("=" * 70)
print("STEP 4.8.2 - DUPLICATE AND QUALITY VERIFICATION")
print("=" * 70)


# ============================================================
# 2. LOAD AUDIT REPORTS
# ============================================================

def load_csv(filename):

    path = AUDIT_DIR / filename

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

    print(
        f"Loaded: {filename} | "
        f"Records: {len(data)}"
    )

    return data


duplicates = load_csv(
    "04_exact_duplicate_groups.csv"
)

quality_flags = load_csv(
    "09_image_quality_flags.csv"
)

failed = load_csv(
    "03_failed_images.csv"
)

coverage = load_csv(
    "19_class_coverage_report.csv"
)

overall = load_csv(
    "13_overall_audit_summary.csv"
)

readable = load_csv(
    "02_readable_images_manifest.csv"
)


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

def validate_columns(
    data,
    required,
    name
):

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:

        raise ValueError(
            f"{name} missing columns: {missing}\n"
            f"Available columns: "
            f"{data.columns.tolist()}"
        )


validate_columns(

    duplicates,

    [
        "duplicate_group",
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path",
        "review_priority",
        "cross_split",
        "cross_dataset",
        "cross_class"
    ],

    "Duplicate report"

)

validate_columns(

    quality_flags,

    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path",
        "width",
        "height",
        "brightness",
        "contrast",
        "quality_flag_reason"
    ],

    "Quality report"

)

validate_columns(

    failed,

    [
        "audit_id",
        "resolved_path",
        "error"
    ],

    "Failed image report"

)

validate_columns(

    readable,

    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path"
    ],

    "Readable image manifest"

)

if readable["audit_id"].duplicated().any():

    raise ValueError(
        "Duplicate audit IDs in readable manifest."
    )

if duplicates["audit_id"].duplicated().any():

    raise ValueError(
        "Duplicate audit IDs in duplicate report."
    )

if quality_flags["audit_id"].duplicated().any():

    raise ValueError(
        "Duplicate audit IDs in quality report."
    )

valid_ids = set(readable["audit_id"])

for name, data in [
    ("Duplicate report", duplicates),
    ("Quality report", quality_flags)
]:

    unknown_ids = (
        set(data["audit_id"]) - valid_ids
    )

    if unknown_ids:

        raise ValueError(
            f"{name} contains unknown audit IDs."
        )

print("\nColumn and identity validation: PASSED")


# ============================================================
# 4. PRINT INITIAL REVIEW STATISTICS
# ============================================================

print("\n--- INITIAL REVIEW STATISTICS ---")

print(
    "Readable images:",
    len(readable)
)

print(
    "Exact duplicate groups:",
    duplicates["duplicate_group"].nunique()
)

print(
    "Images involved in duplicates:",
    len(duplicates)
)

print(
    "Quality-flagged images:",
    len(quality_flags)
)

print(
    "Failed images:",
    len(failed)
)

print("\n--- OVERALL AUDIT RESULTS ---")

print(
    overall.to_string(index=False)
)


# ============================================================
# 5. NORMALISE REVIEW PRIORITIES
# ============================================================

PRIORITY_ORDER = {

    "CRITICAL": 0,
    "HIGH": 1,
    "NORMAL": 2

}

duplicates["review_priority"] = (

    duplicates["review_priority"]
    .str.strip()
    .str.upper()

)

duplicates["priority_order"] = (

    duplicates["review_priority"]
    .map(PRIORITY_ORDER)
    .fillna(3)

)

duplicates = duplicates.sort_values(

    [
        "priority_order",
        "duplicate_group",
        "dataset",
        "split",
        "audit_id"
    ]

).reset_index(drop=True)


# ============================================================
# 6. CREATE DUPLICATE GROUP SUMMARY
# ============================================================

def is_true(value):

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes"
    }


group_records = []

for group_id, group in duplicates.groupby(
    "duplicate_group",
    sort=False
):

    group_records.append({

        "duplicate_group": group_id,

        "group_size": len(group),

        "review_priority":
            group["review_priority"].iloc[0],

        "datasets": "; ".join(
            sorted(group["dataset"].unique())
        ),

        "splits": "; ".join(
            sorted(group["split"].unique())
        ),

        "classes": "; ".join(
            sorted(group["class"].unique())
        ),

        "cross_split": any(
            group["cross_split"].apply(is_true)
        ),

        "cross_dataset": any(
            group["cross_dataset"].apply(is_true)
        ),

        "cross_class": any(
            group["cross_class"].apply(is_true)
        ),

        "audit_ids": "; ".join(
            group["audit_id"]
        )

    })

group_columns = [

    "duplicate_group",
    "group_size",
    "review_priority",
    "datasets",
    "splits",
    "classes",
    "cross_split",
    "cross_dataset",
    "cross_class",
    "audit_ids"

]

group_summary = pd.DataFrame(
    group_records,
    columns=group_columns
)

group_summary.to_csv(

    OUTPUT_DIR
    / "01_duplicate_group_summary.csv",

    index=False,
    encoding="utf-8-sig"

)

print("\n--- DUPLICATE GROUP PRIORITIES ---")

if not group_summary.empty:

    print(
        group_summary[
            "review_priority"
        ].value_counts()
    )

else:

    print("No duplicate groups detected.")


# ============================================================
# 7. SAFE IMAGE LOADING
# ============================================================

def load_thumbnail(path):

    try:

        path = Path(path)

        with Image.open(path) as image:

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            image.thumbnail(
                THUMBNAIL_SIZE,
                Image.Resampling.LANCZOS
            )

            return image.copy(), ""

    except Exception as error:

        return None, str(error)


def wrap_text(value, width=42):

    return textwrap.fill(
        str(value),
        width=width
    )


# ============================================================
# 8. CONTACT SHEET SAVE FUNCTION
# ============================================================

def save_contact_sheet(fig, path):

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    if SHOW_PLOTS:

        plt.show()

    plt.close(fig)


# ============================================================
# 9. PREPARE DUPLICATE REVIEW TEMPLATE
# ============================================================

duplicate_review = duplicates.drop(

    columns=["priority_order"],

    errors="ignore"

).copy()

duplicate_review["review_decision"] = ""

duplicate_review["corrected_class"] = ""

duplicate_review["review_reason"] = ""

duplicate_review["contact_sheet"] = ""

# Allowed review decisions:
#
# KEEP
# EXCLUDE
# RELABEL
# REVIEW_REQUIRED
#
# No automatic decisions are applied.


# ============================================================
# 10. GENERATE DUPLICATE CONTACT SHEETS
# ============================================================

print("\n--- GENERATING DUPLICATE CONTACT SHEETS ---")

duplicate_sheet_count = 0

duplicate_sheet_paths = []

thumbnail_errors = []

for group_id, group in tqdm(

    duplicates.groupby(
        "duplicate_group",
        sort=False
    ),

    total=duplicates[
        "duplicate_group"
    ].nunique(),

    desc="Duplicate groups"

):

    priority = group[
        "review_priority"
    ].iloc[0]

    group = group.reset_index(drop=True)

    for start in range(

        0,

        len(group),

        DUPLICATE_IMAGES_PER_SHEET

    ):

        batch = group.iloc[

            start:
            start + DUPLICATE_IMAGES_PER_SHEET

        ]

        part = (
            start // DUPLICATE_IMAGES_PER_SHEET
        ) + 1

        duplicate_sheet_count += 1

        filename = (

            f"{priority}_{group_id}_"

            f"part_{part:03d}.png"

        )

        sheet_path = DUPLICATE_DIR / filename

        columns = 2

        rows = (
            len(batch) + columns - 1
        ) // columns

        fig, axes = plt.subplots(

            rows,

            columns,

            figsize=(12, rows * 4.5),

            squeeze=False

        )

        fig.suptitle(

            f"Exact Duplicate Review\n"

            f"{group_id} | {priority} | "

            f"Group size: {len(group)} | "

            f"Part {part}",

            fontsize=15,

            fontweight="bold"

        )

        axes = axes.ravel()

        for ax in axes:

            ax.axis("off")

        for position, (_, row) in enumerate(
            batch.iterrows()
        ):

            ax = axes[position]

            image, error = load_thumbnail(
                row["resolved_path"]
            )

            if image is not None:

                ax.imshow(image)

            else:

                ax.text(

                    0.5,
                    0.5,

                    "IMAGE UNAVAILABLE",

                    ha="center",
                    va="center",

                    color="red",

                    transform=ax.transAxes

                )

                thumbnail_errors.append({

                    "audit_id": row["audit_id"],

                    "resolved_path":
                        row["resolved_path"],

                    "error": error

                })

            title = (

                f"ID: {row['audit_id']}\n"

                f"{row['dataset']} | "

                f"{row['split']}\n"

                f"Class: {row['class']}"

            )

            ax.set_title(
                wrap_text(title, 45),
                fontsize=10
            )

            duplicate_review.loc[

                duplicate_review["audit_id"]
                == row["audit_id"],

                "contact_sheet"

            ] = filename

        save_contact_sheet(
            fig,
            sheet_path
        )

        duplicate_sheet_paths.append(
            sheet_path
        )

print(
    "Duplicate contact sheets generated:",
    duplicate_sheet_count
)


# ============================================================
# 11. PREPARE QUALITY REVIEW TEMPLATE
# ============================================================

quality_review = quality_flags.copy()

quality_review["review_decision"] = ""

quality_review["corrected_class"] = ""

quality_review["review_reason"] = ""

quality_review["contact_sheet"] = ""

# Quality review decisions:
#
# KEEP
# EXCLUDE
# RELABEL
# REVIEW_REQUIRED
#
# Darkness alone is not a reason
# to exclude a valid nighttime image.


# ============================================================
# 12. SORT QUALITY-FLAGGED IMAGES
# ============================================================

quality_review = quality_review.sort_values(

    [
        "dataset",
        "quality_flag_reason",
        "split",
        "audit_id"
    ]

).reset_index(drop=True)

quality_sheet_count = 0

quality_sheet_paths = []


# ============================================================
# 13. GENERATE QUALITY CONTACT SHEETS
# ============================================================

print("\n--- GENERATING QUALITY CONTACT SHEETS ---")

for dataset_name, dataset_rows in tqdm(

    quality_review.groupby(
        "dataset",
        sort=False
    ),

    total=quality_review["dataset"].nunique(),

    desc="Quality review datasets"

):

    dataset_rows = dataset_rows.reset_index(
        drop=True
    )

    for start in range(

        0,

        len(dataset_rows),

        QUALITY_IMAGES_PER_SHEET

    ):

        batch = dataset_rows.iloc[

            start:
            start + QUALITY_IMAGES_PER_SHEET

        ]

        quality_sheet_count += 1

        filename = (

            f"quality_{dataset_name}_"

            f"sheet_{quality_sheet_count:03d}.png"

        )

        sheet_path = QUALITY_DIR / filename

        columns = 3

        rows = (
            len(batch) + columns - 1
        ) // columns

        fig, axes = plt.subplots(

            rows,

            columns,

            figsize=(15, rows * 4.5),

            squeeze=False

        )

        fig.suptitle(

            f"Image Quality Review\n"

            f"{dataset_name} | "

            f"Sheet {quality_sheet_count:03d}",

            fontsize=15,

            fontweight="bold"

        )

        axes = axes.ravel()

        for ax in axes:

            ax.axis("off")

        for position, (_, row) in enumerate(
            batch.iterrows()
        ):

            ax = axes[position]

            image, error = load_thumbnail(
                row["resolved_path"]
            )

            if image is not None:

                ax.imshow(image)

            else:

                ax.text(

                    0.5,
                    0.5,

                    "IMAGE UNAVAILABLE",

                    ha="center",
                    va="center",

                    color="red",

                    transform=ax.transAxes

                )

                thumbnail_errors.append({

                    "audit_id": row["audit_id"],

                    "resolved_path":
                        row["resolved_path"],

                    "error": error

                })

            title = (

                f"ID: {row['audit_id']}\n"

                f"{row['class']} | "

                f"{row['split']}\n"

                f"{row['width']} x "

                f"{row['height']} pixels\n"

                f"Brightness: "

                f"{row['brightness']}\n"

                f"{row['quality_flag_reason']}"

            )

            ax.set_title(

                wrap_text(title, 38),

                fontsize=9

            )

            quality_review.loc[

                quality_review["audit_id"]
                == row["audit_id"],

                "contact_sheet"

            ] = filename

        save_contact_sheet(
            fig,
            sheet_path
        )

        quality_sheet_paths.append(
            sheet_path
        )

print(

    "Quality contact sheets generated:",

    quality_sheet_count

)


# ============================================================
# 14. PREPARE FAILED IMAGE REVIEW
# ============================================================

failed_review = failed.copy()

failed_review["review_decision"] = ""

failed_review["review_reason"] = ""

# Failed image decisions:
#
# RECHECK
# EXCLUDE
#
# A repaired image must pass a new
# integrity audit before inclusion.


# ============================================================
# 15. CLASS COVERAGE WARNING REPORT
# ============================================================

coverage_warnings = coverage[

    coverage["coverage_status"] != "PASSED"

].copy()

coverage_warnings.to_csv(

    OUTPUT_DIR
    / "05_class_coverage_warnings.csv",

    index=False,

    encoding="utf-8-sig"

)

print(

    "\nClass coverage warnings:",

    len(coverage_warnings)

)


# ============================================================
# 16. SAVE REVIEW TEMPLATES SAFELY
# ============================================================

def save_review_template(
    data,
    path,
    identity_columns
):

    if path.exists():

        existing = pd.read_csv(

            path,

            dtype=str,

            keep_default_na=False,

            encoding="utf-8-sig"

        )

        if all(

            col in existing.columns

            for col in identity_columns

        ):

            old_ids = existing[
                identity_columns
            ].astype(str).sort_values(
                identity_columns
            ).reset_index(drop=True)

            new_ids = data[
                identity_columns
            ].astype(str).sort_values(
                identity_columns
            ).reset_index(drop=True)

            if old_ids.equals(new_ids):

                decision_columns = [

                    "review_decision",

                    "corrected_class",

                    "review_reason"

                ]

                for column in decision_columns:

                    if (

                        column in existing.columns

                        and column in data.columns

                    ):

                        old_values = existing.set_index(

                            identity_columns

                        )[column]

                        data[column] = (

                            data.set_index(
                                identity_columns
                            ).index.map(old_values)

                        )

                print(
                    "Existing decisions preserved:",
                    path.name
                )

            else:

                raise ValueError(

                    f"Existing review identities "
                    f"have changed:\n{path}\n"

                    "Back up the existing review "
                    "before generating a new one."

                )

        else:

            raise ValueError(
                f"Existing review schema mismatch: "
                f"{path}"
            )

    data.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"

    )

    print(

        f"SAVED: {path.name} | "

        f"Records: {len(data)}"

    )


duplicate_review_path = (

    OUTPUT_DIR

    / "02_exact_duplicate_review.csv"

)

quality_review_path = (

    OUTPUT_DIR

    / "03_image_quality_review.csv"

)

failed_review_path = (

    FAILED_DIR

    / "04_failed_image_review.csv"

)

save_review_template(

    duplicate_review,

    duplicate_review_path,

    [
        "duplicate_group",
        "audit_id",
        "resolved_path",
        "sha256",
        "pixel_sha256"
    ]

)

save_review_template(

    quality_review,

    quality_review_path,

    [
        "audit_id",
        "resolved_path",
        "sha256",
        "quality_flag_reason"
    ]

)

save_review_template(

    failed_review,

    failed_review_path,

    [
        "audit_id",
        "resolved_path",
        "error"
    ]

)


# ============================================================
# 17. SAVE THUMBNAIL ERROR REPORT
# ============================================================

thumbnail_error_report = pd.DataFrame(

    thumbnail_errors,

    columns=[

        "audit_id",

        "resolved_path",

        "error"

    ]

)

thumbnail_error_report.to_csv(

    OUTPUT_DIR
    / "06_contact_sheet_errors.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 18. IDENTIFY OVERLAPPING REVIEW IMAGES
# ============================================================

duplicate_ids = set(
    duplicates["audit_id"]
)

quality_ids = set(
    quality_flags["audit_id"]
)

overlap_ids = (
    duplicate_ids & quality_ids
)

overlap_review = readable[

    readable["audit_id"].isin(overlap_ids)

].copy()

overlap_review.to_csv(

    OUTPUT_DIR
    / "07_overlapping_review_images.csv",

    index=False,

    encoding="utf-8-sig"

)

print(

    "\nImages requiring both duplicate "

    "and quality review:",

    len(overlap_ids)

)


# ============================================================
# 19. CREATE OVERALL VERIFICATION SUMMARY
# ============================================================

summary = pd.DataFrame({

    "metric": [

        "Readable images",

        "Exact duplicate groups",

        "Images in duplicate groups",

        "Critical duplicate groups",

        "High priority duplicate groups",

        "Normal duplicate groups",

        "Quality-flagged images",

        "Failed images",

        "Overlapping review images",

        "Unique readable images requiring review",

        "Duplicate contact sheets",

        "Quality contact sheets",

        "Total contact sheets",

        "Contact sheet errors",

        "Class coverage warnings"

    ],

    "value": [

        len(readable),

        len(group_summary),

        len(duplicates),

        int(

            group_summary[
                "review_priority"
            ].eq("CRITICAL").sum()

        ),

        int(

            group_summary[
                "review_priority"
            ].eq("HIGH").sum()

        ),

        int(

            group_summary[
                "review_priority"
            ].eq("NORMAL").sum()

        ),

        len(quality_flags),

        len(failed),

        len(overlap_ids),

        len(duplicate_ids | quality_ids),

        duplicate_sheet_count,

        quality_sheet_count,

        duplicate_sheet_count
        + quality_sheet_count,

        len(thumbnail_error_report),

        len(coverage_warnings)

    ]

})

summary.to_csv(

    OUTPUT_DIR
    / "08_manual_verification_summary.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 20. VERIFY GENERATED CONTACT SHEETS
# ============================================================

all_sheet_paths = (

    duplicate_sheet_paths

    + quality_sheet_paths

)

verified_sheets = 0

for path in all_sheet_paths:

    if not path.is_file():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        image.verify()

    verified_sheets += 1

if verified_sheets != (

    duplicate_sheet_count

    + quality_sheet_count

):

    raise ValueError(
        "Contact sheet count mismatch."
    )


# ============================================================
# 21. VERIFY SAVED REVIEW TEMPLATES
# ============================================================

review_files = [

    (
        duplicate_review_path,
        len(duplicates)
    ),

    (
        quality_review_path,
        len(quality_flags)
    ),

    (
        failed_review_path,
        len(failed)
    )

]

for path, expected_count in review_files:

    saved = pd.read_csv(

        path,

        dtype=str,

        keep_default_na=False,

        encoding="utf-8-sig"

    )

    if len(saved) != expected_count:

        raise ValueError(

            f"Review count mismatch: "

            f"{path.name}"

        )

    print(

        "VERIFIED:",

        path.name

    )


# ============================================================
# 22. SAVE TEXT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "09_manual_verification_report.txt"

)

report_lines = [

    "=" * 70,

    "STEP 4.8.2 - MANUAL VERIFICATION PREPARATION",

    "=" * 70,

    "",

    summary.to_string(index=False),

    "",

    "REVIEW GUIDELINES",

    "",

    "1. Review critical duplicate groups first.",

    "2. Review cross-split and cross-dataset groups.",

    "3. Verify conflicting class labels visually.",

    "4. Preserve independent evaluation samples.",

    "5. Resolve duplicate groups consistently.",

    "6. Do not exclude valid nighttime images",

    "   solely because of low brightness.",

    "7. Review unreadable images separately.",

    "8. Resolve overlapping review decisions.",

    "9. Do not move images between dataset splits.",

    "10. No automatic exclusions were applied.",

    "",

    "LIMITATIONS",

    "",

    "Contact sheets use reduced-resolution previews.",

    "Original images may require closer inspection.",

    "Exact duplicate detection does not identify",

    "all perceptual near-duplicates.",

    "",

    "No original image files were modified.",

    "No original image files were deleted.",

    "",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)


# ============================================================
# 23. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.8.2 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- MANUAL VERIFICATION SUMMARY ---")

print(
    summary.to_string(index=False)
)

print("\nVerified contact sheets:", verified_sheets)

print("Review template verification: PASSED")

if thumbnail_errors:

    print(
        "WARNING: Some thumbnails could not "
        "be loaded. Review the error report."
    )

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nNo original images were deleted.")

print("No original images were modified.")

print("No dataset splits were changed.")

print("\nManual verification decisions are pending.")

print("=" * 70)
