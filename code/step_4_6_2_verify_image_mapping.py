# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:36:46 2026

@author: Samsung
"""


# ============================================================
# STEP 4.6.2 - IMAGE ID-TO-FILE-PATH VERIFICATION
# London Landmark Classification and Verification Project
# ============================================================

from pathlib import Path
import pandas as pd
import re
from PIL import Image

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED_DIR = PROJECT_DIR / "processed_data"
REVIEW_DIR = PROCESSED_DIR / "label_cleaning"

VALIDATED_FILE = REVIEW_DIR / "validated_label_review.csv"
INSPECTION_FILE = REVIEW_DIR / "image_mapping_inspection.csv"

EXPECTED_COUNT = 1764

print("=" * 75)
print("STEP 4.6.2 - IMAGE ID-TO-FILE-PATH VERIFICATION")
print("=" * 75)

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def read_csv(path):

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def normalize_id(value):

    value = str(value).strip()

    if re.fullmatch(r"\d+(\.0+)?", value):
        return str(int(float(value)))

    return value


def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_id_column(df):

    priorities = [
        "reviewid",
        "imageid",
        "id"
    ]

    for target in priorities:

        matches = [
            col for col in df.columns
            if normalize_column(col) == target
        ]

        if len(matches) == 1:
            return matches[0]

    return None


def resolve_image_path(value):

    value = str(value).strip()

    if not value:
        return None

    path = Path(value)

    if path.is_absolute():

        candidates = [path]

    else:

        candidates = [
            PROJECT_DIR / path,
            PROCESSED_DIR / path,
            PROJECT_DIR / "data" / path,
            PROJECT_DIR / "dataset" / path,
            PROJECT_DIR / "datasets" / path
        ]

    existing = {
        str(candidate.resolve())
        for candidate in candidates
        if candidate.is_file()
    }

    if len(existing) == 1:
        return next(iter(existing))

    return None


# ============================================================
# 3. LOAD VALIDATED REVIEW DATA
# ============================================================

review_df = read_csv(VALIDATED_FILE)

review_id_column = find_id_column(review_df)

if review_id_column is None:

    raise ValueError(
        "Could not identify the review ID column. "
        f"Available columns: {review_df.columns.tolist()}"
    )

review_df["verified_id"] = (
    review_df[review_id_column].apply(normalize_id)
)

if len(review_df) != EXPECTED_COUNT:

    raise ValueError("Unexpected review record count.")

if review_df["verified_id"].duplicated().any():

    raise ValueError("Duplicate review IDs detected.")

if review_df["verified_id"].eq("").any():

    raise ValueError("Empty review IDs detected.")

expected_ids = set(review_df["verified_id"])

print(f"\nReview records loaded: {len(review_df)}")
print(f"Unique review IDs: {len(expected_ids)}")
print(f"Review ID column: {review_id_column}")

# ============================================================
# 4. DISCOVER POTENTIAL MAPPING FILES
# ============================================================

inspection_df = read_csv(INSPECTION_FILE)

candidate_files = {
    Path(value)
    for value in inspection_df["file"]
    if str(value).strip()
}

candidate_files.add(VALIDATED_FILE)

print("\n" + "=" * 75)
print("CHECKING POTENTIAL IMAGE MAPPING FILES")
print("=" * 75)

valid_mappings = []
candidate_reports = []

for file_path in sorted(candidate_files):

    if not file_path.is_file():
        continue

    try:

        df = read_csv(file_path)

        id_column = find_id_column(df)

        if id_column is None:
            continue

        df["_mapping_id"] = (
            df[id_column].apply(normalize_id)
        )

        matched_df = df[
            df["_mapping_id"].isin(expected_ids)
        ].copy()

        matched_ids = set(matched_df["_mapping_id"])

        if matched_ids != expected_ids:
            continue

        if matched_df["_mapping_id"].duplicated().any():
            continue

        path_columns = [
            col for col in df.columns
            if any(
                word in col.lower()
                for word in [
                    "path",
                    "filename",
                    "file_name"
                ]
            )
        ]

        for path_column in path_columns:

            mapped_paths = matched_df[
                path_column
            ].apply(resolve_image_path)

            resolved_count = mapped_paths.notna().sum()

            candidate_reports.append({
                "source_file": str(file_path),
                "id_column": id_column,
                "path_column": path_column,
                "matched_ids": len(matched_ids),
                "resolved_paths": resolved_count
            })

            print("\nFile:", file_path.name)
            print("ID column:", id_column)
            print("Path column:", path_column)
            print("Matched IDs:", len(matched_ids))
            print("Resolved paths:", resolved_count)

            if resolved_count == EXPECTED_COUNT:

                mapping = dict(zip(
                    matched_df["_mapping_id"],
                    mapped_paths
                ))

                valid_mappings.append({
                    "source": str(file_path),
                    "path_column": path_column,
                    "mapping": mapping
                })

    except Exception as error:

        print(f"\nCould not inspect {file_path.name}")
        print(error)

# ============================================================
# 5. SAVE CANDIDATE MAPPING REPORT
# ============================================================

candidate_report_file = (
    REVIEW_DIR / "mapping_candidate_report.csv"
)

pd.DataFrame(
    candidate_reports,
    columns=[
        "source_file",
        "id_column",
        "path_column",
        "matched_ids",
        "resolved_paths"
    ]
).to_csv(
    candidate_report_file,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 6. VERIFY MAPPING CONSISTENCY
# ============================================================

if not valid_mappings:

    raise ValueError(
        "No complete image mapping was found. "
        "Check mapping_candidate_report.csv."
    )

reference_mapping = valid_mappings[0]["mapping"]

for candidate in valid_mappings[1:]:

    if candidate["mapping"] != reference_mapping:

        raise ValueError(
            "Conflicting image mappings detected. "
            "Manual source verification is required."
        )

print("\nComplete mapping candidates:", len(valid_mappings))
print("Complete candidate mappings agree.")

review_df["verified_image_path"] = (
    review_df["verified_id"].map(reference_mapping)
)

# ============================================================
# 7. VERIFY IMAGE FILES
# ============================================================

print("\n" + "=" * 75)
print("VERIFYING ORIGINAL IMAGE FILES")
print("=" * 75)

issues = []

image_widths = []
image_heights = []
image_formats = []
image_statuses = []

for number, (_, row) in enumerate(
    review_df.iterrows(),
    start=1
):

    image_id = row["verified_id"]
    image_path = Path(row["verified_image_path"])

    width = None
    height = None
    image_format = None
    status = "PASS"

    try:

        if not image_path.is_file():

            raise FileNotFoundError(
                "Original image file not found."
            )

        with Image.open(image_path) as img:

            width, height = img.size
            image_format = img.format

            img.verify()

        # Reopen and decode the image.

        with Image.open(image_path) as img:

            img.load()

    except Exception as error:

        status = "FAIL"

        issues.append({
            "image_id": image_id,
            "image_path": str(image_path),
            "issue": str(error)
        })

    image_widths.append(width)
    image_heights.append(height)
    image_formats.append(image_format)
    image_statuses.append(status)

    if number % 100 == 0 or number == EXPECTED_COUNT:

        print(
            f"Verified {number}/{EXPECTED_COUNT} images"
        )

review_df["image_width"] = image_widths
review_df["image_height"] = image_heights
review_df["image_format"] = image_formats
review_df["image_verification_status"] = image_statuses

# ============================================================
# 8. CHECK DUPLICATE IMAGE PATHS
# ============================================================

duplicate_paths = review_df[
    review_df["verified_image_path"].duplicated(
        keep=False
    )
].copy()

for _, row in duplicate_paths.iterrows():

    issues.append({
        "image_id": row["verified_id"],
        "image_path": row["verified_image_path"],
        "issue": "Multiple review IDs share one image path"
    })

# ============================================================
# 9. SAVE VERIFICATION REPORTS
# ============================================================

issues_df = pd.DataFrame(
    issues,
    columns=[
        "image_id",
        "image_path",
        "issue"
    ]
)

issues_file = REVIEW_DIR / "image_mapping_issues.csv"

issues_df.to_csv(
    issues_file,
    index=False,
    encoding="utf-8-sig"
)

mapping_file = REVIEW_DIR / "verified_image_mapping.csv"

# Save the verified mapping only if all checks pass.

if len(issues_df) == 0:

    review_df.to_csv(
        mapping_file,
        index=False,
        encoding="utf-8-sig"
    )

else:

    review_df.to_csv(
        REVIEW_DIR / "image_mapping_pending.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 10. FINAL VERIFICATION REPORT
# ============================================================

passed_images = (
    review_df["image_verification_status"] == "PASS"
).sum()

failed_images = (
    review_df["image_verification_status"] == "FAIL"
).sum()

print("\n" + "=" * 75)
print("FINAL IMAGE MAPPING VERIFICATION REPORT")
print("=" * 75)

print(f"Expected images          : {EXPECTED_COUNT}")
print(f"Review records           : {len(review_df)}")
print(f"Unique review IDs        : {len(expected_ids)}")

print(
    f"Unique image paths       : "
    f"{review_df['verified_image_path'].nunique()}"
)

print(f"Readable images          : {passed_images}")
print(f"Failed image checks      : {failed_images}")
print(f"Duplicate path records   : {len(duplicate_paths)}")
print(f"Total verification issues: {len(issues_df)}")

print("\nMapping source:")
print(valid_mappings[0]["source"])

print("\nGenerated output files:")
print("- mapping_candidate_report.csv")
print("- image_mapping_issues.csv")

if len(issues_df) == 0:

    print("- verified_image_mapping.csv")

    print("\nSTATUS: IMAGE PATH VERIFICATION PASSED")

else:

    print("- image_mapping_pending.csv")

    print("\nSTATUS: FURTHER INVESTIGATION REQUIRED")

print("\nOriginal dataset images remain unchanged.")
print("Original review decisions remain unchanged.")
print("Visual ID-to-image correspondence still needs confirmation.")

print("\n" + "=" * 75)
print("STEP 4.6.2 COMPLETED")
print("=" * 75)
