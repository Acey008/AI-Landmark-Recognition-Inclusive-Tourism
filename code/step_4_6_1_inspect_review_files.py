# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:34:54 2026

@author: Samsung
"""


# ============================================================
# STEP 4.6.1 - INSPECT REVIEW FILES AND IMAGE MAPPING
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

PROCESSED_DIR = PROJECT_DIR / "processed_data"

REVIEW_DIR = PROCESSED_DIR / "label_cleaning"

print("=" * 75)
print("STEP 4.6.1 - INSPECT REVIEW FILES AND IMAGE MAPPING")
print("=" * 75)

# ============================================================
# 2. CHECK PROJECT DIRECTORIES
# ============================================================

for folder in [PROJECT_DIR, PROCESSED_DIR, REVIEW_DIR]:

    if not folder.is_dir():

        raise FileNotFoundError(
            f"Directory not found: {folder}"
        )

    print(f"Directory found: {folder}")

# ============================================================
# 3. INSPECT REQUIRED REVIEW FILES
# ============================================================

required_files = [
    "master_label_review.csv",
    "validated_label_review.csv",
    "uncertain_images_review.csv",
    "proposed_relabel_images.csv",
    "proposed_remove_images.csv"
]

review_data = {}

for filename in required_files:

    file_path = REVIEW_DIR / filename

    print("\n" + "=" * 75)
    print(f"FILE: {filename}")
    print("=" * 75)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    review_data[filename] = df

    print(f"Total records: {len(df)}")

    print("\nAvailable columns:")

    for number, column in enumerate(df.columns, start=1):

        print(f"{number}. {column}")

    print("\nFirst two records:")

    print(df.head(2).to_string(index=False))

# ============================================================
# 4. SEARCH FOR MANIFEST AND IMAGE INDEX FILES
# ============================================================

print("\n" + "=" * 75)
print("SEARCHING FOR IMAGE MANIFEST AND INDEX FILES")
print("=" * 75)

keywords = [
    "manifest",
    "index",
    "mapping",
    "inventory",
    "image_list",
    "review"
]

candidate_files = []

for csv_file in sorted(PROCESSED_DIR.rglob("*.csv")):

    filename = csv_file.name.lower()

    if any(word in filename for word in keywords):

        candidate_files.append(csv_file)

print(f"\nCandidate CSV files: {len(candidate_files)}")

mapping_candidates = []

# ============================================================
# 5. IDENTIFY POTENTIAL IMAGE MAPPING COLUMNS
# ============================================================

for csv_file in candidate_files:

    try:

        sample_df = pd.read_csv(
            csv_file,
            nrows=3,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

        columns = sample_df.columns.tolist()

        path_columns = [
            col for col in columns
            if any(
                word in col.lower()
                for word in [
                    "path",
                    "filename",
                    "file_name",
                    "filepath",
                    "relative",
                    "absolute"
                ]
            )
        ]

        id_columns = [
            col for col in columns
            if col.lower() == "id"
            or col.lower().endswith("_id")
            or col.lower() == "imageid"
        ]

        if path_columns:

            mapping_candidates.append({
                "file": str(csv_file),
                "path_columns": ", ".join(path_columns),
                "id_columns": ", ".join(id_columns),
                "all_columns": ", ".join(columns)
            })

            print("\n" + "-" * 75)

            print(
                "File:",
                csv_file.relative_to(PROJECT_DIR)
            )

            print("Path columns:", path_columns)

            print("ID columns:", id_columns)

            print("All columns:", columns)

            display_columns = list(
                dict.fromkeys(id_columns + path_columns)
            )

            print("\nSample mapping records:")

            print(
                sample_df[display_columns]
                .head(2)
                .to_string(index=False)
            )

    except Exception as error:

        print(
            f"\nCould not inspect {csv_file.name}: {error}"
        )

# ============================================================
# 6. VERIFY REVIEW RECORD COUNTS
# ============================================================

print("\n" + "=" * 75)
print("REVIEW RECORD COUNT VERIFICATION")
print("=" * 75)

expected_counts = {
    "master_label_review.csv": 1764,
    "validated_label_review.csv": 1764,
    "uncertain_images_review.csv": 219,
    "proposed_relabel_images.csv": 173,
    "proposed_remove_images.csv": 294
}

count_issues = 0

for filename, expected in expected_counts.items():

    actual = len(review_data[filename])

    status = "PASS" if actual == expected else "CHECK"

    if actual != expected:

        count_issues += 1

    print(
        f"{filename:35s} "
        f"Expected: {expected:4d} "
        f"Actual: {actual:4d} "
        f"{status}"
    )

# ============================================================
# 7. SAVE IMAGE MAPPING INSPECTION REPORT
# ============================================================

report_df = pd.DataFrame(
    mapping_candidates,
    columns=[
        "file",
        "path_columns",
        "id_columns",
        "all_columns"
    ]
)

output_file = (
    REVIEW_DIR / "image_mapping_inspection.csv"
)

report_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 8. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FINAL IMAGE MAPPING INSPECTION REPORT")
print("=" * 75)

print(f"Required review files loaded : {len(review_data)}")

print(f"Candidate CSV files found    : {len(candidate_files)}")

print(f"Potential image mapping files: {len(mapping_candidates)}")

print(f"Record count issues          : {count_issues}")

print(f"\nReport saved to:\n{output_file}")

if count_issues == 0 and mapping_candidates:

    print("\nSTATUS: INSPECTION PASSED")

else:

    print("\nSTATUS: FURTHER CHECKING REQUIRED")

print("\nOriginal dataset images remain unchanged.")

print("Original review decisions remain unchanged.")

print("Actual image ID-to-path verification is pending.")

print("\n" + "=" * 75)
print("STEP 4.6.1 COMPLETED")
print("=" * 75)
