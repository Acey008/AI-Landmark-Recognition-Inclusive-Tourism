# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 22:55:45 2026

@author: Samsung
"""


# =====================================================
# STEP 4.3.2 - TOWER OF LONDON LABEL REVIEW
# =====================================================

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

REVIEW_DIR = (
    PROJECT_DIR / "processed_data" / "label_cleaning"
)

REVIEW_FILE = (
    REVIEW_DIR / "tower_of_london_review_decisions.csv"
)

MASTER_FILE = REVIEW_DIR / "manual_label_review.csv"

print("=" * 60)
print("STEP 4.3.2: TOWER OF LONDON LABEL REVIEW")
print("=" * 60)

# -----------------------------------------------------
# 1. Check required files
# -----------------------------------------------------

if not REVIEW_FILE.exists():
    raise FileNotFoundError(REVIEW_FILE)

if not MASTER_FILE.exists():
    raise FileNotFoundError(MASTER_FILE)

review_df = pd.read_csv(REVIEW_FILE)
master_df = pd.read_csv(MASTER_FILE)

# -----------------------------------------------------
# 2. Validate required columns
# -----------------------------------------------------

required_columns = [
    "image_id",
    "batch",
    "original_class",
    "decision",
    "suggested_class",
    "reason"
]

missing_columns = [
    col for col in required_columns
    if col not in review_df.columns
]

assert not missing_columns, (
    f"Missing columns: {missing_columns}"
)

# -----------------------------------------------------
# 3. Validate image IDs and class
# -----------------------------------------------------

expected_ids = set(range(1365, 1565))

assert len(review_df) == 200, (
    "Expected exactly 200 review records."
)

assert review_df["image_id"].is_unique, (
    "Duplicate image IDs detected."
)

assert set(review_df["image_id"]) == expected_ids, (
    "Missing or unexpected image IDs."
)

assert review_df["original_class"].eq(
    "tower_of_london"
).all(), "Incorrect original class."

# -----------------------------------------------------
# 4. Validate review decisions
# -----------------------------------------------------

valid_decisions = {
    "KEEP", "RELABEL", "REMOVE", "REVIEW"
}

assert review_df["decision"].isin(
    valid_decisions
).all(), "Invalid review decisions."

relabel_df = review_df[
    review_df["decision"] == "RELABEL"
]

valid_classes = set(master_df["Class"].dropna())

assert relabel_df["suggested_class"].isin(
    valid_classes
).all(), "Invalid suggested landmark class."

# -----------------------------------------------------
# 5. Verify against master review sheet
# -----------------------------------------------------

tower_master = master_df[
    master_df["Class"] == "tower_of_london"
]

assert len(tower_master) == 200, (
    "Unexpected Tower of London master record count."
)

assert set(tower_master["Image_ID"]) == expected_ids, (
    "Review IDs do not match master sheet."
)

# -----------------------------------------------------
# 6. Display review summary
# -----------------------------------------------------

print("\n========== REVIEW SUMMARY ==========")

print(review_df["decision"].value_counts())

print("\n========== RELABEL SUMMARY ==========")

print(relabel_df["suggested_class"].value_counts())

total_images = len(review_df)

keep_count = (
    review_df["decision"] == "KEEP"
).sum()

retention_rate = keep_count / total_images * 100

print(f"\nTotal images: {total_images}")

print(
    f"Provisional retention rate: "
    f"{retention_rate:.2f}%"
)

# -----------------------------------------------------
# 7. Display uncertain images
# -----------------------------------------------------

uncertain_df = review_df[
    review_df["decision"] == "REVIEW"
]

print("\n========== FURTHER REVIEW ==========")

print(
    uncertain_df[
        ["image_id", "reason"]
    ].to_string(index=False)
)

# -----------------------------------------------------
# 8. Completion
# -----------------------------------------------------

print("\n========== MASTER REVIEW SHEET ==========")

print(f"Total master records: {len(master_df)}")

print("\n" + "=" * 60)

print("TOWER OF LONDON REVIEW VALIDATION COMPLETED")
print("All 200 image decisions validated.")
print("Original dataset remains unchanged.")
print("Master review sheet remains unchanged.")

print("=" * 60)
