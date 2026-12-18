# -*- coding: utf-8 -*-
"""
Created on Mon Dec 14 22:22:48 2026

@author: Samsung
"""

# ==========================================
# STEP 4.3.1: TOWER BRIDGE LABEL REVIEW
# ==========================================

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

REVIEW_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "label_cleaning"
)

DECISION_FILE = (
    REVIEW_DIR
    / "tower_bridge_review_decisions.csv"
)

MASTER_FILE = (
    REVIEW_DIR
    / "manual_label_review.csv"
)

print("=" * 50)
print("STEP 4.3.1: TOWER BRIDGE LABEL REVIEW")
print("=" * 50)

# ------------------------------------------
# 1. Check required files
# ------------------------------------------

if not DECISION_FILE.exists():
    raise FileNotFoundError(
        f"Decision file not found:\n{DECISION_FILE}"
    )

if not MASTER_FILE.exists():
    raise FileNotFoundError(
        f"Master review file not found:\n{MASTER_FILE}"
    )

# ------------------------------------------
# 2. Load review files
# ------------------------------------------

decisions = pd.read_csv(DECISION_FILE)
master = pd.read_csv(MASTER_FILE)

# ------------------------------------------
# 3. Validate Tower Bridge decisions
# ------------------------------------------

assert len(decisions) == 200, (
    "Expected exactly 200 image records."
)

assert decisions["image_id"].is_unique, (
    "Duplicate image IDs detected."
)

assert set(decisions["image_id"]) == set(
    range(1165, 1365)
), "Image IDs do not match the expected range."

valid_actions = {
    "KEEP",
    "RELABEL",
    "REMOVE",
    "REVIEW"
}

assert decisions["decision"].isin(
    valid_actions
).all(), "Invalid review decision detected."

# ------------------------------------------
# 4. Display review summary
# ------------------------------------------

print("\n========== REVIEW SUMMARY ==========")

print(
    decisions["decision"]
    .value_counts()
    .to_string()
)

print("\n========== RELABEL SUMMARY ==========")

relabelled = decisions[
    decisions["decision"] == "RELABEL"
]

print(
    relabelled["suggested_class"]
    .value_counts()
    .to_string()
)

# ------------------------------------------
# 5. Calculate label quality
# ------------------------------------------

total = len(decisions)

correct = (
    decisions["decision"] == "KEEP"
).sum()

retention_rate = correct / total * 100

print("\nTotal images:", total)

print(
    f"Provisional retention rate: "
    f"{retention_rate:.2f}%"
)

# ------------------------------------------
# 6. Inspect master review structure
# ------------------------------------------

print("\n========== MASTER REVIEW SHEET ==========")

print("Total master records:", len(master))

print("\nMaster review columns:")

for column in master.columns:
    print(column)

print("\nFirst three records:")

print(master.head(3).to_string(index=False))

# ------------------------------------------
# 7. Completion
# ------------------------------------------

print("\n" + "=" * 50)

print("TOWER BRIDGE REVIEW VALIDATION COMPLETED")

print("All 200 image decisions validated.")

print("Original dataset remains unchanged.")

print("Master review sheet remains unchanged.")

print("=" * 50)