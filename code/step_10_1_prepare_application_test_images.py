# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 11:31:21 2026

@author: Samsung
"""

from pathlib import Path
import shutil
import pandas as pd

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

manifest = pd.read_csv(
    PROJECT / "processed_data"
    / "model_training"
    / "training_manifest.csv"
)

OUTPUT = PROJECT / "application_test_images"

OUTPUT.mkdir(exist_ok=True)

ids = [
    "AUDIT_000037",
    "AUDIT_000097",
    "AUDIT_000059",
    "AUDIT_000139",
    "AUDIT_012977"
]

selected = manifest[
    manifest["audit_id"].isin(ids)
].copy()

london = manifest[
    (manifest["dataset"] == "london_landmarks")
    & (manifest["model_split"] == "test")
    & (manifest["model_label"] == "tower_bridge")
]

if london.empty:

    london = manifest[
        (manifest["dataset"] == "london_landmarks")
        & (manifest["model_split"] == "test")
    ]

if not london.empty:

    selected = pd.concat(
        [selected, london.head(1)],
        ignore_index=True
    )

for _, row in selected.iterrows():

    source = Path(row["resolved_path"])

    destination = OUTPUT / (
        f"{row['audit_id']}_"
        f"{row['model_label']}"
        f"{source.suffix}"
    )

    if source.is_file():

        shutil.copy2(source, destination)

        print("Copied:", destination.name)

    else:

        print("Missing:", source)

print("\nAPPLICATION TEST IMAGES PREPARED")
print("Output folder:", OUTPUT)