# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:38:02 2026

@author: Samsung
"""


# ============================================================
# STEP 4.7.6
# GENERATE NORMAL-PRIORITY DUPLICATE REVIEW SHEETS
# ============================================================

from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps, ImageDraw
from tqdm import tqdm


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

AUDIT_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "cleaned_dataset"
    / "near_duplicate_audit"
)

INPUT_PATH = (
    AUDIT_DIR
    / "03_all_duplicate_candidates.csv"
)

OUTPUT_DIR = (
    AUDIT_DIR
    / "normal_review_contact_sheets"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PAIRS_PER_SHEET = 6

THUMB_WIDTH = 300
THUMB_HEIGHT = 210

print("=" * 70)
print("STEP 4.7.6 - NORMAL-PRIORITY DUPLICATE REVIEW")
print("=" * 70)


# ============================================================
# 2. LOAD DUPLICATE CANDIDATES
# ============================================================

if not INPUT_PATH.is_file():
    raise FileNotFoundError(INPUT_PATH)

candidates = pd.read_csv(
    INPUT_PATH,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

required_columns = [
    "pair_id",
    "image_id_a",
    "image_id_b",
    "class_a",
    "class_b",
    "split_a",
    "split_b",
    "path_a",
    "path_b",
    "phash_distance",
    "dhash_distance",
    "similarity_level",
    "review_priority"
]

missing_columns = [
    column
    for column in required_columns
    if column not in candidates.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

normal_candidates = candidates[
    candidates["review_priority"]
    .str.strip()
    .str.upper()
    .eq("NORMAL")
].copy()

normal_candidates = (
    normal_candidates
    .sort_values("pair_id")
    .reset_index(drop=True)
)

print("\nTotal candidate pairs:", len(candidates))

print(
    "Normal-priority pairs:",
    len(normal_candidates)
)

if len(normal_candidates) != 12:
    raise ValueError(
        "Expected 12 normal-priority pairs. "
        f"Found {len(normal_candidates)}."
    )


# ============================================================
# 3. IMAGE THUMBNAIL FUNCTIONS
# ============================================================

def load_thumbnail(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as image:

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        image.thumbnail(
            (THUMB_WIDTH, THUMB_HEIGHT),
            Image.Resampling.LANCZOS
        )

        return image.copy()


def paste_thumbnail(canvas, image, x, y):

    x_offset = (
        THUMB_WIDTH - image.width
    ) // 2

    y_offset = (
        THUMB_HEIGHT - image.height
    ) // 2

    canvas.paste(
        image,
        (x + x_offset, y + y_offset)
    )


# ============================================================
# 4. GENERATE CONTACT SHEETS
# ============================================================

sheet_width = 700
row_height = 305
header_height = 45

generated_sheets = []

for start in tqdm(
    range(
        0,
        len(normal_candidates),
        PAIRS_PER_SHEET
    ),
    desc="Creating normal review sheets"
):

    batch = normal_candidates.iloc[
        start:start + PAIRS_PER_SHEET
    ]

    sheet_number = (
        start // PAIRS_PER_SHEET + 1
    )

    sheet_height = (
        header_height
        + len(batch) * row_height
    )

    canvas = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (15, 12),
        f"London Normal Duplicate Review - "
        f"Sheet {sheet_number:03d}",
        fill="black"
    )

    for position, (_, row) in enumerate(
        batch.iterrows()
    ):

        y = (
            header_height
            + position * row_height
        )

        draw.rectangle(
            [
                5,
                y,
                sheet_width - 5,
                y + row_height - 5
            ],
            outline="gray",
            width=1
        )

        draw.text(
            (15, y + 8),
            f"{row['pair_id']} | NORMAL | "
            f"{row['similarity_level']}",
            fill="black"
        )

        image_a = load_thumbnail(
            row["path_a"]
        )

        image_b = load_thumbnail(
            row["path_b"]
        )

        paste_thumbnail(
            canvas,
            image_a,
            20,
            y + 30
        )

        paste_thumbnail(
            canvas,
            image_b,
            375,
            y + 30
        )

        draw.text(
            (20, y + 245),
            f"A: {row['image_id_a']} | "
            f"{row['split_a']}",
            fill="black"
        )

        draw.text(
            (20, y + 262),
            row["class_a"][:45],
            fill="black"
        )

        draw.text(
            (375, y + 245),
            f"B: {row['image_id_b']} | "
            f"{row['split_b']}",
            fill="black"
        )

        draw.text(
            (375, y + 262),
            row["class_b"][:45],
            fill="black"
        )

        draw.text(
            (20, y + 282),
            f"pHash distance: "
            f"{row['phash_distance']} | "
            f"dHash distance: "
            f"{row['dhash_distance']}",
            fill="black"
        )

    sheet_path = (
        OUTPUT_DIR
        / f"normal_review_sheet_"
          f"{sheet_number:03d}.png"
    )

    canvas.save(sheet_path)

    generated_sheets.append(sheet_path)

    print("\nSAVED:", sheet_path.name)


# ============================================================
# 5. SAVE NORMAL CANDIDATE REPORT
# ============================================================

report_path = (
    OUTPUT_DIR
    / "normal_priority_candidates.csv"
)

normal_candidates.to_csv(
    report_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nSAVED:", report_path.name)


# ============================================================
# 6. VERIFY GENERATED OUTPUTS
# ============================================================

for sheet_path in generated_sheets:

    with Image.open(sheet_path) as image:
        image.verify()

expected_sheets = (
    len(normal_candidates)
    + PAIRS_PER_SHEET - 1
) // PAIRS_PER_SHEET

if len(generated_sheets) != expected_sheets:

    raise ValueError(
        "Contact sheet count mismatch."
    )

saved_report = pd.read_csv(
    report_path,
    dtype=str,
    keep_default_na=False
)

if len(saved_report) != len(normal_candidates):

    raise ValueError(
        "Saved report count mismatch."
    )


# ============================================================
# 7. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print(
    "NORMAL-PRIORITY REVIEW SHEETS "
    "GENERATED SUCCESSFULLY"
)

print("=" * 70)

print("Total candidate pairs:", len(candidates))

print("Priority pairs already reviewed: 26")

print(
    "Normal pairs awaiting review:",
    len(normal_candidates)
)

print(
    "Contact sheets generated:",
    len(generated_sheets)
)

print("CSV reports generated: 1")

print("Output verification: PASSED")

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nNo original images were modified.")

print("=" * 70)
