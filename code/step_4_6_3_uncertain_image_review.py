# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:38:19 2026

@author: Samsung
"""


# ============================================================
# STEP 4.6.3 - SECOND-STAGE UNCERTAIN IMAGE REVIEW
# London Landmark Classification and Verification Project
# ============================================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import math
import re
import textwrap

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

REVIEW_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "label_cleaning"
)

MAPPING_FILE = (
    REVIEW_DIR / "verified_image_mapping.csv"
)

OUTPUT_DIR = (
    REVIEW_DIR / "second_stage_review"
)

CONTACT_DIR = (
    OUTPUT_DIR / "uncertain_contact_sheets"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONTACT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_TOTAL = 1764
EXPECTED_REVIEW = 219

IMAGES_PER_BATCH = 12
ROWS = 4
COLS = 3

print("=" * 75)
print("STEP 4.6.3 - SECOND-STAGE UNCERTAIN IMAGE REVIEW")
print("=" * 75)

# ============================================================
# 2. LOAD VERIFIED IMAGE MAPPING
# ============================================================

if not MAPPING_FILE.is_file():

    raise FileNotFoundError(
        f"Mapping file not found: {MAPPING_FILE}"
    )

df = pd.read_csv(
    MAPPING_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

print("\nMapping records loaded:", len(df))
print("\nAvailable columns:")
print(df.columns.tolist())

if len(df) != EXPECTED_TOTAL:

    raise ValueError(
        "Unexpected number of mapping records."
    )

# ============================================================
# 3. IDENTIFY REQUIRED COLUMNS
# ============================================================

def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_column(candidates):

    for candidate in candidates:

        for column in df.columns:

            if (
                normalize_column(column)
                == normalize_column(candidate)
            ):

                return column

    return None


id_col = find_column([
    "verified_id",
    "image_id",
    "review_id",
    "id"
])

class_col = find_column([
    "standardised_original_class",
    "standardized_original_class",
    "original_class_standardised",
    "original_class",
    "landmark_class"
])

decision_col = find_column([
    "validated_decision",
    "standardised_decision",
    "decision",
    "review_decision"
])

path_col = find_column([
    "verified_image_path"
])

notes_col = find_column([
    "notes",
    "review_notes",
    "reason",
    "comments"
])

required_columns = {
    "Image ID": id_col,
    "Original class": class_col,
    "Review decision": decision_col,
    "Image path": path_col
}

for name, column in required_columns.items():

    if column is None:

        raise ValueError(
            f"Required column not found: {name}"
        )

    print(f"{name}: {column}")

# ============================================================
# 4. EXTRACT UNCERTAIN IMAGES
# ============================================================

uncertain_df = df[
    df[decision_col]
    .str.strip()
    .str.upper()
    .eq("REVIEW")
].copy()

if len(uncertain_df) != EXPECTED_REVIEW:

    raise ValueError(
        f"Expected {EXPECTED_REVIEW} REVIEW images, "
        f"but found {len(uncertain_df)}."
    )

if uncertain_df[id_col].duplicated().any():

    raise ValueError(
        "Duplicate uncertain image IDs detected."
    )

if uncertain_df[id_col].str.strip().eq("").any():

    raise ValueError("Empty image IDs detected.")

if uncertain_df[class_col].str.strip().eq("").any():

    raise ValueError("Empty class names detected.")

uncertain_df["_numeric_id"] = pd.to_numeric(
    uncertain_df[id_col],
    errors="raise"
)

uncertain_df = uncertain_df.sort_values(
    by=[class_col, "_numeric_id"]
).reset_index(drop=True)

print("\nTotal uncertain images:", len(uncertain_df))

# ============================================================
# 5. CLASS-WISE DISTRIBUTION
# ============================================================

summary_df = (
    uncertain_df.groupby(class_col)
    .size()
    .reset_index(name="uncertain_images")
)

summary_df["contact_sheets"] = (
    summary_df["uncertain_images"]
    .apply(
        lambda count:
        math.ceil(count / IMAGES_PER_BATCH)
    )
)

print("\n" + "=" * 75)
print("UNCERTAIN IMAGE DISTRIBUTION")
print("=" * 75)

print(summary_df.to_string(index=False))

# ============================================================
# 6. GENERATE REVIEW CONTACT SHEETS
# ============================================================

generated_sheets = 0
displayed_images = 0

issues = []
sheet_records = []

for landmark, group in uncertain_df.groupby(class_col):

    group = group.reset_index(drop=True)

    safe_name = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        str(landmark)
    ).strip("_").lower()

    display_name = (
        str(landmark)
        .replace("_", " ")
        .title()
    )

    class_dir = CONTACT_DIR / safe_name

    class_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    total_batches = math.ceil(
        len(group) / IMAGES_PER_BATCH
    )

    print("\nProcessing:", display_name)
    print("Uncertain images:", len(group))
    print("Required batches:", total_batches)

    for batch in range(total_batches):

        start = batch * IMAGES_PER_BATCH
        end = start + IMAGES_PER_BATCH

        batch_df = group.iloc[start:end]

        fig, axes = plt.subplots(
            ROWS,
            COLS,
            figsize=(18, 20)
        )

        fig.patch.set_facecolor("white")

        axes = axes.flatten()

        for ax in axes:

            ax.axis("off")

        sheet_name = (
            f"{safe_name}_review_"
            f"batch_{batch + 1:02d}.png"
        )

        output_file = class_dir / sheet_name

        for position, (_, row) in enumerate(
            batch_df.iterrows()
        ):

            ax = axes[position]

            image_id = str(row[id_col]).zfill(4)
            image_path = Path(row[path_col])

            try:

                with Image.open(image_path) as img:

                    img = ImageOps.exif_transpose(img)

                    img = img.convert("RGB")

                    ax.imshow(img)

                displayed_images += 1

            except Exception as error:

                ax.text(
                    0.5,
                    0.5,
                    "IMAGE COULD NOT BE LOADED",
                    ha="center",
                    va="center",
                    color="red",
                    fontsize=12,
                    transform=ax.transAxes
                )

                issues.append({
                    "image_id": image_id,
                    "image_path": str(image_path),
                    "issue": str(error)
                })

            title = f"ID: {image_id}"

            if notes_col is not None:

                note = str(row[notes_col]).strip()

                if note:

                    title += (
                        "\n"
                        + textwrap.fill(note, width=45)
                    )

            ax.set_title(
                title,
                fontsize=12,
                fontweight="bold"
            )

            sheet_records.append({
                "image_id": image_id,
                "original_class": landmark,
                "batch_number": batch + 1,
                "contact_sheet": str(output_file)
            })

        fig.suptitle(
            f"{display_name} - Second Review\n"
            f"Batch {batch + 1}/{total_batches}",
            fontsize=22,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        fig.savefig(
            output_file,
            dpi=180,
            bbox_inches="tight",
            facecolor="white"
        )

        plt.close(fig)

        generated_sheets += 1

        print("Saved:", sheet_name)

# ============================================================
# 7. CREATE FINAL REVIEW TEMPLATE
# ============================================================

template_df = pd.DataFrame({
    "image_id": uncertain_df[id_col].str.zfill(4),
    "original_class": uncertain_df[class_col],
    "previous_decision": "REVIEW",
    "previous_notes": (
        uncertain_df[notes_col]
        if notes_col is not None
        else ""
    ),
    "image_path": uncertain_df[path_col],
    "final_decision": "",
    "suggested_class": "",
    "final_notes": ""
})

template_file = (
    OUTPUT_DIR
    / "uncertain_images_final_review_template.csv"
)

# Do not overwrite existing manual review work.

if not template_file.exists():

    template_df.to_csv(
        template_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFinal review template created.")

else:

    print("\nExisting review template preserved.")

# ============================================================
# 8. SAVE ADDITIONAL REPORTS
# ============================================================

summary_df.to_csv(
    OUTPUT_DIR / "uncertain_review_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(sheet_records).to_csv(
    OUTPUT_DIR / "uncertain_contact_sheet_index.csv",
    index=False,
    encoding="utf-8-sig"
)

issues_df = pd.DataFrame(
    issues,
    columns=[
        "image_id",
        "image_path",
        "issue"
    ]
)

issues_df.to_csv(
    OUTPUT_DIR / "uncertain_image_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 9. FINAL REPORT
# ============================================================

expected_sheets = int(
    summary_df["contact_sheets"].sum()
)

print("\n" + "=" * 75)
print("FINAL SECOND-STAGE REVIEW REPORT")
print("=" * 75)

print("Total mapping records     :", len(df))
print("Expected uncertain images :", EXPECTED_REVIEW)
print("Extracted uncertain images:", len(uncertain_df))
print("Unique uncertain IDs      :", uncertain_df[id_col].nunique())
print("Classes represented       :", len(summary_df))
print("Successfully displayed    :", displayed_images)
print("Expected contact sheets   :", expected_sheets)
print("Generated contact sheets  :", generated_sheets)
print("Image loading issues      :", len(issues_df))
print("Review template records   :", len(template_df))

print("\nOutput directory:")
print(OUTPUT_DIR)

if (
    len(issues_df) == 0
    and displayed_images == EXPECTED_REVIEW
    and generated_sheets == expected_sheets
):

    print("\nSTATUS: SECOND-STAGE REVIEW SHEETS READY")

else:

    print("\nSTATUS: FURTHER INVESTIGATION REQUIRED")

print("\nOriginal dataset images remain unchanged.")
print("Previous review decisions remain unchanged.")
print("Final manual decisions are still pending.")

print("\n" + "=" * 75)
print("STEP 4.6.3 COMPLETED")
print("=" * 75)
