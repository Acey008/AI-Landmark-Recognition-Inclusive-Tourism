# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:24:02 2026

@author: Samsung
"""


# ============================================================
# STEP 4.7.5
# NEAR-DUPLICATE IMAGE DETECTION
# AND DATA LEAKAGE PREVENTION
# ============================================================

from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps, ImageDraw
from tqdm import tqdm


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

CLEANED_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "cleaned_dataset"
)

MANIFEST_PATH = (
    CLEANED_DIR
    / "cleaned_london_manifest.csv"
)

AUDIT_DIR = (
    CLEANED_DIR
    / "final_audit"
)

AUDIT_SUMMARY_PATH = (
    AUDIT_DIR
    / "18_final_audit_summary.csv"
)

IMAGE_AUDIT_PATH = (
    AUDIT_DIR
    / "01_complete_image_audit.csv"
)

OUTPUT_DIR = (
    CLEANED_DIR
    / "near_duplicate_audit"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REVIEW_DIR = (
    OUTPUT_DIR
    / "review_contact_sheets"
)

REVIEW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_TOTAL = 1335

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

STRONG_PHASH_THRESHOLD = 4
STRONG_DHASH_THRESHOLD = 4

PAIRS_PER_SHEET = 6

THUMB_WIDTH = 300
THUMB_HEIGHT = 210

print("=" * 70)
print("STEP 4.7.5 - NEAR-DUPLICATE IMAGE DETECTION")
print("=" * 70)

print("\nOutput directory:", OUTPUT_DIR)


# ============================================================
# 2. CHECK PREVIOUS AUDIT RESULTS
# ============================================================

required_files = [

    MANIFEST_PATH,

    AUDIT_SUMMARY_PATH,

    IMAGE_AUDIT_PATH

]

for file_path in required_files:

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Required input missing:\n{file_path}"
        )

audit_summary = pd.read_csv(
    AUDIT_SUMMARY_PATH,
    dtype=str,
    keep_default_na=False
)

required_audit_columns = {
    "audit_check",
    "status",
    "details"
}

if not required_audit_columns.issubset(
    audit_summary.columns
):

    raise ValueError(
        "Previous audit summary has unexpected columns."
    )

failed_audits = audit_summary[

    audit_summary["status"]
    .str.strip()
    .str.upper()
    .eq("FAIL")

]

warning_audits = audit_summary[

    audit_summary["status"]
    .str.strip()
    .str.upper()
    .eq("WARNING")

]

print("\n--- PREVIOUS AUDIT RESULTS ---")

print("Failed checks:", len(failed_audits))
print("Warning checks:", len(warning_audits))

if not failed_audits.empty:

    print("\nPrevious failed checks:")

    print(
        failed_audits.to_string(index=False)
    )

    raise RuntimeError(

        "Step 4.7.4 contains failed checks. "
        "Resolve these before continuing."

    )

if not warning_audits.empty:

    print("\nPrevious audit warnings:")

    print(
        warning_audits.to_string(index=False)
    )

print("\nPrevious critical audit checks: PASSED")


# ============================================================
# 3. LOAD CLEANED MANIFEST
# ============================================================

df = pd.read_csv(

    MANIFEST_PATH,

    dtype=str,

    keep_default_na=False,

    encoding="utf-8-sig"

)

required_columns = [

    "review_image_id",

    "path",

    "final_class",

    "split",

    "original_split",

    "final_decision"

]

missing_columns = [

    column

    for column in required_columns

    if column not in df.columns

]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if len(df) != EXPECTED_TOTAL:

    raise ValueError(

        f"Expected {EXPECTED_TOTAL} records, "
        f"found {len(df)}."

    )

df["review_image_id"] = (
    df["review_image_id"].str.strip()
)

if df["review_image_id"].eq("").any():

    raise ValueError("Empty image IDs detected.")

if df["review_image_id"].duplicated().any():

    raise ValueError("Duplicate image IDs detected.")

print("\nManifest records:", len(df))


# ============================================================
# 4. LOAD PREVIOUS IMAGE AUDIT
# ============================================================

image_audit = pd.read_csv(

    IMAGE_AUDIT_PATH,

    dtype=str,

    keep_default_na=False,

    encoding="utf-8-sig"

)

required_image_columns = [

    "image_id",

    "resolved_path",

    "readable",

    "file_sha256",

    "pixel_sha256"

]

missing_image_columns = [

    column

    for column in required_image_columns

    if column not in image_audit.columns

]

if missing_image_columns:

    raise ValueError(

        "Missing image audit columns: "
        f"{missing_image_columns}"

    )

image_audit["image_id"] = (
    image_audit["image_id"].str.strip()
)

if image_audit["image_id"].duplicated().any():

    raise ValueError(
        "Duplicate IDs in previous image audit."
    )

if set(df["review_image_id"]) != set(
    image_audit["image_id"]
):

    raise ValueError(
        "Manifest and previous audit IDs do not match."
    )

audit_mapping = image_audit[

    required_image_columns

].rename(

    columns={
        "image_id": "review_image_id"
    }

)

df = df.merge(

    audit_mapping,

    on="review_image_id",

    how="left",

    validate="one_to_one"

)

if not df["readable"].str.lower().eq("true").all():

    raise ValueError(
        "Unreadable images detected in previous audit."
    )

if df["resolved_path"].eq("").any():

    raise ValueError(
        "Unresolved image paths detected."
    )

print("Previous image audit mapping: PASSED")


# ============================================================
# 5. NORMALISE LABELS AND SPLITS
# ============================================================

SPLIT_MAPPING = {

    "train": "training",

    "training": "training",

    "val": "validation",

    "valid": "validation",

    "validation": "validation",

    "test": "testing",

    "testing": "testing"

}


def normalise_split(value):

    return SPLIT_MAPPING.get(

        str(value).strip().lower(),

        ""

    )


def normalise_class(value):

    value = str(value).strip().lower()

    value = value.replace("_", " ")

    value = value.replace("-", " ")

    return " ".join(value.split())


df["audit_split"] = (
    df["split"].apply(normalise_split)
)

df["audit_class"] = (
    df["final_class"].apply(normalise_class)
)

if df["audit_split"].eq("").any():

    raise ValueError(
        "Invalid dataset split names."
    )

if df["audit_class"].eq("").any():

    raise ValueError(
        "Empty final landmark classes."
    )

if not df["audit_split"].equals(

    df["original_split"].apply(normalise_split)

):

    raise ValueError(
        "Original split assignments have changed."
    )

print("Split preservation: PASSED")


# ============================================================
# 6. PERCEPTUAL HASHING FUNCTIONS
# ============================================================

def bits_to_integer(bits):

    result = 0

    for bit in bits.flatten():

        result = (
            (result << 1) | int(bit)
        )

    return result


def calculate_phash(gray_image):

    resized = cv2.resize(

        gray_image,

        (32, 32),

        interpolation=cv2.INTER_AREA

    )

    dct = cv2.dct(
        np.float32(resized)
    )

    low_frequency = dct[:8, :8]

    coefficients = low_frequency.flatten()

    median_value = np.median(
        coefficients[1:]
    )

    bits = low_frequency > median_value

    # Ignore the DC coefficient.

    bits[0, 0] = False

    return bits_to_integer(bits)


def calculate_dhash(gray_image):

    resized = cv2.resize(

        gray_image,

        (9, 8),

        interpolation=cv2.INTER_AREA

    )

    differences = (

        resized[:, 1:]

        > resized[:, :-1]

    )

    return bits_to_integer(differences)


def hamming_distance(hash_a, hash_b):

    return bin(
        hash_a ^ hash_b
    ).count("1")


# ============================================================
# 7. CALCULATE IMAGE HASHES
# ============================================================

print("\n--- CALCULATING PERCEPTUAL HASHES ---")

hash_records = []

hash_errors = []

for _, row in tqdm(

    df.iterrows(),

    total=len(df),

    desc="Hashing images",

    unit="image"

):

    try:

        image_path = Path(
            row["resolved_path"]
        )

        if not image_path.is_file():

            raise FileNotFoundError(
                str(image_path)
            )

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(
                image
            )

            gray_image = np.array(

                image.convert("L")

            )

        phash = calculate_phash(
            gray_image
        )

        dhash = calculate_dhash(
            gray_image
        )

        hash_records.append({

            "image_id": row["review_image_id"],

            "class": row["audit_class"],

            "split": row["audit_split"],

            "image_path": str(image_path),

            "phash": f"{phash:016x}",

            "dhash": f"{dhash:016x}",

            "file_sha256": row["file_sha256"],

            "pixel_sha256": row["pixel_sha256"]

        })

    except Exception as error:

        hash_errors.append({

            "image_id": row["review_image_id"],

            "image_path": row["resolved_path"],

            "error": str(error)

        })

hash_df = pd.DataFrame(
    hash_records
)

error_df = pd.DataFrame(

    hash_errors,

    columns=[

        "image_id",

        "image_path",

        "error"

    ]

)

hash_df.to_csv(

    OUTPUT_DIR / "01_perceptual_image_hashes.csv",

    index=False,

    encoding="utf-8-sig"

)

error_df.to_csv(

    OUTPUT_DIR / "02_hashing_errors.csv",

    index=False,

    encoding="utf-8-sig"

)

print("\nSuccessfully hashed images:", len(hash_df))

print("Hashing errors:", len(error_df))

if not error_df.empty:

    raise RuntimeError(

        "Some images could not be hashed. "
        "Check 02_hashing_errors.csv."

    )

if len(hash_df) != len(df):

    raise ValueError(
        "Perceptual hash record count mismatch."
    )


# ============================================================
# 8. PREPARE IMAGE PAIR COMPARISONS
# ============================================================

records = hash_df.to_dict(
    orient="records"
)

for record in records:

    record["phash_int"] = int(
        record["phash"], 16
    )

    record["dhash_int"] = int(
        record["dhash"], 16
    )

total_images = len(records)

total_pairs = (

    total_images

    * (total_images - 1)

    // 2

)

print("\n--- PAIR COMPARISON INFORMATION ---")

print("Images:", total_images)

print("Possible image pairs:", total_pairs)

print("pHash threshold:", PHASH_THRESHOLD)

print("dHash threshold:", DHASH_THRESHOLD)


# ============================================================
# 9. COMPARE ALL IMAGE PAIRS
# ============================================================

candidate_records = []

compared_pairs = 0

for i, j in tqdm(

    combinations(range(total_images), 2),

    total=total_pairs,

    desc="Comparing image pairs",

    unit="pair"

):

    image_a = records[i]

    image_b = records[j]

    compared_pairs += 1

    phash_distance = hamming_distance(

        image_a["phash_int"],

        image_b["phash_int"]

    )

    dhash_distance = hamming_distance(

        image_a["dhash_int"],

        image_b["dhash_int"]

    )

    exact_file = (

        bool(image_a["file_sha256"])

        and image_a["file_sha256"]
        == image_b["file_sha256"]

    )

    exact_pixel = (

        bool(image_a["pixel_sha256"])

        and image_a["pixel_sha256"]
        == image_b["pixel_sha256"]

    )

    # Include a candidate if either perceptual
    # hash indicates visual similarity.

    is_candidate = (

        phash_distance <= PHASH_THRESHOLD

        or dhash_distance <= DHASH_THRESHOLD

        or exact_file

        or exact_pixel

    )

    if not is_candidate:

        continue

    cross_split = (

        image_a["split"] != image_b["split"]

    )

    cross_class = (

        image_a["class"] != image_b["class"]

    )

    if exact_file or exact_pixel:

        similarity_level = "EXACT"

    elif (

        phash_distance <= STRONG_PHASH_THRESHOLD

        and dhash_distance <= STRONG_DHASH_THRESHOLD

    ):

        similarity_level = "STRONG"

    elif (

        phash_distance <= PHASH_THRESHOLD

        and dhash_distance <= DHASH_THRESHOLD

    ):

        similarity_level = "MODERATE"

    else:

        similarity_level = "POSSIBLE"

    if cross_split and cross_class:

        priority = "CRITICAL"

    elif cross_split:

        priority = "HIGH"

    elif cross_class:

        priority = "HIGH"

    else:

        priority = "NORMAL"

    candidate_records.append({

        "image_id_a": image_a["image_id"],

        "image_id_b": image_b["image_id"],

        "class_a": image_a["class"],

        "class_b": image_b["class"],

        "split_a": image_a["split"],

        "split_b": image_b["split"],

        "path_a": image_a["image_path"],

        "path_b": image_b["image_path"],

        "phash_distance": phash_distance,

        "dhash_distance": dhash_distance,

        "exact_file_match": exact_file,

        "exact_pixel_match": exact_pixel,

        "similarity_level": similarity_level,

        "cross_split": cross_split,

        "cross_class": cross_class,

        "review_priority": priority

    })

if compared_pairs != total_pairs:

    raise ValueError(
        "Not all image pairs were compared."
    )

print("\nAll image pair comparisons completed.")


# ============================================================
# 10. CREATE CANDIDATE DATAFRAME
# ============================================================

candidate_columns = [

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

    "exact_file_match",

    "exact_pixel_match",

    "similarity_level",

    "cross_split",

    "cross_class",

    "review_priority"

]

candidates = pd.DataFrame(

    candidate_records,

    columns=candidate_columns

)

priority_order = {

    "CRITICAL": 0,

    "HIGH": 1,

    "NORMAL": 2

}

similarity_order = {

    "EXACT": 0,

    "STRONG": 1,

    "MODERATE": 2,

    "POSSIBLE": 3

}

candidates["priority_order"] = (

    candidates["review_priority"]

    .map(priority_order)

)

candidates["similarity_order"] = (

    candidates["similarity_level"]

    .map(similarity_order)

)

candidates = candidates.sort_values(

    [

        "priority_order",

        "similarity_order",

        "phash_distance",

        "dhash_distance"

    ]

).reset_index(drop=True)

candidates = candidates.drop(

    columns=[

        "priority_order",

        "similarity_order"

    ]

)

candidates.insert(

    0,

    "pair_id",

    [

        f"PAIR_{number:05d}"

        for number in range(

            1,

            len(candidates) + 1

        )

    ]

)


# ============================================================
# 11. SEPARATE DUPLICATE CANDIDATE TYPES
# ============================================================

cross_split_candidates = candidates.loc[

    candidates["cross_split"].eq(True)

].copy()

cross_class_candidates = candidates.loc[

    candidates["cross_class"].eq(True)

].copy()

same_split_candidates = candidates.loc[

    candidates["cross_split"].eq(False)

].copy()

strong_candidates = candidates.loc[

    candidates["similarity_level"].isin(

        ["EXACT", "STRONG"]

    )

].copy()

priority_candidates = candidates.loc[

    candidates["cross_split"].eq(True)

    | candidates["cross_class"].eq(True)

].copy()

print("\n--- NEAR-DUPLICATE RESULTS ---")

print("Compared image pairs:", compared_pairs)

print("Total candidate pairs:", len(candidates))

print(
    "Cross-split candidates:",
    len(cross_split_candidates)
)

print(
    "Cross-class candidates:",
    len(cross_class_candidates)
)

print(
    "Same-split candidates:",
    len(same_split_candidates)
)

print(
    "Exact or strong candidates:",
    len(strong_candidates)
)

print(
    "Priority review candidates:",
    len(priority_candidates)
)


# ============================================================
# 12. SAVE CANDIDATE REPORTS
# ============================================================

output_tables = {

    "03_all_duplicate_candidates.csv":
        candidates,

    "04_cross_split_candidates.csv":
        cross_split_candidates,

    "05_cross_class_candidates.csv":
        cross_class_candidates,

    "06_same_split_candidates.csv":
        same_split_candidates,

    "07_strong_duplicate_candidates.csv":
        strong_candidates,

    "08_priority_review_candidates.csv":
        priority_candidates

}

print("\n--- SAVING CANDIDATE REPORTS ---")

for filename, data in output_tables.items():

    data.to_csv(

        OUTPUT_DIR / filename,

        index=False,

        encoding="utf-8-sig"

    )

    print(

        f"SAVED: {filename} "

        f"| Records: {len(data)}"

    )


# ============================================================
# 13. CREATE MANUAL REVIEW TEMPLATE
# ============================================================

review_template = candidates.copy()

review_template["review_decision"] = ""

review_template["review_notes"] = ""

review_template["suggested_exclude_image_id"] = ""

review_template_path = (

    OUTPUT_DIR

    / "09_near_duplicate_review_template.csv"

)

# Preserve any previous manual review work.

if review_template_path.exists():

    existing_review = pd.read_csv(

        review_template_path,

        dtype=str,

        keep_default_na=False

    )

    review_fields = [

        "review_decision",

        "review_notes",

        "suggested_exclude_image_id"

    ]

    has_review_work = any(

        field in existing_review.columns

        and existing_review[field]
        .str.strip().ne("").any()

        for field in review_fields

    )

    if has_review_work:

        review_template_path = (

            OUTPUT_DIR

            / "09_near_duplicate_review_template_new.csv"

        )

        if review_template_path.exists():

            raise FileExistsError(

                "A new review template already exists. "
                "Back it up before rerunning."

            )

review_template.to_csv(

    review_template_path,

    index=False,

    encoding="utf-8-sig"

)

print("SAVED:", review_template_path.name)


# ============================================================
# 14. CONTACT SHEET HELPER FUNCTIONS
# ============================================================

def load_thumbnail(image_path):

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
# 15. GENERATE PRIORITY REVIEW CONTACT SHEETS
# ============================================================

print("\n--- GENERATING REVIEW CONTACT SHEETS ---")

# Remove old generated sheets only.
# Original dataset images are never modified.

for old_sheet in REVIEW_DIR.glob(
    "priority_review_sheet_*.png"
):

    old_sheet.unlink()

generated_sheets = []

sheet_width = 700

row_height = 305

header_height = 45

for start in tqdm(

    range(

        0,

        len(priority_candidates),

        PAIRS_PER_SHEET

    ),

    desc="Creating contact sheets"

):

    batch = priority_candidates.iloc[

        start:start + PAIRS_PER_SHEET

    ]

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

    sheet_number = (

        start // PAIRS_PER_SHEET

        + 1

    )

    draw.text(

        (15, 12),

        f"London Near-Duplicate Review - Sheet "
        f"{sheet_number:03d}",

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

            f"{row['pair_id']} | "
            f"{row['review_priority']} | "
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

            str(row["class_a"])[:45],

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

            str(row["class_b"])[:45],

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

        REVIEW_DIR

        / f"priority_review_sheet_{sheet_number:03d}.png"

    )

    canvas.save(sheet_path)

    generated_sheets.append(
        sheet_path
    )

print(

    "\nContact sheets generated:",

    len(generated_sheets)

)


# ============================================================
# 16. CALCULATE UNIQUE AFFECTED IMAGE COUNTS
# ============================================================

def count_unique_images(data):

    return len(

        set(data["image_id_a"])

        | set(data["image_id_b"])

    )


candidate_image_count = count_unique_images(

    candidates

)

cross_split_image_count = count_unique_images(

    cross_split_candidates

)

cross_class_image_count = count_unique_images(

    cross_class_candidates

)


# ============================================================
# 17. CREATE SUMMARY STATISTICS
# ============================================================

summary = pd.DataFrame({

    "metric": [

        "Cleaned images",

        "Successfully hashed images",

        "Hashing errors",

        "Total possible image pairs",

        "Compared image pairs",

        "Total candidate pairs",

        "Unique candidate images",

        "Cross-split candidate pairs",

        "Cross-split candidate images",

        "Cross-class candidate pairs",

        "Cross-class candidate images",

        "Same-split candidate pairs",

        "Exact or strong candidate pairs",

        "Priority review pairs",

        "Contact sheets generated",

        "pHash threshold",

        "dHash threshold"

    ],

    "value": [

        len(df),

        len(hash_df),

        len(error_df),

        total_pairs,

        compared_pairs,

        len(candidates),

        candidate_image_count,

        len(cross_split_candidates),

        cross_split_image_count,

        len(cross_class_candidates),

        cross_class_image_count,

        len(same_split_candidates),

        len(strong_candidates),

        len(priority_candidates),

        len(generated_sheets),

        PHASH_THRESHOLD,

        DHASH_THRESHOLD

    ]

})

summary_path = (

    OUTPUT_DIR

    / "10_near_duplicate_summary.csv"

)

summary.to_csv(

    summary_path,

    index=False,

    encoding="utf-8-sig"

)

print("\nSAVED:", summary_path.name)


# ============================================================
# 18. DETERMINE FINAL AUDIT STATUS
# ============================================================

if not priority_candidates.empty:

    final_status = (

        "MANUAL PRIORITY REVIEW REQUIRED"

    )

elif not candidates.empty:

    final_status = (

        "SAME-SPLIT CANDIDATE REVIEW REQUIRED"

    )

else:

    final_status = (

        "NO CANDIDATES DETECTED AT SELECTED THRESHOLDS"

    )


# ============================================================
# 19. GENERATE FINAL TEXT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "11_near_duplicate_audit_report.txt"

)

report_lines = [

    "=" * 70,

    "LONDON LANDMARK NEAR-DUPLICATE AUDIT",

    "=" * 70,

    "",

    summary.to_string(index=False),

    "",

    f"FINAL STATUS: {final_status}",

    "",

    "METHODOLOGY",

    "Perceptual hashing using DCT coefficients.",

    "Difference hashing using intensity gradients.",

    "Hamming distance used for hash comparisons.",

    "All unique image pairs were compared.",

    "",

    "LIMITATIONS",

    "Candidate pairs are not confirmed duplicates.",

    "Different photographs of the same landmark",

    "may produce similar perceptual hashes.",

    "Cropped or heavily transformed duplicates",

    "may not be detected by these methods.",

    "Manual verification is required.",

    "",

    "No original images were modified.",

    "No dataset records were automatically removed.",

    "Original split assignments were preserved.",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)

print("SAVED:", report_path.name)


# ============================================================
# 20. VERIFY GENERATED OUTPUT FILES
# ============================================================

expected_tables = {

    OUTPUT_DIR / "01_perceptual_image_hashes.csv":
        hash_df,

    OUTPUT_DIR / "02_hashing_errors.csv":
        error_df,

    review_template_path:
        review_template,

    summary_path:
        summary

}

for filename, data in output_tables.items():

    expected_tables[
        OUTPUT_DIR / filename
    ] = data

for file_path, expected_data in expected_tables.items():

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing output: {file_path}"
        )

    saved_data = pd.read_csv(

        file_path,

        dtype=str,

        keep_default_na=False

    )

    if len(saved_data) != len(expected_data):

        raise ValueError(
            f"Output row mismatch: {file_path.name}"
        )

if not report_path.is_file():

    raise FileNotFoundError(
        "Final text report is missing."
    )

for sheet_path in generated_sheets:

    with Image.open(sheet_path) as sheet:

        sheet.verify()

print("\nOutput verification: PASSED")


# ============================================================
# 21. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.7.5 AUDIT EXECUTION COMPLETED")

print("=" * 70)

print("\n--- DATASET INFORMATION ---")

print("Cleaned images:", len(df))

print("Successfully hashed images:", len(hash_df))

print("Hashing errors:", len(error_df))

print("\n--- IMAGE PAIR COMPARISONS ---")

print("Total possible pairs:", total_pairs)

print("Compared image pairs:", compared_pairs)

print("\n--- DUPLICATE CANDIDATE RESULTS ---")

print("Total candidate pairs:", len(candidates))

print("Unique candidate images:", candidate_image_count)

print(

    "Cross-split candidate pairs:",

    len(cross_split_candidates)

)

print(

    "Cross-split candidate images:",

    cross_split_image_count

)

print(

    "Cross-class candidate pairs:",

    len(cross_class_candidates)

)

print(

    "Same-split candidate pairs:",

    len(same_split_candidates)

)

print(

    "Exact or strong candidate pairs:",

    len(strong_candidates)

)

print(

    "Priority review pairs:",

    len(priority_candidates)

)

print("\n--- GENERATED OUTPUTS ---")

print("CSV reports generated:", len(expected_tables))

print("Text reports generated: 1")

print("Contact sheets generated:", len(generated_sheets))

print("Output verification: PASSED")

print("\nFINAL AUDIT STATUS:")

print(final_status)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nNo original images were modified.")

print("=" * 70)
