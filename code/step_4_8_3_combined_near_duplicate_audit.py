# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 17:26:38 2026

@author: Samsung
"""


# ============================================================
# STEP 4.8.3 - COMBINED NEAR-DUPLICATE AND LEAKAGE AUDIT
# Spyder 6 - Windows
# ============================================================

from pathlib import Path
from itertools import combinations
import time
import math
import warnings

import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from tqdm import tqdm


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

INPUT_MANIFEST = (
    AUDIT_DIR
    / "quality_verified_dataset"
    / "04_quality_verified_combined_manifest.csv"
)

OUTPUT_DIR = (
    AUDIT_DIR
    / "combined_near_duplicate_audit"
)

CONTACT_DIR = OUTPUT_DIR / "contact_sheets"

CRITICAL_DIR = CONTACT_DIR / "critical_priority"
HIGH_DIR = CONTACT_DIR / "high_priority"
NORMAL_DIR = CONTACT_DIR / "normal_priority"

for folder in [
    OUTPUT_DIR,
    CONTACT_DIR,
    CRITICAL_DIR,
    HIGH_DIR,
    NORMAL_DIR
]:
    folder.mkdir(
        parents=True,
        exist_ok=True
    )

EXPECTED_IMAGES = 12998

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8

BLOCK_SIZE = 256

PAIRS_PER_SHEET = 6

# Generate the first review batch.
# Remaining candidates are retained in the CSV files.

MAX_SHEETS_PER_PRIORITY = 20

START_TIME = time.time()

warnings.filterwarnings(
    "error",
    category=Image.DecompressionBombWarning
)

print("=" * 70)
print("STEP 4.8.3 - COMBINED NEAR-DUPLICATE AUDIT")
print("=" * 70)


# ============================================================
# 2. LOAD QUALITY-VERIFIED MANIFEST
# ============================================================

if not INPUT_MANIFEST.is_file():

    raise FileNotFoundError(
        f"Manifest not found:\n{INPUT_MANIFEST}"
    )

df = pd.read_csv(
    INPUT_MANIFEST,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

required_columns = [
    "audit_id",
    "dataset",
    "split",
    "class",
    "resolved_path"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}\n"
        f"Available columns: {df.columns.tolist()}"
    )

df = df.reset_index(drop=True)

print("\nManifest loaded successfully.")

print("Manifest records:", len(df))

print("\nAvailable columns:")

for col in df.columns:
    print(" -", col)


# ============================================================
# 3. VALIDATE INPUT MANIFEST
# ============================================================

if len(df) != EXPECTED_IMAGES:

    raise ValueError(
        f"Expected {EXPECTED_IMAGES} images, "
        f"found {len(df)}."
    )

for col in required_columns:

    df[col] = df[col].str.strip()

    if df[col].eq("").any():

        raise ValueError(
            f"Empty values found in {col}."
        )

if df["audit_id"].duplicated().any():

    raise ValueError(
        "Duplicate audit IDs detected."
    )

if df["resolved_path"].duplicated().any():

    raise ValueError(
        "Duplicate image paths detected."
    )

expected_datasets = {
    "europe_landmarks",
    "london_landmarks",
    "negatives_train",
    "negatives_unseen"
}

if set(df["dataset"]) != expected_datasets:

    raise ValueError(
        "Unexpected dataset groups detected."
    )

valid_splits = {
    "training",
    "validation",
    "testing",
    "unseen"
}

if not set(df["split"]).issubset(valid_splits):

    raise ValueError(
        "Unexpected split names detected."
    )

print("\nInput manifest validation: PASSED")

print("\n--- INPUT DATASET DISTRIBUTION ---")

print(
    pd.crosstab(
        df["dataset"],
        df["split"],
        margins=True
    ).to_string()
)


# ============================================================
# 4. IMAGE HASH FUNCTIONS
# ============================================================

RESAMPLE = Image.Resampling.LANCZOS


def bits_to_integer(bits):

    value = 0

    for bit in bits.flatten():

        value = (
            (value << 1)
            | int(bit)
        )

    return value


def calculate_phash(image):

    gray = image.convert("L")

    gray = gray.resize(
        (32, 32),
        RESAMPLE
    )

    pixels = np.asarray(
        gray,
        dtype=np.float32
    )

    dct = cv2.dct(pixels)

    low_frequency = dct[:8, :8]

    median = np.median(
        low_frequency.flatten()[1:]
    )

    bits = low_frequency > median

    return bits_to_integer(bits)


def calculate_dhash(image):

    gray = image.convert("L")

    gray = gray.resize(
        (9, 8),
        RESAMPLE
    )

    pixels = np.asarray(
        gray,
        dtype=np.int16
    )

    differences = (
        pixels[:, 1:]
        > pixels[:, :-1]
    )

    return bits_to_integer(
        differences
    )


def calculate_image_hashes(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        )

        image.load()

        image = image.convert("RGB")

        phash = calculate_phash(image)

        dhash = calculate_dhash(image)

    return phash, dhash


# ============================================================
# 5. CALCULATE HASHES FOR ALL IMAGES
# ============================================================

hash_records = []

hash_errors = []

print("\n--- CALCULATING IMAGE HASHES ---")

for row in tqdm(
    df.to_dict("records"),
    total=len(df),
    desc="Hashing images"
):

    image_path = Path(
        row["resolved_path"]
    )

    try:

        if not image_path.is_file():

            raise FileNotFoundError(
                str(image_path)
            )

        phash, dhash = calculate_image_hashes(
            image_path
        )

        hash_records.append({

            "audit_id": row["audit_id"],

            "dataset": row["dataset"],

            "split": row["split"],

            "class": row["class"],

            "resolved_path":
                row["resolved_path"],

            "phash": f"{phash:016x}",

            "dhash": f"{dhash:016x}"

        })

    except Exception as error:

        hash_errors.append({

            "audit_id": row["audit_id"],

            "dataset": row["dataset"],

            "split": row["split"],

            "class": row["class"],

            "resolved_path":
                row["resolved_path"],

            "error_type":
                type(error).__name__,

            "error": str(error)

        })


# ============================================================
# 6. SAVE HASH RESULTS
# ============================================================

hash_columns = [
    "audit_id",
    "dataset",
    "split",
    "class",
    "resolved_path",
    "phash",
    "dhash"
]

error_columns = [
    "audit_id",
    "dataset",
    "split",
    "class",
    "resolved_path",
    "error_type",
    "error"
]

hash_df = pd.DataFrame(
    hash_records,
    columns=hash_columns
)

error_df = pd.DataFrame(
    hash_errors,
    columns=error_columns
)

hash_df.to_csv(

    OUTPUT_DIR
    / "01_combined_image_hashes.csv",

    index=False,
    encoding="utf-8-sig"

)

error_df.to_csv(

    OUTPUT_DIR
    / "02_hashing_errors.csv",

    index=False,
    encoding="utf-8-sig"

)

print("\nSuccessfully hashed:", len(hash_df))

print("Hashing errors:", len(error_df))

if not error_df.empty:

    raise RuntimeError(
        "Hashing errors require review. "
        "Check 02_hashing_errors.csv."
    )

if len(hash_df) != EXPECTED_IMAGES:

    raise ValueError(
        "Hash count mismatch."
    )


# ============================================================
# 7. PREPARE FAST NUMPY HASH ARRAYS
# ============================================================

phash_array = np.array(

    [
        int(value, 16)
        for value in hash_df["phash"]
    ],

    dtype=np.uint64

)

dhash_array = np.array(

    [
        int(value, 16)
        for value in hash_df["dhash"]
    ],

    dtype=np.uint64

)

# Lookup table for counting binary bits.

BIT_COUNT_TABLE = np.array(

    [
        bin(number).count("1")
        for number in range(256)
    ],

    dtype=np.uint8

)


def hamming_distance_matrix(array_a, array_b):

    xor_values = np.bitwise_xor(

        array_a[:, None],

        array_b[None, :]

    )

    byte_values = xor_values.view(
        np.uint8
    ).reshape(

        xor_values.shape[0],

        xor_values.shape[1],

        8

    )

    distances = BIT_COUNT_TABLE[
        byte_values
    ].sum(

        axis=2,

        dtype=np.uint16

    )

    return distances


# ============================================================
# 8. DEFINE SIMILARITY CLASSIFICATION
# ============================================================

def similarity_level(phash_distance,
                     dhash_distance):

    if (
        phash_distance <= 4
        and dhash_distance <= 4
    ):

        return "STRONG"

    if (
        phash_distance <= PHASH_THRESHOLD
        and dhash_distance <= DHASH_THRESHOLD
    ):

        return "MODERATE"

    return "POSSIBLE"


# ============================================================
# 9. DEFINE REVIEW PRIORITY
# ============================================================

def review_priority(
    cross_split,
    cross_dataset,
    cross_class,
    unseen_leakage
):

    if unseen_leakage:

        return "CRITICAL"

    if cross_split and (
        cross_class or cross_dataset
    ):

        return "CRITICAL"

    if (
        cross_split
        or cross_dataset
        or cross_class
    ):

        return "HIGH"

    return "NORMAL"


# ============================================================
# 10. COMPARE ALL IMAGE PAIRS
# ============================================================

n_images = len(hash_df)

total_possible_pairs = (

    n_images * (n_images - 1) // 2

)

compared_pairs = 0

candidate_records = []

metadata = hash_df.to_dict("records")

block_starts = list(
    range(0, n_images, BLOCK_SIZE)
)

total_blocks = (

    len(block_starts)
    * (len(block_starts) + 1)
    // 2

)

print("\n--- COMBINED PAIRWISE COMPARISON ---")

print("Images:", n_images)

print(
    "Total possible image pairs:",
    f"{total_possible_pairs:,}"
)

print("pHash threshold:", PHASH_THRESHOLD)

print("dHash threshold:", DHASH_THRESHOLD)

print("Block size:", BLOCK_SIZE)

progress = tqdm(

    total=total_blocks,

    desc="Comparing image blocks"

)

for start_a in block_starts:

    end_a = min(
        start_a + BLOCK_SIZE,
        n_images
    )

    for start_b in range(
        start_a,
        n_images,
        BLOCK_SIZE
    ):

        end_b = min(
            start_b + BLOCK_SIZE,
            n_images
        )

        p_dist = hamming_distance_matrix(

            phash_array[start_a:end_a],

            phash_array[start_b:end_b]

        )

        d_dist = hamming_distance_matrix(

            dhash_array[start_a:end_a],

            dhash_array[start_b:end_b]

        )

        candidate_mask = (

            (p_dist <= PHASH_THRESHOLD)

            | (d_dist <= DHASH_THRESHOLD)

        )

        if start_a == start_b:

            upper_mask = np.triu(

                np.ones(
                    p_dist.shape,
                    dtype=bool
                ),

                k=1

            )

            candidate_mask &= upper_mask

            block_length = end_a - start_a

            compared_pairs += (

                block_length
                * (block_length - 1)
                // 2

            )

        else:

            compared_pairs += (

                (end_a - start_a)

                * (end_b - start_b)

            )

        local_a, local_b = np.where(
            candidate_mask
        )

        for a, b in zip(
            local_a,
            local_b
        ):

            index_a = start_a + int(a)

            index_b = start_b + int(b)

            row_a = metadata[index_a]

            row_b = metadata[index_b]

            pdistance = int(p_dist[a, b])

            ddistance = int(d_dist[a, b])

            cross_split = (

                row_a["split"]
                != row_b["split"]

            )

            cross_dataset = (

                row_a["dataset"]
                != row_b["dataset"]

            )

            cross_class = (

                row_a["class"]
                != row_b["class"]

            )

            unseen_leakage = (

                (row_a["split"] == "unseen")

                !=

                (row_b["split"] == "unseen")

            )

            level = similarity_level(

                pdistance,

                ddistance

            )

            priority = review_priority(

                cross_split,

                cross_dataset,

                cross_class,

                unseen_leakage

            )

            candidate_records.append({

                "audit_id_a":
                    row_a["audit_id"],

                "audit_id_b":
                    row_b["audit_id"],

                "dataset_a":
                    row_a["dataset"],

                "dataset_b":
                    row_b["dataset"],

                "split_a":
                    row_a["split"],

                "split_b":
                    row_b["split"],

                "class_a":
                    row_a["class"],

                "class_b":
                    row_b["class"],

                "path_a":
                    row_a["resolved_path"],

                "path_b":
                    row_b["resolved_path"],

                "phash_distance":
                    pdistance,

                "dhash_distance":
                    ddistance,

                "combined_distance":
                    pdistance + ddistance,

                "similarity_level":
                    level,

                "cross_split":
                    cross_split,

                "cross_dataset":
                    cross_dataset,

                "cross_class":
                    cross_class,

                "unseen_leakage":
                    unseen_leakage,

                "review_priority":
                    priority

            })

        progress.update(1)

progress.close()

if compared_pairs != total_possible_pairs:

    raise ValueError(
        "Pair comparison count mismatch."
    )

print("\nPair comparison validation: PASSED")

print(
    "Compared image pairs:",
    f"{compared_pairs:,}"
)

print(
    "Candidate pairs:",
    len(candidate_records)
)


# ============================================================
# 11. CREATE CANDIDATE DATAFRAME
# ============================================================

candidate_columns = [

    "audit_id_a",
    "audit_id_b",

    "dataset_a",
    "dataset_b",

    "split_a",
    "split_b",

    "class_a",
    "class_b",

    "path_a",
    "path_b",

    "phash_distance",
    "dhash_distance",
    "combined_distance",

    "similarity_level",

    "cross_split",
    "cross_dataset",
    "cross_class",
    "unseen_leakage",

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

    "STRONG": 0,

    "MODERATE": 1,

    "POSSIBLE": 2

}

candidates["priority_rank"] = (

    candidates["review_priority"]
    .map(priority_order)

)

candidates["similarity_rank"] = (

    candidates["similarity_level"]
    .map(similarity_order)

)

candidates = candidates.sort_values(

    [

        "priority_rank",

        "similarity_rank",

        "combined_distance",

        "phash_distance",

        "dhash_distance",

        "audit_id_a",

        "audit_id_b"

    ]

).reset_index(drop=True)

candidates.insert(

    0,

    "pair_id",

    [

        f"COMBINED_PAIR_{i:06d}"

        for i in range(
            1,
            len(candidates) + 1
        )

    ]

)

candidates = candidates.drop(

    columns=[
        "priority_rank",
        "similarity_rank"
    ]

)


# ============================================================
# 12. CREATE CANDIDATE SUBGROUPS
# ============================================================

cross_split = candidates.loc[

    candidates["cross_split"].eq(True)

].copy()

cross_dataset = candidates.loc[

    candidates["cross_dataset"].eq(True)

].copy()

cross_class = candidates.loc[

    candidates["cross_class"].eq(True)

].copy()

unseen_candidates = candidates.loc[

    candidates["unseen_leakage"].eq(True)

].copy()

strong_candidates = candidates.loc[

    candidates["similarity_level"]
    .eq("STRONG")

].copy()

critical = candidates.loc[

    candidates["review_priority"]
    .eq("CRITICAL")

].copy()

high = candidates.loc[

    candidates["review_priority"]
    .eq("HIGH")

].copy()

normal = candidates.loc[

    candidates["review_priority"]
    .eq("NORMAL")

].copy()

if (

    len(critical)
    + len(high)
    + len(normal)

    != len(candidates)

):

    raise ValueError(
        "Priority distribution mismatch."
    )


# ============================================================
# 13. SAVE CANDIDATE REPORTS
# ============================================================

candidate_outputs = {

    "03_all_duplicate_candidates.csv":
        candidates,

    "04_cross_split_candidates.csv":
        cross_split,

    "05_cross_dataset_candidates.csv":
        cross_dataset,

    "06_cross_class_candidates.csv":
        cross_class,

    "07_unseen_leakage_candidates.csv":
        unseen_candidates,

    "08_strong_similarity_candidates.csv":
        strong_candidates,

    "09_critical_priority_candidates.csv":
        critical,

    "10_high_priority_candidates.csv":
        high,

    "11_normal_priority_candidates.csv":
        normal

}

print("\n--- SAVING CANDIDATE REPORTS ---")

for filename, data in candidate_outputs.items():

    data.to_csv(

        OUTPUT_DIR / filename,

        index=False,

        encoding="utf-8-sig"

    )

    print(

        f"SAVED: {filename} | "

        f"Pairs: {len(data)}"

    )


# ============================================================
# 14. CREATE MANUAL REVIEW TEMPLATE
# ============================================================

review = candidates.copy()

review["manual_decision"] = "PENDING"

review["recommended_keep_id"] = ""

review["recommended_exclude_id"] = ""

review["review_reason"] = ""

review["review_status"] = "PENDING"

review["contact_sheet"] = ""

review["contact_sheet_status"] = (
    "NOT_GENERATED"
)


# ============================================================
# 15. CONTACT SHEET IMAGE LOADING
# ============================================================

def load_preview(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(
            image
        )

        image = image.convert("RGB")

        image.thumbnail(

            (850, 650),

            RESAMPLE

        )

        return np.array(image)


# ============================================================
# 16. GENERATE CONTACT SHEETS
# ============================================================

contact_records = []

contact_errors = []

plt.ioff()


def generate_contact_sheets(
    data,
    priority,
    output_folder
):

    if data.empty:

        print(
            f"{priority}: No candidates."
        )

        return 0

    max_pairs = (

        MAX_SHEETS_PER_PRIORITY

        * PAIRS_PER_SHEET

    )

    selected = data.head(max_pairs)

    sheet_count = math.ceil(

        len(selected)

        / PAIRS_PER_SHEET

    )

    print(

        f"\n{priority}: "

        f"{len(data)} total pairs | "

        f"{len(selected)} pairs selected | "

        f"{sheet_count} sheets"

    )

    generated = 0

    for sheet_number in tqdm(

        range(sheet_count),

        desc=f"{priority} sheets"

    ):

        start = (

            sheet_number

            * PAIRS_PER_SHEET

        )

        end = min(

            start + PAIRS_PER_SHEET,

            len(selected)

        )

        batch = selected.iloc[start:end]

        fig, axes = plt.subplots(

            len(batch),

            2,

            figsize=(14, 4.4 * len(batch)),

            squeeze=False

        )

        fig.suptitle(

            f"Combined Near-Duplicate Review\n"

            f"{priority} | "

            f"Sheet {sheet_number + 1:03d}",

            fontsize=17,

            fontweight="bold"

        )

        filename = (

            f"{priority.lower()}_"

            f"sheet_{sheet_number + 1:03d}.png"

        )

        sheet_path = output_folder / filename

        for row_number, (_, pair) in enumerate(

            batch.iterrows()

        ):

            for col_number, side in enumerate(

                ["a", "b"]

            ):

                ax = axes[
                    row_number,
                    col_number
                ]

                ax.axis("off")

                try:

                    preview = load_preview(

                        pair[f"path_{side}"]

                    )

                    ax.imshow(preview)

                except Exception as error:

                    ax.text(

                        0.5,

                        0.5,

                        "IMAGE LOAD ERROR",

                        ha="center",

                        va="center",

                        color="red"

                    )

                    contact_errors.append({

                        "pair_id":
                            pair["pair_id"],

                        "side": side,

                        "error": str(error)

                    })

                title = (

                    f"{pair['pair_id']} | "

                    f"{pair['similarity_level']}\n"

                    f"{side.upper()}: "

                    f"{pair[f'audit_id_{side}']}\n"

                    f"{pair[f'dataset_{side}']} | "

                    f"{pair[f'split_{side}']}\n"

                    f"{pair[f'class_{side}']}\n"

                    f"pHash: "

                    f"{pair['phash_distance']} | "

                    f"dHash: "

                    f"{pair['dhash_distance']}"

                )

                ax.set_title(

                    title,

                    fontsize=9,

                    pad=8

                )

            contact_records.append({

                "pair_id":
                    pair["pair_id"],

                "review_priority":
                    priority,

                "contact_sheet":
                    str(sheet_path)

            })

        fig.tight_layout(

            rect=[0, 0, 1, 0.96]

        )

        fig.savefig(

            sheet_path,

            dpi=150,

            bbox_inches="tight",

            facecolor="white"

        )

        plt.close(fig)

        generated += 1

    return generated


# ============================================================
# 17. GENERATE PRIORITY REVIEW BATCHES
# ============================================================

print("\n--- GENERATING CONTACT SHEETS ---")

critical_sheets = generate_contact_sheets(

    critical,

    "CRITICAL",

    CRITICAL_DIR

)

high_sheets = generate_contact_sheets(

    high,

    "HIGH",

    HIGH_DIR

)

normal_sheets = generate_contact_sheets(

    normal,

    "NORMAL",

    NORMAL_DIR

)

total_sheets = (

    critical_sheets

    + high_sheets

    + normal_sheets

)


# ============================================================
# 18. SAVE CONTACT SHEET INDEX
# ============================================================

contact_index = pd.DataFrame(

    contact_records,

    columns=[

        "pair_id",

        "review_priority",

        "contact_sheet"

    ]

)

contact_error_df = pd.DataFrame(

    contact_errors,

    columns=[

        "pair_id",

        "side",

        "error"

    ]

)

contact_index.to_csv(

    OUTPUT_DIR

    / "12_contact_sheet_index.csv",

    index=False,

    encoding="utf-8-sig"

)

contact_error_df.to_csv(

    OUTPUT_DIR

    / "13_contact_sheet_errors.csv",

    index=False,

    encoding="utf-8-sig"

)

if not contact_index.empty:

    sheet_lookup = (

        contact_index

        .set_index("pair_id")

        ["contact_sheet"]

    )

    review["contact_sheet"] = (

        review["pair_id"]

        .map(sheet_lookup)

        .fillna("")

    )

    review.loc[

        review["contact_sheet"].ne(""),

        "contact_sheet_status"

    ] = "GENERATED"

if not contact_error_df.empty:

    error_pair_ids = set(

        contact_error_df["pair_id"]

    )

    review.loc[

        review["pair_id"].isin(
            error_pair_ids
        ),

        "contact_sheet_status"

    ] = "PREVIEW_ERROR"


# ============================================================
# 19. SAVE MANUAL REVIEW TEMPLATE
# ============================================================

review.to_csv(

    OUTPUT_DIR

    / "14_manual_duplicate_review_template.csv",

    index=False,

    encoding="utf-8-sig"

)

pending_contact_sheets = review.loc[

    review["contact_sheet_status"]

    .ne("GENERATED")

].copy()

pending_contact_sheets.to_csv(

    OUTPUT_DIR

    / "15_pending_contact_sheet_pairs.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 20. DATASET PAIR DISTRIBUTION
# ============================================================

dataset_pair_summary = pd.crosstab(

    candidates["dataset_a"],

    candidates["dataset_b"]

)

dataset_pair_summary.to_csv(

    OUTPUT_DIR

    / "16_dataset_pair_distribution.csv",

    encoding="utf-8-sig"

)

split_pair_summary = pd.crosstab(

    candidates["split_a"],

    candidates["split_b"]

)

split_pair_summary.to_csv(

    OUTPUT_DIR

    / "17_split_pair_distribution.csv",

    encoding="utf-8-sig"

)


# ============================================================
# 21. SIMILARITY AND PRIORITY DISTRIBUTION
# ============================================================

similarity_summary = (

    candidates["similarity_level"]

    .value_counts()

    .reindex(

        ["STRONG", "MODERATE", "POSSIBLE"],

        fill_value=0

    )

    .rename_axis("similarity_level")

    .reset_index(name="candidate_pairs")

)

priority_summary = (

    candidates["review_priority"]

    .value_counts()

    .reindex(

        ["CRITICAL", "HIGH", "NORMAL"],

        fill_value=0

    )

    .rename_axis("review_priority")

    .reset_index(name="candidate_pairs")

)

similarity_summary.to_csv(

    OUTPUT_DIR

    / "18_similarity_distribution.csv",

    index=False,

    encoding="utf-8-sig"

)

priority_summary.to_csv(

    OUTPUT_DIR

    / "19_priority_distribution.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 22. UNIQUE CANDIDATE IMAGE COUNTS
# ============================================================

def unique_candidate_images(data):

    return len(

        set(data["audit_id_a"])

        |

        set(data["audit_id_b"])

    )


unique_images = unique_candidate_images(
    candidates
)

unique_cross_split = unique_candidate_images(
    cross_split
)

unique_cross_dataset = unique_candidate_images(
    cross_dataset
)

unique_cross_class = unique_candidate_images(
    cross_class
)

unique_unseen = unique_candidate_images(
    unseen_candidates
)


# ============================================================
# 23. FINAL AUDIT SUMMARY
# ============================================================

elapsed_minutes = round(

    (time.time() - START_TIME) / 60,

    2

)

summary = pd.DataFrame({

    "metric": [

        "Quality-verified images",

        "Successfully hashed images",

        "Hashing errors",

        "Total possible image pairs",

        "Compared image pairs",

        "Total candidate pairs",

        "Unique candidate images",

        "Cross-split candidate pairs",

        "Cross-split candidate images",

        "Cross-dataset candidate pairs",

        "Cross-dataset candidate images",

        "Cross-class candidate pairs",

        "Cross-class candidate images",

        "Unseen leakage candidate pairs",

        "Unseen leakage candidate images",

        "Strong similarity pairs",

        "Critical priority pairs",

        "High priority pairs",

        "Normal priority pairs",

        "Critical contact sheets",

        "High contact sheets",

        "Normal contact sheets",

        "Total contact sheets",

        "Pairs with generated previews",

        "Pairs pending usable previews",

        "Contact sheet errors",

        "pHash threshold",

        "dHash threshold",

        "Elapsed minutes"

    ],

    "value": [

        len(df),

        len(hash_df),

        len(error_df),

        total_possible_pairs,

        compared_pairs,

        len(candidates),

        unique_images,

        len(cross_split),

        unique_cross_split,

        len(cross_dataset),

        unique_cross_dataset,

        len(cross_class),

        unique_cross_class,

        len(unseen_candidates),

        unique_unseen,

        len(strong_candidates),

        len(critical),

        len(high),

        len(normal),

        critical_sheets,

        high_sheets,

        normal_sheets,

        total_sheets,

        int(

            review["contact_sheet_status"]

            .eq("GENERATED")

            .sum()

        ),

        len(pending_contact_sheets),

        len(contact_error_df),

        PHASH_THRESHOLD,

        DHASH_THRESHOLD,

        elapsed_minutes

    ]

})

summary.to_csv(

    OUTPUT_DIR

    / "20_combined_near_duplicate_summary.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 24. FINAL OUTPUT VALIDATION
# ============================================================

if compared_pairs != total_possible_pairs:

    raise ValueError(
        "Incomplete image pair comparison."
    )

if len(review) != len(candidates):

    raise ValueError(
        "Review template count mismatch."
    )

if candidates["pair_id"].duplicated().any():

    raise ValueError(
        "Duplicate pair IDs detected."
    )

if candidates.duplicated(

    subset=[

        "audit_id_a",

        "audit_id_b"

    ]

).any():

    raise ValueError(
        "Repeated candidate pairs detected."
    )

if len(contact_index) != (

    review["contact_sheet"].ne("").sum()

):

    raise ValueError(
        "Contact sheet index mismatch."
    )

for path in contact_index[

    "contact_sheet"

].unique():

    if not Path(path).is_file():

        raise FileNotFoundError(path)

for filename, data in candidate_outputs.items():

    saved = pd.read_csv(

        OUTPUT_DIR / filename,

        dtype=str,

        keep_default_na=False,

        encoding="utf-8-sig"

    )

    if len(saved) != len(data):

        raise ValueError(

            f"Saved record count mismatch: "

            f"{filename}"

        )

print("\nOutput validation: PASSED")


# ============================================================
# 25. SAVE FINAL AUDIT REPORT
# ============================================================

report_lines = [

    "=" * 70,

    "COMBINED NEAR-DUPLICATE AND LEAKAGE AUDIT",

    "=" * 70,

    "",

    summary.to_string(index=False),

    "",

    "SIMILARITY DISTRIBUTION",

    similarity_summary.to_string(index=False),

    "",

    "PRIORITY DISTRIBUTION",

    priority_summary.to_string(index=False),

    "",

    "DATASET PAIR DISTRIBUTION",

    dataset_pair_summary.to_string(),

    "",

    "SPLIT PAIR DISTRIBUTION",

    split_pair_summary.to_string(),

    "",

    "METHODOLOGY",

    "64-bit perceptual hash (pHash).",

    "64-bit difference hash (dHash).",

    "Block-based Hamming distance comparisons.",

    "All unique image pairs compared.",

    "Candidates selected using either hash threshold.",

    "",

    "LIMITATIONS",

    "Hash similarity does not prove duplication.",

    "Some modified duplicates may remain undetected.",

    "Candidate categories can overlap.",

    "Manual verification is required.",

    "Contact sheets are generated in limited batches.",

    "Remaining candidates are retained in CSV reports.",

    "Class coverage warnings remain unresolved.",

    "",

    "No original images were deleted.",

    "No original images were modified.",

    "No dataset splits were changed.",

    "",

    "=" * 70

]

report_path = (

    OUTPUT_DIR

    / "21_combined_near_duplicate_report.txt"

)

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)


# ============================================================
# 26. FINAL CONSOLE OUTPUT
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.8.3 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- COMBINED AUDIT SUMMARY ---")

print(
    summary.to_string(index=False)
)

print("\n--- SIMILARITY DISTRIBUTION ---")

print(
    similarity_summary.to_string(index=False)
)

print("\n--- PRIORITY DISTRIBUTION ---")

print(
    priority_summary.to_string(index=False)
)

print("\n--- DATASET PAIR DISTRIBUTION ---")

print(dataset_pair_summary.to_string())

print("\n--- SPLIT PAIR DISTRIBUTION ---")

print(split_pair_summary.to_string())

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nCSV reports generated: 20")

print("Text reports generated: 1")

print("Contact sheets generated:", total_sheets)

print("Elapsed minutes:", elapsed_minutes)

print("\nNo original images were deleted.")

print("No original images were modified.")

print("No dataset splits were changed.")

if not contact_error_df.empty:

    print(
        "\nWARNING: Some contact sheet "
        "previews require investigation."
    )

if not pending_contact_sheets.empty:

    print(
        "\nAdditional contact sheet batches "
        "are required."
    )

if not candidates.empty:

    print(
        "\nManual duplicate verification "
        "is required."
    )

else:

    print(
        "\nNo near-duplicate candidates "
        "detected at the selected thresholds."
    )

print("\nNEXT STEP:")

print(
    "STEP 4.8.3.1 - MANUAL NEAR-DUPLICATE "
    "VERIFICATION AND RESOLUTION"
)

print("=" * 70)
