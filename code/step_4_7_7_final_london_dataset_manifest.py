# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:40:26 2026

@author: Samsung
"""


# ============================================================
# STEP 4.7.7
# FINAL LONDON DATASET MANIFEST
# CONSOLIDATED NEAR-DUPLICATE REVIEW
# ============================================================

from pathlib import Path
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

CLEANED_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "cleaned_dataset"
)

AUDIT_DIR = (
    CLEANED_DIR
    / "near_duplicate_audit"
)

MANIFEST_PATH = (
    CLEANED_DIR
    / "cleaned_london_manifest.csv"
)

CANDIDATES_PATH = (
    AUDIT_DIR
    / "03_all_duplicate_candidates.csv"
)

IMAGE_AUDIT_PATH = (
    CLEANED_DIR
    / "final_audit"
    / "01_complete_image_audit.csv"
)

OUTPUT_DIR = (
    CLEANED_DIR
    / "final_london_dataset"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_INPUT = 1335
EXPECTED_EXCLUSIONS = 16
EXPECTED_FINAL = 1319
EXPECTED_CLASSES = 10
ORIGINAL_TOTAL = 1764

EXPECTED_SPLITS = {
    "training": 910,
    "validation": 207,
    "testing": 202
}

print("=" * 70)
print("STEP 4.7.7 - FINAL LONDON DATASET MANIFEST")
print("=" * 70)


# ============================================================
# 2. LOAD INPUT FILES
# ============================================================

def read_csv(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


df = read_csv(MANIFEST_PATH)

candidates = read_csv(CANDIDATES_PATH)

image_audit = read_csv(IMAGE_AUDIT_PATH)

print("\nCleaned manifest records:", len(df))
print("Duplicate candidate pairs:", len(candidates))

if len(df) != EXPECTED_INPUT:

    raise ValueError(
        f"Expected {EXPECTED_INPUT} images, "
        f"found {len(df)}."
    )

if len(candidates) != 38:

    raise ValueError(
        "Expected exactly 38 candidate pairs."
    )


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

required_manifest_columns = [
    "review_image_id",
    "path",
    "class",
    "final_class",
    "split",
    "original_split",
    "final_decision"
]

required_candidate_columns = [
    "pair_id",
    "image_id_a",
    "image_id_b",
    "class_a",
    "class_b",
    "split_a",
    "split_b",
    "similarity_level",
    "review_priority"
]

required_audit_columns = [
    "image_id",
    "resolved_path",
    "readable"
]

for data, required, name in [

    (
        df,
        required_manifest_columns,
        "Cleaned manifest"
    ),

    (
        candidates,
        required_candidate_columns,
        "Candidate report"
    ),

    (
        image_audit,
        required_audit_columns,
        "Image audit"
    )

]:

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:

        raise ValueError(
            f"{name} missing columns: {missing}"
        )

print("\nRequired column validation: PASSED")


# ============================================================
# 4. NORMALISATION FUNCTIONS
# ============================================================

def normalise_id(value):

    value = str(value).strip()

    if not value.isdigit():

        raise ValueError(
            f"Invalid image ID: {value}"
        )

    return value.zfill(4)


def normalise_class(value):

    value = str(value).strip().lower()

    value = value.replace("_", " ")
    value = value.replace("-", " ")

    return " ".join(value.split())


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

    value = str(value).strip().lower()

    if value not in SPLIT_MAPPING:

        raise ValueError(
            f"Invalid split: {value}"
        )

    return SPLIT_MAPPING[value]


df["review_image_id"] = (
    df["review_image_id"].apply(normalise_id)
)

for col in ["image_id_a", "image_id_b"]:

    candidates[col] = (
        candidates[col].apply(normalise_id)
    )

image_audit["image_id"] = (
    image_audit["image_id"].apply(normalise_id)
)

candidates["pair_id"] = (
    candidates["pair_id"].str.strip()
)

if df["review_image_id"].duplicated().any():

    raise ValueError("Duplicate manifest IDs.")

if candidates["pair_id"].duplicated().any():

    raise ValueError("Duplicate pair IDs.")

if image_audit["image_id"].duplicated().any():

    raise ValueError("Duplicate audit IDs.")

if set(df["review_image_id"]) != set(
    image_audit["image_id"]
):

    raise ValueError(
        "Manifest and image audit IDs differ."
    )


# ============================================================
# 5. RECORD ALL 38 MANUAL REVIEW DECISIONS
# ============================================================

# Format:
# pair number,
# image A,
# image B,
# pair decision,
# review reason

manual_decisions = [

    # Priority contact sheet 001

    (1, "0471", "1406", "KEEP_BOTH",
     "Different landmarks"),

    (2, "0024", "1150", "KEEP_BOTH",
     "Different architectural subjects"),

    (3, "1331", "1675", "KEEP_BOTH",
     "Different photographs"),

    (4, "0024", "1675", "KEEP_BOTH",
     "Different architectural subjects"),

    (5, "0970", "0988", "REMOVE_B",
     "Likely duplicate; retain validation image"),

    (6, "1398", "1492", "REMOVE_A",
     "Likely duplicate; retain validation image"),

    # Priority contact sheet 002

    (7, "1474", "1492", "REMOVE_A",
     "Likely duplicate of validation image"),

    (8, "1492", "1557", "REMOVE_B",
     "Likely colour-adjusted duplicate"),

    (9, "0343", "0363", "REMOVE_B",
     "Near-identical scene and capture date"),

    (10, "0141", "0149", "REMOVE_B",
     "Likely modified duplicate of testing image"),

    (11, "0571", "0693", "REMOVE_A",
     "Highly similar scene; conservative exclusion"),

    (12, "1367", "1455", "KEEP_BOTH",
     "Different framing and illumination"),

    # Priority contact sheet 003

    (13, "0393", "0498", "REMOVE_B",
     "Likely duplicate group; retain testing image"),

    (14, "0335", "0494", "REMOVE_A",
     "Near-identical scene and capture date"),

    (15, "0498", "0507", "REMOVE_BOTH",
     "Both belong to group retained as image 0393"),

    (16, "1399", "1492", "REMOVE_A",
     "Likely modified duplicate"),

    (17, "0393", "0507", "REMOVE_B",
     "Likely duplicate group; retain testing image"),

    (18, "0103", "0158", "KEEP_BOTH",
     "Different foreground and light trails"),

    # Priority contact sheet 004

    (19, "0024", "0099", "KEEP_BOTH",
     "Different viewing angles"),

    (20, "0051", "1675", "KEEP_BOTH",
     "Different architectural subjects"),

    (21, "0471", "1072", "KEEP_BOTH",
     "Different landmarks"),

    (22, "0849", "1675", "KEEP_BOTH",
     "Different photographs"),

    (23, "0976", "1150", "KEEP_BOTH",
     "Different landmarks"),

    (24, "0051", "0849", "KEEP_BOTH",
     "Different landmarks"),

    # Priority contact sheet 005

    (25, "0099", "1150", "KEEP_BOTH",
     "Different landmarks"),

    (26, "1101", "1675", "KEEP_BOTH",
     "Different architectural subjects"),

    # Normal contact sheet 001

    (27, "0047", "0133", "REMOVE_B",
     "Visually identical scene"),

    (28, "1474", "1557", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (29, "1398", "1474", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (30, "1398", "1557", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (31, "1720", "1745", "REMOVE_B",
     "Highly similar Westminster Abbey photographs"),

    (32, "0052", "0087", "KEEP_BOTH",
     "Different traffic and capture conditions"),

    # Normal contact sheet 002

    (33, "1398", "1399", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (34, "1399", "1474", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (35, "1399", "1557", "REMOVE_BOTH",
     "Existing group retained as image 1492"),

    (36, "0010", "0156", "REMOVE_BOTH",
     "Likely variants of testing image 0141"),

    (37, "0954", "0969", "REMOVE_B",
     "Highly similar St Pauls Cathedral photographs"),

    (38, "1072", "1188", "KEEP_BOTH",
     "Different viewpoints of The Shard")

]

review = pd.DataFrame(

    manual_decisions,

    columns=[
        "pair_number",
        "image_id_a",
        "image_id_b",
        "review_decision",
        "review_reason"
    ]

)

review["pair_id"] = review["pair_number"].apply(

    lambda number: f"PAIR_{number:05d}"

)

review["review_method"] = (
    "Visual contact sheet verification"
)

review["decision_source"] = (
    "AI-assisted visual review"
)

if len(review) != 38:

    raise ValueError(
        "Incomplete manual review decisions."
    )

print("\nManual review decisions:", len(review))


# ============================================================
# 6. VERIFY REVIEW PAIRS AGAINST ORIGINAL REPORT
# ============================================================

if set(review["pair_id"]) != set(
    candidates["pair_id"]
):

    raise ValueError(
        "Review pair IDs do not match candidates."
    )

review_mapping = review[[
    "pair_id",
    "image_id_a",
    "image_id_b",
    "review_decision",
    "review_reason",
    "review_method",
    "decision_source"
]]

consolidated = candidates.merge(

    review_mapping,

    on=[
        "pair_id",
        "image_id_a",
        "image_id_b"
    ],

    how="left",

    validate="one_to_one",

    indicator=True

)

if not consolidated["_merge"].eq("both").all():

    mismatches = consolidated[
        consolidated["_merge"].ne("both")
    ]

    print(mismatches.to_string(index=False))

    raise ValueError(
        "Manual decisions do not match "
        "the original candidate image IDs."
    )

consolidated = consolidated.drop(
    columns="_merge"
)

consolidated = consolidated.sort_values(
    "pair_id"
).reset_index(drop=True)

print("Review pair verification: PASSED")


# ============================================================
# 7. VALIDATE CANDIDATE IMAGE LABELS AND SPLITS
# ============================================================

manifest_lookup = df.set_index(
    "review_image_id"
)

for _, row in consolidated.iterrows():

    for side in ["a", "b"]:

        image_id = row[f"image_id_{side}"]

        if image_id not in manifest_lookup.index:

            raise ValueError(
                f"Unknown image ID: {image_id}"
            )

        manifest_row = manifest_lookup.loc[
            image_id
        ]

        if normalise_class(
            row[f"class_{side}"]
        ) != normalise_class(
            manifest_row["final_class"]
        ):

            raise ValueError(
                f"Class mismatch: {image_id}"
            )

        if normalise_split(
            row[f"split_{side}"]
        ) != normalise_split(
            manifest_row["split"]
        ):

            raise ValueError(
                f"Split mismatch: {image_id}"
            )

print("Candidate label and split validation: PASSED")


# ============================================================
# 8. CONSOLIDATE UNIQUE EXCLUSION IDS
# ============================================================

exclusion_records = []

for _, row in consolidated.iterrows():

    decision = row["review_decision"]

    if decision == "KEEP_BOTH":

        remove_ids = []

    elif decision == "REMOVE_A":

        remove_ids = [row["image_id_a"]]

    elif decision == "REMOVE_B":

        remove_ids = [row["image_id_b"]]

    elif decision == "REMOVE_BOTH":

        remove_ids = [
            row["image_id_a"],
            row["image_id_b"]
        ]

    else:

        raise ValueError(
            f"Unknown decision: {decision}"
        )

    for image_id in remove_ids:

        exclusion_records.append({

            "review_image_id": image_id,

            "pair_id": row["pair_id"],

            "review_reason": row["review_reason"]

        })

exclusion_details = pd.DataFrame(
    exclusion_records
)

exclusion_ids = set(
    exclusion_details["review_image_id"]
)

EXPECTED_EXCLUSION_IDS = {

    "0988",
    "1398",
    "1474",
    "1557",
    "0363",
    "0149",
    "0571",
    "0498",
    "0335",
    "1399",
    "0507",
    "0133",
    "1745",
    "0010",
    "0156",
    "0969"

}

if exclusion_ids != EXPECTED_EXCLUSION_IDS:

    raise ValueError(
        "Consolidated exclusion IDs do not "
        "match the expected manual decisions."
    )

if len(exclusion_ids) != EXPECTED_EXCLUSIONS:

    raise ValueError(
        "Unexpected number of unique exclusions."
    )

if not exclusion_ids.issubset(
    set(df["review_image_id"])
):

    raise ValueError(
        "Some exclusion IDs are missing "
        "from the manifest."
    )

print("\nUnique exclusion IDs:", len(exclusion_ids))

for image_id in sorted(exclusion_ids):

    print(" -", image_id)


# ============================================================
# 9. RECORD DUPLICATE GROUP REPRESENTATIVES
# ============================================================

# Each excluded image is linked to a retained
# representative for traceability.

duplicate_groups = [

    ("G01", "0970", ["0988"]),

    ("G02", "1492", [
        "1398", "1399", "1474", "1557"
    ]),

    ("G03", "0343", ["0363"]),

    ("G04", "0141", [
        "0149", "0010", "0156"
    ]),

    ("G05", "0693", ["0571"]),

    ("G06", "0393", [
        "0498", "0507"
    ]),

    ("G07", "0494", ["0335"]),

    ("G08", "0047", ["0133"]),

    ("G09", "1720", ["1745"]),

    ("G10", "0954", ["0969"])

]

group_records = []

for group_id, retained_id, removed_ids in (
    duplicate_groups
):

    if retained_id in exclusion_ids:

        raise ValueError(
            f"Group representative excluded: "
            f"{retained_id}"
        )

    if retained_id not in manifest_lookup.index:

        raise ValueError(
            f"Missing representative: {retained_id}"
        )

    for removed_id in removed_ids:

        retained_class = normalise_class(
            manifest_lookup.loc[
                retained_id, "final_class"
            ]
        )

        removed_class = normalise_class(
            manifest_lookup.loc[
                removed_id, "final_class"
            ]
        )

        if retained_class != removed_class:

            raise ValueError(
                f"Duplicate group class mismatch: "
                f"{group_id}"
            )

        group_records.append({

            "duplicate_group": group_id,

            "retained_image_id": retained_id,

            "excluded_image_id": removed_id,

            "landmark_class": retained_class,

            "retained_split": normalise_split(
                manifest_lookup.loc[
                    retained_id, "split"
                ]
            ),

            "excluded_split": normalise_split(
                manifest_lookup.loc[
                    removed_id, "split"
                ]
            )

        })

group_df = pd.DataFrame(group_records)

if group_df["excluded_image_id"].duplicated().any():

    raise ValueError(
        "An excluded image belongs to multiple groups."
    )

if set(group_df["excluded_image_id"]) != exclusion_ids:

    raise ValueError(
        "Duplicate group exclusions do not reconcile."
    )

print("Duplicate group validation: PASSED")
print("Duplicate groups:", len(duplicate_groups))


# ============================================================
# 10. CREATE FINAL AND EXCLUDED MANIFESTS
# ============================================================

excluded = df[

    df["review_image_id"].isin(exclusion_ids)

].copy()

final_df = df[

    ~df["review_image_id"].isin(exclusion_ids)

].copy()

excluded["duplicate_review_status"] = (
    "EXCLUDED_NEAR_DUPLICATE"
)

final_df["duplicate_review_status"] = "RETAINED"

exclusion_summary = (

    exclusion_details

    .groupby("review_image_id")

    .agg(

        related_pair_ids=(
            "pair_id",
            lambda values: "; ".join(sorted(set(values)))
        ),

        duplicate_exclusion_reason=(
            "review_reason",
            lambda values: "; ".join(sorted(set(values)))
        )

    )

    .reset_index()

)

excluded = excluded.merge(

    exclusion_summary,

    on="review_image_id",

    how="left",

    validate="one_to_one"

)

excluded = excluded.merge(

    group_df[[
        "excluded_image_id",
        "duplicate_group",
        "retained_image_id"
    ]].rename(columns={

        "excluded_image_id": "review_image_id"

    }),

    on="review_image_id",

    how="left",

    validate="one_to_one"

)

if len(final_df) != EXPECTED_FINAL:

    raise ValueError(
        f"Expected {EXPECTED_FINAL} final images, "
        f"found {len(final_df)}."
    )

if len(excluded) != EXPECTED_EXCLUSIONS:

    raise ValueError(
        "Excluded manifest count mismatch."
    )

if len(final_df) + len(excluded) != len(df):

    raise ValueError(
        "Final dataset counts do not reconcile."
    )

if set(final_df["review_image_id"]) & set(
    excluded["review_image_id"]
):

    raise ValueError(
        "Retained and excluded manifests overlap."
    )

print("\nFinal retained images:", len(final_df))
print("Excluded near-duplicates:", len(excluded))


# ============================================================
# 11. VERIFY ALL FLAGGED PAIRS ARE RESOLVED
# ============================================================

retained_ids = set(
    final_df["review_image_id"]
)

flagged_pairs = consolidated[

    consolidated["review_decision"].ne("KEEP_BOTH")

].copy()

unresolved_pairs = flagged_pairs[

    flagged_pairs["image_id_a"].isin(retained_ids)

    & flagged_pairs["image_id_b"].isin(retained_ids)

]

if not unresolved_pairs.empty:

    raise ValueError(
        "Some flagged duplicate pairs "
        "remain in the final manifest."
    )

consolidated["image_a_retained"] = (
    consolidated["image_id_a"].isin(retained_ids)
)

consolidated["image_b_retained"] = (
    consolidated["image_id_b"].isin(retained_ids)
)

print("\nUnresolved flagged pairs:", len(unresolved_pairs))

print("Flagged pair resolution: PASSED")


# ============================================================
# 12. VERIFY CLASS LABELS AND SPLIT PRESERVATION
# ============================================================

if not final_df["class"].apply(
    normalise_class
).equals(

    final_df["final_class"].apply(
        normalise_class
    )

):

    raise ValueError(
        "Final class labels are inconsistent."
    )

if not final_df["split"].apply(
    normalise_split
).equals(

    final_df["original_split"].apply(
        normalise_split
    )

):

    raise ValueError(
        "Original split assignments changed."
    )

original_classes = set(
    df["final_class"].apply(normalise_class)
)

final_classes = set(
    final_df["final_class"].apply(normalise_class)
)

if original_classes != final_classes:

    raise ValueError(
        "Landmark class coverage changed."
    )

if len(final_classes) != EXPECTED_CLASSES:

    raise ValueError(
        "Expected 10 final landmark classes."
    )

print("\nClass label consistency: PASSED")
print("Original split preservation: PASSED")
print("Final landmark classes:", len(final_classes))


# ============================================================
# 13. VERIFY RETAINED IMAGE FILES
# ============================================================

audit_lookup = image_audit.set_index(
    "image_id"
)

missing_files = []

unreadable_files = []

resolved_paths = []

for image_id in final_df["review_image_id"]:

    audit_row = audit_lookup.loc[image_id]

    image_path = Path(
        audit_row["resolved_path"]
    )

    if not image_path.is_file():

        missing_files.append(image_id)

    if audit_row["readable"].strip().lower() != "true":

        unreadable_files.append(image_id)

    resolved_paths.append(
        str(image_path.resolve())
    )

if missing_files:

    raise FileNotFoundError(
        f"Missing retained images: {missing_files}"
    )

if unreadable_files:

    raise ValueError(
        f"Previously unreadable images: "
        f"{unreadable_files}"
    )

if pd.Series(resolved_paths).str.casefold().duplicated().any():

    raise ValueError(
        "Duplicate retained image paths."
    )

print("\nRetained file existence: PASSED")
print("Previous readability audit: PASSED")
print("Retained image path uniqueness: PASSED")


# ============================================================
# 14. CREATE FINAL SPLIT MANIFESTS
# ============================================================

final_split_values = (
    final_df["split"].apply(normalise_split)
)

train_df = final_df[
    final_split_values.eq("training")
].copy()

val_df = final_df[
    final_split_values.eq("validation")
].copy()

test_df = final_df[
    final_split_values.eq("testing")
].copy()

split_manifests = {

    "training": train_df,

    "validation": val_df,

    "testing": test_df

}

for split, data in split_manifests.items():

    if len(data) != EXPECTED_SPLITS[split]:

        raise ValueError(
            f"{split}: expected "
            f"{EXPECTED_SPLITS[split]}, "
            f"found {len(data)}."
        )

if sum(
    len(data)
    for data in split_manifests.values()
) != len(final_df):

    raise ValueError(
        "Final split counts do not reconcile."
    )

train_ids = set(train_df["review_image_id"])
val_ids = set(val_df["review_image_id"])
test_ids = set(test_df["review_image_id"])

if (

    train_ids & val_ids

    or train_ids & test_ids

    or val_ids & test_ids

):

    raise ValueError(
        "Image IDs overlap across dataset splits."
    )

print("\nFinal split validation: PASSED")

for split, data in split_manifests.items():

    print(f"{split.title()}: {len(data)}")


# ============================================================
# 15. CREATE CLASS-SPLIT DISTRIBUTION
# ============================================================

class_split_distribution = pd.crosstab(

    final_df["final_class"],

    final_split_values

).reindex(

    columns=[
        "training",
        "validation",
        "testing"
    ],

    fill_value=0

)

if (class_split_distribution == 0).any().any():

    raise ValueError(
        "At least one landmark class is missing "
        "from a dataset split."
    )

class_split_distribution["total"] = (
    class_split_distribution.sum(axis=1)
)

class_split_distribution.index.name = "class"

class_split_distribution.columns.name = None

print("\n--- FINAL CLASS-SPLIT DISTRIBUTION ---")

print(class_split_distribution.to_string())

print("\nClass coverage across all splits: PASSED")


# ============================================================
# 16. CREATE CLASS-LEVEL CLEANING SUMMARY
# ============================================================

class_summary = pd.DataFrame({

    "before_duplicate_removal":
        df["final_class"].value_counts(),

    "after_duplicate_removal":
        final_df["final_class"].value_counts(),

    "duplicate_exclusions":
        excluded["final_class"].value_counts()

}).fillna(0).astype(int)

class_summary["retention_percentage"] = (

    class_summary["after_duplicate_removal"]

    / class_summary["before_duplicate_removal"]

    * 100

).round(2)

class_summary.index.name = "class"

class_summary = class_summary.sort_index()

if not (

    class_summary["before_duplicate_removal"]

    == class_summary["after_duplicate_removal"]

    + class_summary["duplicate_exclusions"]

).all():

    raise ValueError(
        "Class-level counts do not reconcile."
    )

print("\n--- CLASS CLEANING SUMMARY ---")

print(class_summary.to_string())


# ============================================================
# 17. CREATE SPLIT-LEVEL SUMMARY
# ============================================================

split_order = [
    "training",
    "validation",
    "testing"
]

split_summary = pd.DataFrame(

    index=split_order

)

split_summary["before_duplicate_removal"] = (

    df["split"]

    .apply(normalise_split)

    .value_counts()

    .reindex(split_order, fill_value=0)

)

split_summary["duplicate_exclusions"] = (

    excluded["split"]

    .apply(normalise_split)

    .value_counts()

    .reindex(split_order, fill_value=0)

)

split_summary["final_image_count"] = (

    final_split_values

    .value_counts()

    .reindex(split_order, fill_value=0)

)

split_summary["final_dataset_percentage"] = (

    split_summary["final_image_count"]

    / len(final_df)

    * 100

).round(2)

split_summary.index.name = "split"

if not (

    split_summary["before_duplicate_removal"]

    == split_summary["duplicate_exclusions"]

    + split_summary["final_image_count"]

).all():

    raise ValueError(
        "Split-level counts do not reconcile."
    )

print("\n--- FINAL SPLIT SUMMARY ---")

print(split_summary.to_string())


# ============================================================
# 18. CREATE REVIEW DECISION SUMMARY
# ============================================================

decision_summary = (

    consolidated["review_decision"]

    .value_counts()

    .rename_axis("review_decision")

    .reset_index(name="pair_count")

)

decision_summary["percentage"] = (

    decision_summary["pair_count"]

    / len(consolidated)

    * 100

).round(2)

print("\n--- REVIEW DECISION SUMMARY ---")

print(decision_summary.to_string(index=False))


# ============================================================
# 19. CREATE OVERALL DATASET SUMMARY
# ============================================================

label_exclusions = ORIGINAL_TOTAL - len(df)

total_exclusions = ORIGINAL_TOTAL - len(final_df)

overall_retention = (
    len(final_df) / ORIGINAL_TOTAL * 100
)

duplicate_removal_percentage = (
    len(excluded) / len(df) * 100
)

overall_summary = pd.DataFrame({

    "metric": [

        "Original London images",

        "Label-cleaning exclusions",

        "Images after label cleaning",

        "Candidate pairs reviewed",

        "Near-duplicate groups",

        "Unique near-duplicate exclusions",

        "Final London images",

        "Final landmark classes",

        "Training images",

        "Validation images",

        "Testing images",

        "Total exclusions",

        "Overall retention percentage",

        "Duplicate removal percentage",

        "Unresolved flagged pairs"

    ],

    "value": [

        ORIGINAL_TOTAL,

        label_exclusions,

        len(df),

        len(consolidated),

        len(duplicate_groups),

        len(excluded),

        len(final_df),

        len(final_classes),

        len(train_df),

        len(val_df),

        len(test_df),

        total_exclusions,

        round(overall_retention, 2),

        round(duplicate_removal_percentage, 2),

        len(unresolved_pairs)

    ]

})

print("\n--- OVERALL DATASET SUMMARY ---")

print(overall_summary.to_string(index=False))


# ============================================================
# 20. SAVE FINAL DATASET REPORTS
# ============================================================

output_tables = {

    "01_final_london_manifest.csv":
        final_df,

    "02_final_london_train_manifest.csv":
        train_df,

    "03_final_london_val_manifest.csv":
        val_df,

    "04_final_london_test_manifest.csv":
        test_df,

    "05_excluded_near_duplicates.csv":
        excluded,

    "06_consolidated_duplicate_review.csv":
        consolidated,

    "07_duplicate_group_mapping.csv":
        group_df,

    "08_final_class_split_distribution.csv":
        class_split_distribution.reset_index(),

    "09_final_class_cleaning_summary.csv":
        class_summary.reset_index(),

    "10_final_split_summary.csv":
        split_summary.reset_index(),

    "11_duplicate_review_decision_summary.csv":
        decision_summary,

    "12_final_london_overall_summary.csv":
        overall_summary

}

print("\n--- SAVING FINAL OUTPUTS ---")

for filename, data in output_tables.items():

    output_path = OUTPUT_DIR / filename

    data.to_csv(

        output_path,

        index=False,

        encoding="utf-8-sig"

    )

    print(
        f"SAVED: {filename} | "
        f"Records: {len(data)}"
    )


# ============================================================
# 21. CREATE FINAL TEXT REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "13_final_london_dataset_report.txt"

)

report_lines = [

    "=" * 70,

    "FINAL LONDON LANDMARK DATASET REPORT",

    "=" * 70,

    "",

    overall_summary.to_string(index=False),

    "",

    "FINAL CLASS-SPLIT DISTRIBUTION",

    class_split_distribution.to_string(),

    "",

    "DUPLICATE REVIEW DECISIONS",

    decision_summary.to_string(index=False),

    "",

    "METHODOLOGY",

    "All 38 candidate pairs were visually reviewed.",

    "Review decisions were consolidated by image ID.",

    "Testing and validation representatives were",

    "prioritised for likely cross-split duplicates.",

    "Original split assignments were preserved.",

    "Original class labels after cleaning were preserved.",

    "",

    "LIMITATIONS",

    "Visual decisions were based on contact sheets.",

    "Some exclusions are conservative leakage-prevention",

    "decisions rather than proven identical photographs.",

    "Image 0010 and image 0156 were grouped with",

    "testing image 0141 through visual comparison.",

    "File existence was rechecked; readability results",

    "were taken from the previous integrity audit.",

    "Undetected near-duplicates may remain.",

    "Cross-dataset leakage requires a separate audit.",

    "",

    "No original image files were deleted or modified.",

    "No original images were moved between splits.",

    "",

    "FINAL LONDON MANIFEST VALIDATION: PASSED",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)

print("\nSAVED:", report_path.name)


# ============================================================
# 22. VERIFY ALL GENERATED OUTPUT FILES
# ============================================================

verified_files = 0

for filename, original_data in output_tables.items():

    output_path = OUTPUT_DIR / filename

    saved_data = read_csv(output_path)

    if len(saved_data) != len(original_data):

        raise ValueError(
            f"Saved row count mismatch: {filename}"
        )

    if list(saved_data.columns) != list(
        original_data.columns
    ):

        raise ValueError(
            f"Saved column mismatch: {filename}"
        )

    verified_files += 1

    print(
        f"VERIFIED: {filename} | "
        f"Records: {len(saved_data)}"
    )

if not report_path.is_file():

    raise FileNotFoundError(report_path)

if report_path.stat().st_size == 0:

    raise ValueError(
        "Final report is empty."
    )

verified_files += 1

print("\nOutput verification: PASSED")


# ============================================================
# 23. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.7.7 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\n--- FINAL LONDON DATASET ---")

print("Original London images:", ORIGINAL_TOTAL)

print("Label-cleaning exclusions:", label_exclusions)

print("Images after label cleaning:", len(df))

print("Candidate pairs reviewed:", len(consolidated))

print("Near-duplicate groups:", len(duplicate_groups))

print("Near-duplicate exclusions:", len(excluded))

print("Final London images:", len(final_df))

print("Final landmark classes:", len(final_classes))

print("\n--- FINAL SPLIT DISTRIBUTION ---")

print("Training images:", len(train_df))

print("Validation images:", len(val_df))

print("Testing images:", len(test_df))

print("\n--- FINAL DATASET STATISTICS ---")

print("Total exclusions:", total_exclusions)

print(
    f"Overall retention: "
    f"{overall_retention:.2f}%"
)

print(
    f"Duplicate removal percentage: "
    f"{duplicate_removal_percentage:.2f}%"
)

print("\n--- FINAL VALIDATION ---")

print("Manual review coverage: PASSED")

print("Unique exclusion validation: PASSED")

print("Duplicate group validation: PASSED")

print("Flagged pair resolution: PASSED")

print("Class consistency: PASSED")

print("Split preservation: PASSED")

print("Class coverage: PASSED")

print("File existence: PASSED")

print("Output verification: PASSED")

print("Unresolved flagged pairs:", len(unresolved_pairs))

print("\nReports generated:", verified_files)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nOriginal image files remain unchanged.")

print("=" * 70)
