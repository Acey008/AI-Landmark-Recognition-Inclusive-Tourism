# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 20:31:50 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

# ============================================================
# 1. EXACT PROJECT PATHS
# ============================================================

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

DATA = (
    PROJECT
    / "processed_data"
    / "remaining_dataset_audit"
)

REVIEW = DATA / "combined_near_duplicate_audit"

MANIFEST = (
    DATA
    / "quality_verified_dataset"
    / "04_quality_verified_combined_manifest.csv"
)

OUTPUT = (
    PROJECT
    / "processed_data"
    / "final_combined_review"
    / "model_ready_dataset"
)

print("=" * 70)
print("FINAL DATASET PREPARATION")
print("=" * 70)


def read_csv(path, required):

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip().str.lower()

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}"
        )

    return df


# ============================================================
# 2. RESTORE REMAINING NORMAL DECISIONS
# ============================================================

EXCLUDE_A = {
    532,534,538,540,543,546,550,557,
    565,573,576,578,582,586,587,588,
    589,590,591,593,594,596,601,603,
    605,611,612,615,616,617,620,622,
    627,630,633,664,667,668,674,675
}

KEEP_BOTH = {
    555,566,623,646,647,663,690,762,
    787,799,805,813,840,846,847,850,
    911,912,920,921,925,947,950,951,
    958,970,988,990,992,993,998,999,
    1000,1003,1014,1027,1028,1030,
    1035,1039,1040,1042,1044,1051,
    1056,1058,1059,1060,1061,1062,
    1063,1077,1080,1081,1082,1086,
    1090,1091,1096,1097,1110,1111,
    1118,1121,1122,1123,1124,1125,
    1126,1127,1130,1131,1132,1133,
    1134,1136,1137,1140,1141,1142,
    1143,1145,1146,1148,1178,1180,
    1181,1182,1183,1185,1186,1188,
    1190,1219,1220,1221,1255,1257
}

for start, end in [
    (1099, 1107),
    (1159, 1177),
    (1193, 1217),
    (1225, 1238),
    (1240, 1253)
]:
    KEEP_BOTH.update(range(start, end + 1))

UNCERTAIN = {
    1024, 1029, 1038, 1041,
    1046, 1057, 1098
}

candidates = read_csv(
    REVIEW / "03_all_duplicate_candidates.csv",
    [
        "pair_id", "review_priority",
        "audit_id_a", "audit_id_b",
        "dataset_a", "dataset_b",
        "split_a", "split_b",
        "class_a", "class_b"
    ]
)

candidates["pair_id"] = (
    candidates["pair_id"].str.strip().str.upper()
)

candidates["number"] = (
    candidates["pair_id"]
    .str.split("_")
    .str[-1]
    .astype(int)
)

if (
    len(candidates) != 1257
    or candidates["pair_id"].duplicated().any()
    or set(candidates["number"]) != set(range(1, 1258))
):
    raise ValueError("Original candidate validation failed.")

remaining = candidates[
    candidates["number"].between(529, 1257)
].copy()

if not remaining["review_priority"].str.upper().eq("NORMAL").all():
    raise ValueError("NORMAL candidate priority mismatch.")


def classify(number):

    if number in EXCLUDE_A:
        return "EXCLUDE_A"

    if number in KEEP_BOTH:
        return "KEEP_BOTH"

    if number in UNCERTAIN:
        return "UNCERTAIN"

    return "EXCLUDE_B"


restored = remaining[
    ["pair_id", "review_priority"]
].copy()

restored["decision"] = remaining["number"].map(classify)

restored["reason"] = restored["decision"].map({
    "EXCLUDE_A": "Recovered original exclusion direction",
    "EXCLUDE_B": "Recorded duplicate; direction may be provisional",
    "KEEP_BOTH": "Recorded distinct photographs",
    "UNCERTAIN": "Previous review inconclusive"
})

expected = {
    "EXCLUDE_A": 40,
    "EXCLUDE_B": 503,
    "KEEP_BOTH": 179,
    "UNCERTAIN": 7
}

if Counter(restored["decision"]) != Counter(expected):
    raise ValueError("NORMAL decision count mismatch.")

normal_file = (
    REVIEW / "remaining_normal_review_decisions_final.csv"
)

if normal_file.exists():

    existing = read_csv(
        normal_file, ["pair_id", "decision"]
    )

    if (
        len(existing) != 729
        or dict(zip(existing.pair_id, existing.decision))
        != dict(zip(restored.pair_id, restored.decision))
    ):
        raise ValueError(
            f"Existing NORMAL decisions differ: {normal_file}"
        )

else:

    restored.to_csv(
        normal_file,
        index=False,
        encoding="utf-8-sig"
    )

print("Remaining NORMAL review: PASSED (729 pairs)")


# ============================================================
# 3. CONSOLIDATE ALL REVIEW DECISIONS
# ============================================================

review_files = [
    "critical_duplicate_review_decisions.csv",
    "high_duplicate_review_decisions.csv",
    "normal_duplicate_review_decisions.csv",
    "remaining_high_review_decisions_final.csv",
    "remaining_normal_review_decisions_final.csv"
]

frames = []

for filename in review_files:

    df = read_csv(
        REVIEW / filename,
        ["pair_id", "decision"]
    )

    df = df[["pair_id", "decision"]].copy()

    df["pair_id"] = df["pair_id"].str.strip().str.upper()
    df["decision"] = df["decision"].str.strip().str.upper()

    frames.append(df)

decisions = pd.concat(
    frames,
    ignore_index=True
)

allowed = {
    "EXCLUDE_A",
    "EXCLUDE_B",
    "KEEP_BOTH",
    "UNCERTAIN"
}

if not set(decisions["decision"]).issubset(allowed):
    raise ValueError("Unrecognised review decision.")

if (
    decisions.groupby("pair_id")["decision"].nunique() > 1
).any():
    raise ValueError("Conflicting pair decisions.")

decisions = decisions.drop_duplicates("pair_id")

if set(decisions["pair_id"]) != set(candidates["pair_id"]):
    raise ValueError("Review pair coverage mismatch.")

pairs = candidates.merge(
    decisions,
    on="pair_id",
    validate="one_to_one"
)

print("Combined review consolidation: PASSED")


# ============================================================
# 4. LOAD FINAL QUALITY-VERIFIED MANIFEST
# ============================================================

manifest = read_csv(
    MANIFEST,
    [
        "audit_id",
        "dataset",
        "split",
        "class",
        "resolved_path"
    ]
)

if (
    manifest["audit_id"].duplicated().any()
    or manifest["audit_id"].eq("").any()
    or manifest["resolved_path"].eq("").any()
):
    raise ValueError("Invalid image IDs or paths.")

info = manifest.set_index("audit_id")

pair_images = (
    set(pairs["audit_id_a"])
    | set(pairs["audit_id_b"])
)

if not pair_images.issubset(set(info.index)):
    raise ValueError("Candidate images missing from manifest.")


def normalise_split(value):

    value = value.strip().lower()

    return {
        "train": "training",
        "valid": "validation",
        "val": "validation",
        "test": "testing"
    }.get(value, value)


# Verify candidate metadata against manifest

for row in pairs.to_dict("records"):

    for side in ("a", "b"):

        image_id = row[f"audit_id_{side}"]

        for field in ("dataset", "class"):

            if (
                info.at[image_id, field].strip().lower()
                != row[f"{field}_{side}"].strip().lower()
            ):
                raise ValueError(
                    f"Metadata mismatch: {image_id}"
                )

        if (
            normalise_split(info.at[image_id, "split"])
            != normalise_split(row[f"split_{side}"])
        ):
            raise ValueError(
                f"Split mismatch: {image_id}"
            )


# ============================================================
# 5. CONSTRUCT DUPLICATE GROUPS
# ============================================================

duplicates = pairs[
    pairs["decision"].isin(["EXCLUDE_A", "EXCLUDE_B"])
].copy()

uncertain = pairs[
    pairs["decision"] == "UNCERTAIN"
].copy()

adjacency = defaultdict(set)

edge_ids = {}

for row in duplicates.itertuples(index=False):

    a = row.audit_id_a
    b = row.audit_id_b

    if (
        a == b
        or info.at[a, "class"] != info.at[b, "class"]
        or info.at[a, "dataset"] != info.at[b, "dataset"]
    ):
        raise ValueError(
            f"Invalid duplicate: {row.pair_id}"
        )

    adjacency[a].add(b)
    adjacency[b].add(a)

    edge_ids[frozenset((a, b))] = row.pair_id

groups = {}

group_number = 0

for image_id in sorted(adjacency):

    if image_id in groups:
        continue

    group_number += 1

    group_id = f"DUP_GROUP_{group_number:06d}"

    groups[image_id] = group_id

    stack = [image_id]

    while stack:

        current = stack.pop()

        for neighbour in sorted(adjacency[current]):

            if neighbour not in groups:

                groups[neighbour] = group_id
                stack.append(neighbour)


# Check conflicting non-duplicate decisions

for row in pairs[
    pairs["decision"] == "KEEP_BOTH"
].itertuples(index=False):

    a = row.audit_id_a
    b = row.audit_id_b

    if a in groups and groups[a] == groups.get(b):

        raise ValueError(
            f"Contradictory group: {row.pair_id}"
        )

print("Duplicate groups constructed:", group_number)


# ============================================================
# 6. SELECT DUPLICATE REPRESENTATIVES
# ============================================================

protected = set()

for row in uncertain.itertuples(index=False):

    a = row.audit_id_a
    b = row.audit_id_b

    if (
        normalise_split(info.at[a, "split"]) != "training"
        or normalise_split(info.at[b, "split"]) != "training"
        or info.at[a, "dataset"] != info.at[b, "dataset"]
        or info.at[a, "class"] != info.at[b, "class"]
    ):
        raise ValueError(
            f"Uncertain evaluation or mixed-class pair: {row.pair_id}"
        )

    protected.update([a, b])

split_priority = {
    "training": 1,
    "validation": 2,
    "testing": 3,
    "unseen": 4
}


def representative_rank(image_id):

    split = normalise_split(
        info.at[image_id, "split"]
    )

    if split not in split_priority:
        raise ValueError(f"Unknown split: {split}")

    return (
        -split_priority[split],
        -(image_id in protected),
        -len(adjacency[image_id]),
        image_id
    )


retained = set()
removed = {}

for image_id in sorted(
    adjacency,
    key=representative_rank
):

    matches = adjacency[image_id] & retained

    if matches:

        removed[image_id] = min(
            matches,
            key=representative_rank
        )

    else:

        retained.add(image_id)


# ============================================================
# 7. CREATE AND VALIDATE FINAL MODEL DATASET
# ============================================================

kept_ids = set(info.index) - set(removed)

final_manifest = manifest[
    manifest["audit_id"].isin(kept_ids)
].copy()

# Verify that no confirmed duplicate pair remains

for a, b in zip(
    duplicates["audit_id_a"],
    duplicates["audit_id_b"]
):

    if a in kept_ids and b in kept_ids:
        raise ValueError(
            "Confirmed duplicate pair remains."
        )

# Ensure every excluded image has a retained direct duplicate

for a, b in removed.items():

    if b not in kept_ids or b not in adjacency[a]:
        raise ValueError(
            "Invalid retained representative."
        )

# Verify class coverage

coverage_columns = [
    "dataset", "split", "class"
]

before = manifest.groupby(
    coverage_columns
).size()

after = final_manifest.groupby(
    coverage_columns
).size()

lost_classes = before.index.difference(after.index)

if len(lost_classes):

    raise ValueError(
        f"Class/split coverage lost: {list(lost_classes)}"
    )


# ============================================================
# 8. SAVE FINAL REPORTS
# ============================================================

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

exclusions = pd.DataFrame([
    {
        "excluded_audit_id": a,
        "retained_audit_id": b,
        "group_id": groups[a],
        "confirmed_pair_id": edge_ids[frozenset((a, b))],
        "excluded_split": info.at[a, "split"],
        "retained_split": info.at[b, "split"]
    }
    for a, b in sorted(removed.items())
])

uncertain["image_a_retained"] = (
    uncertain["audit_id_a"].isin(kept_ids)
)

uncertain["image_b_retained"] = (
    uncertain["audit_id_b"].isin(kept_ids)
)

summary = pd.DataFrame([
    ["Quality-verified images", len(manifest)],
    ["Reviewed candidate pairs", len(pairs)],
    ["Confirmed duplicate pairs", len(duplicates)],
    ["Duplicate groups", group_number],
    ["Uncertain pairs", len(uncertain)],
    ["Excluded images", len(removed)],
    ["Final model images", len(final_manifest)],
    ["Confirmed duplicate pairs remaining", 0]
], columns=["Metric", "Value"])

final_manifest.to_csv(
    OUTPUT / "final_model_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

exclusions.to_csv(
    OUTPUT / "duplicate_exclusions.csv",
    index=False,
    encoding="utf-8-sig"
)

uncertain.to_csv(
    OUTPUT / "uncertain_pair_status.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.to_csv(
    OUTPUT / "dataset_preparation_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. FINAL CONSOLE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL DATASET PREPARATION COMPLETED")
print("=" * 70)

print(summary.to_string(index=False))

print("\n--- FINAL DATASET DISTRIBUTION ---")

print(
    final_manifest.groupby(
        ["dataset", "split"]
    ).size().to_string()
)

print("\nClass/split coverage validation: PASSED")
print("Original images modified: NO")
print("Original images deleted: NO")

print("\nFinal reports saved in:")
print(OUTPUT)

print("\n" + "=" * 70)
print("NEXT STEP: MODEL TRAINING")
print("=" * 70)