# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 20:04:57 2026

@author: Samsung
"""


# ============================================================
# FINAL COMBINED NEAR-DUPLICATE REVIEW
# PART 2: MASTER REVIEW DECISION CONSOLIDATION
# ============================================================

from pathlib import Path
import pandas as pd
import re

# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED_DIR = PROJECT_DIR / "processed_data"

OUTPUT_DIR = PROCESSED_DIR / "final_combined_review"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INVENTORY_PATH = OUTPUT_DIR / "review_file_inventory.csv"

if not INVENTORY_PATH.exists():
    raise FileNotFoundError(
        f"Inventory file not found:\n{INVENTORY_PATH}"
    )

print("=" * 75)
print("FINAL COMBINED REVIEW DECISION CONSOLIDATION")
print("=" * 75)

# ============================================================
# 2. CONFIGURATION
# ============================================================

PAIR_COLUMNS = [
    "pair_id",
    "combined_pair_id",
    "duplicate_pair_id"
]

DECISION_COLUMNS = [
    "final_decision",
    "manual_decision",
    "review_decision",
    "human_decision",
    "decision"
]

IMAGE_A_COLUMNS = [
    "image_a",
    "image_a_id",
    "image_id_a",
    "audit_id_a",
    "a_audit_id",
    "audit_image_id_a",
    "a_image_id",
    "id_a"
]

IMAGE_B_COLUMNS = [
    "image_b",
    "image_b_id",
    "image_id_b",
    "audit_id_b",
    "b_audit_id",
    "audit_image_id_b",
    "b_image_id",
    "id_b"
]

REASON_COLUMNS = [
    "final_reason",
    "review_reason",
    "manual_reason",
    "reason",
    "notes",
    "review_notes"
]

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def read_csv_file(path):

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    return df


def find_column(df, candidates):

    for col in candidates:

        if col in df.columns:
            return col

    return None


def normalize_pair_id(value):

    value = str(value).strip().upper()

    match = re.fullmatch(
        r"COMBINED_PAIR_(\d+)",
        value
    )

    if match:

        return (
            f"COMBINED_PAIR_{int(match.group(1)):06d}"
        )

    return ""


def normalize_decision(value):

    value = str(value).strip().upper()

    value = re.sub(
        r"[\s\-]+",
        "_",
        value
    )

    duplicate_values = {
        "DUPLICATE",
        "CONFIRMED_DUPLICATE",
        "NEAR_DUPLICATE",
        "CONFIRMED_NEAR_DUPLICATE",
        "SAME_IMAGE",
        "SAME_SOURCE",
        "EXCLUDE_A",
        "EXCLUDE_B",
        "REMOVE_A",
        "REMOVE_B"
    }

    non_duplicate_values = {
        "NOT_DUPLICATE",
        "NON_DUPLICATE",
        "NOT_A_DUPLICATE",
        "KEEP_BOTH",
        "DIFFERENT_IMAGES",
        "DIFFERENT_IMAGE",
        "FALSE_POSITIVE",
        "CONFIRMED_NON_DUPLICATE"
    }

    uncertain_values = {
        "UNCERTAIN",
        "UNSURE",
        "AMBIGUOUS",
        "NEEDS_REVIEW",
        "REVIEW_REQUIRED"
    }

    pending_values = {
        "",
        "BLANK",
        "PENDING",
        "POSSIBLE",
        "LIKELY",
        "UNREVIEWED",
        "NOT_REVIEWED",
        "NAN",
        "NONE"
    }

    if value in duplicate_values:
        return "DUPLICATE"

    if value in non_duplicate_values:
        return "NOT_DUPLICATE"

    if value in uncertain_values:
        return "UNCERTAIN"

    if value in pending_values:
        return "PENDING"

    return "UNRECOGNIZED"


def normalize_image_id(value):

    return str(value).strip().upper()


# ============================================================
# 4. LOAD PREVIOUS FILE INVENTORY
# ============================================================

inventory = read_csv_file(INVENTORY_PATH)

if "relative_path" not in inventory.columns:

    raise ValueError(
        "relative_path column missing from inventory."
    )

print("\nInventory loaded successfully.")
print(f"Inventory records: {len(inventory):,}")

# ============================================================
# 5. LOCATE EXISTING SOURCE FILES
# ============================================================

source_files = []

for relative_path in inventory["relative_path"]:

    path = PROJECT_DIR / relative_path

    if (
        path.exists()
        and path.is_file()
        and path.suffix.lower() == ".csv"
        and OUTPUT_DIR not in path.parents
    ):

        source_files.append(path)

source_files = sorted(set(source_files))

print(f"Existing source files: {len(source_files):,}")

if not source_files:

    raise RuntimeError(
        "No existing source CSV files were found."
    )

# ============================================================
# 6. INITIALIZE RECORD COLLECTIONS
# ============================================================

candidate_records = []
decision_records = []
source_log = []
read_errors = []
unrecognized_records = []

# ============================================================
# 7. EXTRACT CANDIDATES AND DECISIONS
# ============================================================

print("\nScanning combined pair records...")

for number, path in enumerate(source_files, start=1):

    relative_path = str(
        path.relative_to(PROJECT_DIR)
    )

    try:

        df = read_csv_file(path)

        pair_col = find_column(
            df,
            PAIR_COLUMNS
        )

        if pair_col is None:
            continue

        df["_normalized_pair_id"] = (
            df[pair_col].map(normalize_pair_id)
        )

        df = df[
            df["_normalized_pair_id"] != ""
        ].copy()

        if df.empty:
            continue

        decision_cols = [
            col for col in DECISION_COLUMNS
            if col in df.columns
        ]

        image_a_col = find_column(
            df,
            IMAGE_A_COLUMNS
        )

        image_b_col = find_column(
            df,
            IMAGE_B_COLUMNS
        )

        reason_col = find_column(
            df,
            REASON_COLUMNS
        )

        valid_decision_count = 0

        for _, row in df.iterrows():

            pair_id = row["_normalized_pair_id"]

            image_a = (
                normalize_image_id(row[image_a_col])
                if image_a_col else ""
            )

            image_b = (
                normalize_image_id(row[image_b_col])
                if image_b_col else ""
            )

            reason = (
                str(row[reason_col]).strip()
                if reason_col else ""
            )

            candidate_records.append({
                "pair_id": pair_id,
                "image_a": image_a,
                "image_b": image_b,
                "source_file": relative_path
            })

            for decision_col in decision_cols:

                raw_decision = str(
                    row[decision_col]
                ).strip()

                normalized = normalize_decision(
                    raw_decision
                )

                if normalized == "PENDING":
                    continue

                record = {
                    "pair_id": pair_id,
                    "image_a": image_a,
                    "image_b": image_b,
                    "raw_decision": raw_decision,
                    "normalized_decision": normalized,
                    "reason": reason,
                    "decision_column": decision_col,
                    "source_file": relative_path
                }

                if normalized == "UNRECOGNIZED":

                    unrecognized_records.append(
                        record
                    )

                else:

                    decision_records.append(record)

                    valid_decision_count += 1

        source_log.append({
            "source_file": relative_path,
            "combined_pair_rows": len(df),
            "decision_records": valid_decision_count,
            "pair_column": pair_col,
            "decision_columns": " | ".join(
                decision_cols
            ),
            "image_a_column": image_a_col or "",
            "image_b_column": image_b_col or ""
        })

        print(
            f"[{number}/{len(source_files)}] "
            f"{path.name}: "
            f"{len(df):,} pair rows, "
            f"{valid_decision_count:,} decisions"
        )

    except Exception as error:

        read_errors.append({
            "source_file": relative_path,
            "error": str(error)
        })

        print(f"WARNING: {path.name}: {error}")

# ============================================================
# 8. CREATE DATAFRAMES
# ============================================================

candidate_columns = [
    "pair_id",
    "image_a",
    "image_b",
    "source_file"
]

decision_columns = [
    "pair_id",
    "image_a",
    "image_b",
    "raw_decision",
    "normalized_decision",
    "reason",
    "decision_column",
    "source_file"
]

candidates_df = pd.DataFrame(
    candidate_records,
    columns=candidate_columns
).drop_duplicates()

decisions_df = pd.DataFrame(
    decision_records,
    columns=decision_columns
).drop_duplicates()

unrecognized_df = pd.DataFrame(
    unrecognized_records,
    columns=decision_columns
).drop_duplicates()

source_log_df = pd.DataFrame(
    source_log,
    columns=[
        "source_file",
        "combined_pair_rows",
        "decision_records",
        "pair_column",
        "decision_columns",
        "image_a_column",
        "image_b_column"
    ]
)

errors_df = pd.DataFrame(
    read_errors,
    columns=[
        "source_file",
        "error"
    ]
)

if candidates_df.empty:

    raise RuntimeError(
        "No combined candidate pairs were detected."
    )

print("\nCandidate extraction completed.")

print(
    f"Candidate records: {len(candidates_df):,}"
)

print(
    f"Extracted decision records: "
    f"{len(decisions_df):,}"
)

# ============================================================
# 9. IDENTIFY UNIQUE COMBINED PAIRS
# ============================================================

all_pair_ids = sorted(
    candidates_df["pair_id"].unique()
)

print(
    f"Unique combined pair IDs: "
    f"{len(all_pair_ids):,}"
)

# Group records for efficient lookup

candidate_groups = {
    pair_id: group
    for pair_id, group
    in candidates_df.groupby("pair_id")
}

decision_groups = {
    pair_id: group
    for pair_id, group
    in decisions_df.groupby("pair_id")
}

unrecognized_ids = set(
    unrecognized_df["pair_id"]
)

# ============================================================
# 10. CONSOLIDATE EACH PAIR
# ============================================================

master_records = []

for pair_id in all_pair_ids:

    pair_candidates = candidate_groups[pair_id]

    pair_decisions = decision_groups.get(
        pair_id,
        pd.DataFrame(columns=decision_columns)
    )

    # --------------------------------------------------------
    # Validate image identity
    # --------------------------------------------------------

    complete_image_pairs = {
        tuple(sorted((a, b)))
        for a, b in zip(
            pair_candidates["image_a"],
            pair_candidates["image_b"]
        )
        if a and b
    }

    image_a = ""
    image_b = ""

    identity_status = "MISSING_IMAGE_IDS"

    if len(complete_image_pairs) == 1:

        image_a, image_b = next(
            iter(complete_image_pairs)
        )

        if image_a == image_b:

            identity_status = "SELF_PAIR"

        else:

            identity_status = "VALID"

    elif len(complete_image_pairs) > 1:

        identity_status = "CONFLICT"

    # --------------------------------------------------------
    # Resolve review decisions
    # --------------------------------------------------------

    unique_decisions = set(
        pair_decisions["normalized_decision"]
    )

    if pair_id in unrecognized_ids:

        final_decision = "UNRECOGNIZED"

    elif not unique_decisions:

        final_decision = "MISSING"

    elif len(unique_decisions) > 1:

        final_decision = "CONFLICT"

    else:

        final_decision = next(
            iter(unique_decisions)
        )

    # --------------------------------------------------------
    # Preserve decision provenance
    # --------------------------------------------------------

    raw_decisions = sorted(
        set(pair_decisions["raw_decision"])
    )

    reasons = sorted({
        reason
        for reason in pair_decisions["reason"]
        if reason
    })

    decision_sources = sorted(
        set(pair_decisions["source_file"])
    )

    candidate_sources = sorted(
        set(pair_candidates["source_file"])
    )

    master_records.append({
        "pair_id": pair_id,
        "image_a": image_a,
        "image_b": image_b,
        "final_decision": final_decision,
        "identity_status": identity_status,
        "raw_decisions": " | ".join(
            raw_decisions
        ),
        "review_reasons": " | ".join(
            reasons
        ),
        "decision_record_count": len(
            pair_decisions
        ),
        "decision_sources": " | ".join(
            decision_sources
        ),
        "candidate_sources": " | ".join(
            candidate_sources
        )
    })

master_df = pd.DataFrame(master_records)

master_df = master_df.sort_values(
    "pair_id"
).reset_index(drop=True)

# ============================================================
# 11. SEPARATE DECISION CATEGORIES
# ============================================================

duplicates_df = master_df[
    master_df["final_decision"] == "DUPLICATE"
].copy()

non_duplicates_df = master_df[
    master_df["final_decision"] == "NOT_DUPLICATE"
].copy()

missing_df = master_df[
    master_df["final_decision"] == "MISSING"
].copy()

conflicts_df = master_df[
    master_df["final_decision"] == "CONFLICT"
].copy()

uncertain_df = master_df[
    master_df["final_decision"] == "UNCERTAIN"
].copy()

unrecognized_pairs_df = master_df[
    master_df["final_decision"] == "UNRECOGNIZED"
].copy()

identity_issues_df = master_df[
    master_df["identity_status"] != "VALID"
].copy()

# ============================================================
# 12. CHECK PAIR NUMBER COVERAGE
# ============================================================

# Pair number 1257 was the final pair in Sheet 122.
# Missing numbers are diagnostic only, because earlier
# filtering may have intentionally removed some pairs.

EXPECTED_LAST_PAIR = 1257

expected_pair_ids = {
    f"COMBINED_PAIR_{number:06d}"
    for number in range(
        1,
        EXPECTED_LAST_PAIR + 1
    )
}

observed_pair_ids = set(
    master_df["pair_id"]
)

absent_pair_ids = sorted(
    expected_pair_ids - observed_pair_ids
)

absent_pairs_df = pd.DataFrame({
    "pair_id": absent_pair_ids
})

# ============================================================
# 13. CALCULATE CONSOLIDATION STATISTICS
# ============================================================

total_pairs = len(master_df)

duplicate_count = len(duplicates_df)

non_duplicate_count = len(non_duplicates_df)

missing_count = len(missing_df)

conflict_count = len(conflicts_df)

uncertain_count = len(uncertain_df)

unrecognized_count = len(unrecognized_pairs_df)

resolved_count = (
    duplicate_count + non_duplicate_count
)

unresolved_count = (
    missing_count
    + conflict_count
    + uncertain_count
    + unrecognized_count
)

completion_percentage = (
    resolved_count / total_pairs * 100
    if total_pairs else 0
)

duplicate_percentage = (
    duplicate_count / total_pairs * 100
    if total_pairs else 0
)

# ============================================================
# 14. VALIDATE CONSOLIDATION
# ============================================================

if master_df["pair_id"].duplicated().any():

    raise ValueError(
        "Duplicate pair IDs in master dataframe."
    )

if resolved_count + unresolved_count != total_pairs:

    raise ValueError(
        "Decision category counts do not reconcile."
    )

if set(duplicates_df["pair_id"]).intersection(
    non_duplicates_df["pair_id"]
):

    raise ValueError(
        "Overlapping duplicate and non-duplicate IDs."
    )

if set(master_df["pair_id"]) != observed_pair_ids:

    raise ValueError(
        "Master pair coverage mismatch."
    )

print("\nInternal consolidation validation: PASSED")

# ============================================================
# 15. DETERMINE READINESS
# ============================================================

if (
    unresolved_count == 0
    and len(identity_issues_df) == 0
    and len(errors_df) == 0
    and len(absent_pairs_df) == 0
):

    readiness = "READY_FOR_DUPLICATE_GROUPING"

else:

    readiness = "REQUIRES_REVIEW"

# ============================================================
# 16. CREATE SUMMARY REPORT
# ============================================================

summary_df = pd.DataFrame(
    [
        ("Source CSV files scanned", len(source_files)),
        ("Combined pair source files", len(source_log_df)),
        ("Unique combined pairs", total_pairs),
        ("Confirmed duplicate pairs", duplicate_count),
        ("Confirmed non-duplicate pairs", non_duplicate_count),
        ("Missing decisions", missing_count),
        ("Conflicting decisions", conflict_count),
        ("Uncertain decisions", uncertain_count),
        ("Unrecognized decisions", unrecognized_count),
        ("Resolved pairs", resolved_count),
        ("Unresolved pairs", unresolved_count),
        ("Review completion percentage",
         round(completion_percentage, 2)),
        ("Duplicate percentage",
         round(duplicate_percentage, 2)),
        ("Image identity issues", len(identity_issues_df)),
        ("Absent expected pair IDs", len(absent_pairs_df)),
        ("Source read errors", len(errors_df)),
        ("Readiness status", readiness)
    ],
    columns=["metric", "value"]
)

# ============================================================
# 17. SAVE ALL OUTPUT FILES
# ============================================================

output_files = {
    "master_combined_review_decisions.csv":
        master_df,

    "confirmed_duplicate_pairs.csv":
        duplicates_df,

    "confirmed_non_duplicate_pairs.csv":
        non_duplicates_df,

    "missing_review_decisions.csv":
        missing_df,

    "conflicting_review_decisions.csv":
        conflicts_df,

    "uncertain_review_decisions.csv":
        uncertain_df,

    "unrecognized_review_decisions.csv":
        unrecognized_df,

    "image_identity_issues.csv":
        identity_issues_df,

    "absent_expected_pair_ids.csv":
        absent_pairs_df,

    "all_extracted_candidate_records.csv":
        candidates_df,

    "all_extracted_review_decisions.csv":
        decisions_df,

    "consolidation_source_log.csv":
        source_log_df,

    "consolidation_read_errors.csv":
        errors_df,

    "final_review_consolidation_summary.csv":
        summary_df
}

print("\nSaving consolidation reports...")

for filename, dataframe in output_files.items():

    output_path = OUTPUT_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Saved: {filename} "
        f"({len(dataframe):,} rows)"
    )

# ============================================================
# 18. VERIFY SAVED FILES
# ============================================================

for filename, dataframe in output_files.items():

    output_path = OUTPUT_DIR / filename

    if not output_path.exists():

        raise FileNotFoundError(output_path)

    saved_df = read_csv_file(output_path)

    if len(saved_df) != len(dataframe):

        raise ValueError(
            f"Saved row count mismatch: {filename}"
        )

print("\nSaved report validation: PASSED")

# ============================================================
# 19. DISPLAY MISSING DECISION SAMPLE
# ============================================================

if missing_count > 0:

    print("\n" + "=" * 75)
    print("MISSING REVIEW DECISIONS - FIRST 20")
    print("=" * 75)

    print(
        missing_df[
            ["pair_id", "image_a", "image_b"]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 20. DISPLAY CONFLICT SAMPLE
# ============================================================

if conflict_count > 0:

    print("\n" + "=" * 75)
    print("CONFLICTING DECISIONS - FIRST 20")
    print("=" * 75)

    print(
        conflicts_df[
            ["pair_id", "raw_decisions"]
        ].head(20).to_string(index=False)
    )

# ============================================================
# 21. FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL COMBINED REVIEW CONSOLIDATION COMPLETED")
print("=" * 75)

print(f"Total unique pairs       : {total_pairs:,}")

print(f"Confirmed duplicates     : {duplicate_count:,}")

print(f"Confirmed non-duplicates : {non_duplicate_count:,}")

print(f"Missing decisions        : {missing_count:,}")

print(f"Conflicting decisions    : {conflict_count:,}")

print(f"Uncertain decisions      : {uncertain_count:,}")

print(f"Unrecognized decisions   : {unrecognized_count:,}")

print(f"Resolved pairs           : {resolved_count:,}")

print(f"Unresolved pairs         : {unresolved_count:,}")

print(
    f"Review completion        : "
    f"{completion_percentage:.2f}%"
)

print(
    f"Duplicate percentage     : "
    f"{duplicate_percentage:.2f}%"
)

print(
    f"Image identity issues    : "
    f"{len(identity_issues_df):,}"
)

print(
    f"Absent expected pair IDs : "
    f"{len(absent_pairs_df):,}"
)

print(
    f"Source read errors       : "
    f"{len(errors_df):,}"
)

print(
    f"Reports generated        : "
    f"{len(output_files)}"
)

print("\nInternal validation      : PASSED")
print("Saved report validation  : PASSED")

print(f"\nREADINESS STATUS: {readiness}")

print("\nOriginal images modified : NO")
print("Original images deleted  : NO")
print("Source CSV files modified: NO")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

if readiness == "READY_FOR_DUPLICATE_GROUPING":

    print("\nNEXT STEP:")
    print("Connected duplicate group construction.")

else:

    print("\nNEXT STEP:")
    print("Resolve missing decisions, conflicts,")
    print("identity issues or source coverage issues")
    print("before duplicate group construction.")

print("=" * 75)
