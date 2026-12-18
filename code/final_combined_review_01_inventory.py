# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 20:00:08 2026

@author: Samsung
"""


# ============================================================
# FINAL COMBINED NEAR-DUPLICATE REVIEW
# PART 1: REVIEW FILE INVENTORY
# ============================================================

from pathlib import Path
import pandas as pd

# ============================================================
# 1. PROJECT DIRECTORY
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED_DIR = PROJECT_DIR / "processed_data"

OUTPUT_DIR = (
    PROCESSED_DIR / "final_combined_review"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not PROCESSED_DIR.exists():
    raise FileNotFoundError(
        f"Directory not found: {PROCESSED_DIR}"
    )

print("=" * 75)
print("FINAL COMBINED REVIEW - FILE INVENTORY")
print("=" * 75)

# ============================================================
# 2. LOCATE CSV FILES
# ============================================================

csv_files = sorted(
    PROCESSED_DIR.rglob("*.csv")
)

keywords = [
    "duplicate",
    "review",
    "decision",
    "combined",
    "audit",
    "manifest",
    "remaining"
]

candidate_files = [
    path for path in csv_files
    if any(
        word in path.name.lower()
        for word in keywords
    )
    and OUTPUT_DIR not in path.parents
]

print(f"\nTotal CSV files found: {len(csv_files)}")
print(f"Relevant CSV files found: {len(candidate_files)}")

# ============================================================
# 3. INSPECT FILE STRUCTURES
# ============================================================

inventory = []
decision_inventory = []
pair_inventory = []
errors = []

for number, path in enumerate(candidate_files, start=1):

    try:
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

        relative_path = str(
            path.relative_to(PROJECT_DIR)
        )

        pair_col = next(
            (
                col for col in [
                    "pair_id",
                    "combined_pair_id",
                    "duplicate_pair_id"
                ]
                if col in df.columns
            ),
            None
        )

        decision_col = next(
            (
                col for col in [
                    "final_decision",
                    "manual_decision",
                    "review_decision",
                    "decision"
                ]
                if col in df.columns
            ),
            None
        )

        inventory.append({
            "file_name": path.name,
            "relative_path": relative_path,
            "rows": len(df),
            "column_count": len(df.columns),
            "columns": " | ".join(df.columns),
            "has_pair_id": pair_col is not None,
            "has_decision": decision_col is not None
        })

        # Inspect files containing pair identifiers

        if pair_col is not None:

            pair_ids = (
                df[pair_col]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            combined_ids = pair_ids[
                pair_ids.str.fullmatch(
                    r"COMBINED_PAIR_\d+"
                )
            ]

            pair_inventory.append({
                "file_name": path.name,
                "relative_path": relative_path,
                "total_rows": len(df),
                "combined_pair_rows": len(combined_ids),
                "unique_combined_pairs": (
                    combined_ids.nunique()
                ),
                "repeated_combined_pair_rows": (
                    len(combined_ids)
                    - combined_ids.nunique()
                ),
                "first_pair_id": (
                    combined_ids.min()
                    if len(combined_ids) else ""
                ),
                "last_pair_id": (
                    combined_ids.max()
                    if len(combined_ids) else ""
                ),
                "decision_column": decision_col or ""
            })

        # Inspect decision values

        if decision_col is not None:

            decisions = (
                df[decision_col]
                .astype(str)
                .str.strip()
                .str.upper()
                .replace("", "BLANK")
            )

            for decision, count in (
                decisions.value_counts().items()
            ):

                decision_inventory.append({
                    "file_name": path.name,
                    "relative_path": relative_path,
                    "decision_column": decision_col,
                    "decision": decision,
                    "count": int(count)
                })

        print(
            f"[{number}/{len(candidate_files)}] "
            f"{path.name}: {len(df):,} rows"
        )

    except Exception as error:

        errors.append({
            "file_name": path.name,
            "relative_path": str(
                path.relative_to(PROJECT_DIR)
            ),
            "error": str(error)
        })

        print(f"WARNING: {path.name}: {error}")

# ============================================================
# 4. CREATE INVENTORY DATAFRAMES
# ============================================================

inventory_df = pd.DataFrame(
    inventory,
    columns=[
        "file_name",
        "relative_path",
        "rows",
        "column_count",
        "columns",
        "has_pair_id",
        "has_decision"
    ]
)

decision_df = pd.DataFrame(
    decision_inventory,
    columns=[
        "file_name",
        "relative_path",
        "decision_column",
        "decision",
        "count"
    ]
)

pair_df = pd.DataFrame(
    pair_inventory,
    columns=[
        "file_name",
        "relative_path",
        "total_rows",
        "combined_pair_rows",
        "unique_combined_pairs",
        "repeated_combined_pair_rows",
        "first_pair_id",
        "last_pair_id",
        "decision_column"
    ]
)

errors_df = pd.DataFrame(
    errors,
    columns=[
        "file_name",
        "relative_path",
        "error"
    ]
)

# ============================================================
# 5. SAVE INVENTORY REPORTS
# ============================================================

reports = {
    "review_file_inventory.csv": inventory_df,
    "review_decision_inventory.csv": decision_df,
    "combined_pair_inventory.csv": pair_df,
    "inventory_read_errors.csv": errors_df
}

for filename, dataframe in reports.items():

    output_path = OUTPUT_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 6. DISPLAY COMBINED PAIR FILES
# ============================================================

print("\n" + "=" * 75)
print("COMBINED PAIR FILES")
print("=" * 75)

combined_files = pair_df[
    pair_df["combined_pair_rows"] > 0
]

if combined_files.empty:

    print("No combined pair files detected.")

else:

    display_columns = [
        "file_name",
        "combined_pair_rows",
        "unique_combined_pairs",
        "first_pair_id",
        "last_pair_id",
        "decision_column"
    ]

    print(
        combined_files[display_columns]
        .to_string(index=False)
    )

# ============================================================
# 7. DISPLAY COMBINED REVIEW DECISIONS
# ============================================================

print("\n" + "=" * 75)
print("COMBINED REVIEW DECISION VALUES")
print("=" * 75)

combined_decisions = decision_df[
    decision_df["relative_path"].isin(
        combined_files["relative_path"]
    )
]

if combined_decisions.empty:

    print("No saved combined review decisions detected.")

else:

    print(
        combined_decisions[
            ["file_name", "decision", "count"]
        ].to_string(index=False)
    )

# ============================================================
# 8. VERIFY GENERATED REPORTS
# ============================================================

for filename, dataframe in reports.items():

    output_path = OUTPUT_DIR / filename

    if not output_path.exists():
        raise FileNotFoundError(output_path)

    saved_df = pd.read_csv(
        output_path,
        dtype=str,
        keep_default_na=False
    )

    if len(saved_df) != len(dataframe):
        raise ValueError(
            f"Row count mismatch: {filename}"
        )

# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL REVIEW INVENTORY COMPLETED")
print("=" * 75)

print(f"Total CSV files: {len(csv_files)}")
print(f"Relevant files: {len(candidate_files)}")
print(f"Successfully inspected: {len(inventory_df)}")
print(f"Combined pair files: {len(combined_files)}")
print(f"Files with read errors: {len(errors_df)}")
print(f"Reports generated: {len(reports)}")

print("\nOriginal images modified: NO")
print("Existing review CSV files modified: NO")
print("Images deleted: NO")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nGenerated reports:")

for filename in reports:
    print(f"  - {filename}")

print("\nREPORT VALIDATION: PASSED")
print("=" * 75)
