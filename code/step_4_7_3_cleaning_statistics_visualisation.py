# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 16:02:45 2026

@author: Samsung
"""


# ============================================================
# STEP 4.7.3
# DATASET CLEANING STATISTICS AND VISUALISATION
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

INPUT_DIR = (
    PROJECT_DIR
    / "processed_data"
    / "cleaned_dataset"
)

OUTPUT_DIR = (
    INPUT_DIR
    / "visualisations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 70)

print(
    "STEP 4.7.3 - DATASET CLEANING "
    "STATISTICS AND VISUALISATION"
)

print("=" * 70)

print("\nInput directory:", INPUT_DIR)

print("Output directory:", OUTPUT_DIR)


# ============================================================
# 2. DEFINE INPUT FILES
# ============================================================

input_files = {

    "cleaned": (
        INPUT_DIR
        / "cleaned_london_manifest.csv"
    ),

    "excluded": (
        INPUT_DIR
        / "excluded_london_manifest.csv"
    ),

    "class_summary": (
        INPUT_DIR
        / "london_class_cleaning_summary.csv"
    ),

    "split_summary": (
        INPUT_DIR
        / "london_split_cleaning_summary.csv"
    ),

    "class_split": (
        INPUT_DIR
        / "london_class_split_distribution.csv"
    ),

    "overall_summary": (
        INPUT_DIR
        / "london_overall_cleaning_summary.csv"
    )

}


# ============================================================
# 3. VALIDATE INPUT FILES
# ============================================================

print("\n--- INPUT FILE VALIDATION ---")

for name, file_path in input_files.items():

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required input file missing:\n{file_path}"
        )

    if file_path.stat().st_size == 0:

        raise ValueError(
            f"Input file is empty:\n{file_path}"
        )

    print("FOUND:", file_path.name)

print("\nInput file validation: PASSED")


# ============================================================
# 4. LOAD INPUT DATA
# ============================================================

cleaned = pd.read_csv(
    input_files["cleaned"]
)

excluded = pd.read_csv(
    input_files["excluded"]
)

class_summary = pd.read_csv(
    input_files["class_summary"]
)

split_summary = pd.read_csv(
    input_files["split_summary"]
)

class_split = pd.read_csv(
    input_files["class_split"]
)

overall_summary = pd.read_csv(
    input_files["overall_summary"]
)

print("\n--- INPUT RECORD COUNTS ---")

print("Cleaned images:", len(cleaned))

print("Excluded images:", len(excluded))

print("Class summary records:", len(class_summary))

print("Split summary records:", len(split_summary))

print("Class-split records:", len(class_split))


# ============================================================
# 5. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = {

    "class_summary": [

        "class",
        "original_count",
        "cleaned_count",
        "keep_count",
        "removed_count",
        "relabelled_out",
        "relabelled_in",
        "net_change",
        "retention_percentage"

    ],

    "split_summary": [

        "split",
        "original_count",
        "cleaned_count",
        "removed_count"

    ],

    "class_split": [

        "class",
        "training",
        "validation",
        "testing",
        "total"

    ],

    "overall_summary": [

        "metric",
        "value"

    ]

}

dataframes = {

    "class_summary": class_summary,

    "split_summary": split_summary,

    "class_split": class_split,

    "overall_summary": overall_summary

}

for name, columns in required_columns.items():

    missing_columns = [

        column for column in columns

        if column not in dataframes[name].columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns in {name}: "
            f"{missing_columns}"
        )

print("\nRequired column validation: PASSED")


# ============================================================
# 6. EXTRACT CLEANING STATISTICS
# ============================================================

metrics = (
    overall_summary
    .set_index("metric")["value"]
    .to_dict()
)

original_total = int(
    metrics["Original London images"]
)

keep_total = int(
    metrics["KEEP images"]
)

relabel_total = int(
    metrics["RELABEL images"]
)

remove_total = int(
    metrics["REMOVE images"]
)

cleaned_total = len(cleaned)

excluded_total = len(excluded)

retention_percentage = (
    cleaned_total / original_total * 100
)

removal_percentage = (
    excluded_total / original_total * 100
)

print("\n--- CLEANING STATISTICS ---")

print("Original images:", original_total)

print("KEEP images:", keep_total)

print("RELABEL images:", relabel_total)

print("REMOVE images:", remove_total)

print("Accepted images:", cleaned_total)

print("Excluded images:", excluded_total)

print(
    f"Retention percentage: "
    f"{retention_percentage:.2f}%"
)

print(
    f"Removal percentage: "
    f"{removal_percentage:.2f}%"
)


# ============================================================
# 7. VALIDATE CLEANING STATISTICS
# ============================================================

if original_total <= 0:

    raise ValueError(
        "Original dataset contains no images."
    )

if original_total != (
    keep_total + relabel_total + remove_total
):

    raise ValueError(
        "Review decision totals are inconsistent."
    )

if cleaned_total != keep_total + relabel_total:

    raise ValueError(
        "Accepted image totals are inconsistent."
    )

if excluded_total != remove_total:

    raise ValueError(
        "Excluded image totals are inconsistent."
    )

if original_total != cleaned_total + excluded_total:

    raise ValueError(
        "Overall dataset totals are inconsistent."
    )

if class_summary["original_count"].sum() != original_total:

    raise ValueError(
        "Original class totals are inconsistent."
    )

if class_summary["cleaned_count"].sum() != cleaned_total:

    raise ValueError(
        "Cleaned class totals are inconsistent."
    )

if split_summary["cleaned_count"].sum() != cleaned_total:

    raise ValueError(
        "Cleaned split totals are inconsistent."
    )

if split_summary["original_count"].sum() != original_total:

    raise ValueError(
        "Original split totals are inconsistent."
    )

if class_split["total"].sum() != cleaned_total:

    raise ValueError(
        "Class-wise split totals are inconsistent."
    )

print("\nCleaning statistics validation: PASSED")


# ============================================================
# 8. PREPARE DISPLAY LABELS
# ============================================================

def format_class_name(value):

    return (
        str(value)
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        .title()
    )


class_summary["display_class"] = (
    class_summary["class"]
    .apply(format_class_name)
)

class_split["display_class"] = (
    class_split["class"]
    .apply(format_class_name)
)

split_summary["display_split"] = (
    split_summary["split"]
    .astype(str)
    .str.title()
)


# ============================================================
# 9. CONFIGURE VISUALISATION STYLE
# ============================================================

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "axes.titlesize": 15,

    "axes.titleweight": "bold",

    "axes.labelsize": 12,

    "figure.facecolor": "white",

    "savefig.facecolor": "white"

})

COLOR_ORIGINAL = "#64748B"

COLOR_CLEANED = "#2563EB"

COLOR_KEEP = "#2E8B57"

COLOR_RELABEL = "#E9A23B"

COLOR_REMOVE = "#C94C4C"

COLOR_TRAIN = "#2563EB"

COLOR_VAL = "#2E8B57"

COLOR_TEST = "#E9A23B"

SHOW_PLOTS = False

generated_files = []


# ============================================================
# 10. HELPER FUNCTION TO SAVE FIGURES
# ============================================================

def save_figure(fig, filename):

    output_path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight",

        facecolor="white"

    )

    generated_files.append(output_path)

    print("SAVED:", filename)

    if SHOW_PLOTS:

        plt.show()

    plt.close(fig)


# ============================================================
# 11. GRAPH 01 - OVERALL CLEANING DECISIONS
# ============================================================

print("\n--- GENERATING VISUALISATIONS ---")

fig, ax = plt.subplots(
    figsize=(9, 7)
)

decision_labels = [

    "KEEP",

    "RELABEL",

    "REMOVE"

]

decision_counts = [

    keep_total,

    relabel_total,

    remove_total

]

ax.pie(

    decision_counts,

    labels=decision_labels,

    colors=[

        COLOR_KEEP,

        COLOR_RELABEL,

        COLOR_REMOVE

    ],

    autopct="%1.2f%%",

    startangle=90,

    pctdistance=0.80,

    wedgeprops={

        "width": 0.42,

        "edgecolor": "white"

    },

    textprops={"fontsize": 12}

)

ax.text(

    0,

    0.04,

    f"{original_total:,}",

    ha="center",

    va="center",

    fontsize=25,

    fontweight="bold"

)

ax.text(

    0,

    -0.14,

    "Reviewed Images",

    ha="center",

    fontsize=11

)

ax.set_title(
    "London Landmark Dataset: Final Review Decisions"
)

save_figure(

    fig,

    "01_overall_cleaning_decisions.png"

)


# ============================================================
# 12. GRAPH 02 - ORIGINAL VS CLEANED DATASET
# ============================================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)

bars = ax.bar(

    ["Original Dataset", "Cleaned Dataset"],

    [original_total, cleaned_total],

    color=[

        COLOR_ORIGINAL,

        COLOR_CLEANED

    ],

    width=0.55

)

ax.bar_label(

    bars,

    padding=5,

    fontsize=12,

    fontweight="bold"

)

ax.set_ylabel("Number of Images")

ax.set_title(
    "Dataset Size Before and After Label Cleaning"
)

ax.set_ylim(
    0,
    original_total * 1.18
)

save_figure(

    fig,

    "02_original_vs_cleaned_dataset.png"

)


# ============================================================
# 13. GRAPH 03 - BEFORE AND AFTER CLASS DISTRIBUTION
# ============================================================

plot_data = class_summary.sort_values(
    "original_count",
    ascending=True
)

positions = np.arange(
    len(plot_data)
)

bar_height = 0.36

fig, ax = plt.subplots(
    figsize=(13, 8)
)

original_bars = ax.barh(

    positions - bar_height / 2,

    plot_data["original_count"],

    height=bar_height,

    label="Original Dataset",

    color=COLOR_ORIGINAL

)

cleaned_bars = ax.barh(

    positions + bar_height / 2,

    plot_data["cleaned_count"],

    height=bar_height,

    label="Cleaned Dataset",

    color=COLOR_CLEANED

)

ax.bar_label(
    original_bars,
    padding=3,
    fontsize=9
)

ax.bar_label(
    cleaned_bars,
    padding=3,
    fontsize=9
)

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_data["display_class"]
)

ax.set_xlabel("Number of Images")

ax.set_title(
    "Landmark Class Distribution Before and After Cleaning"
)

ax.set_xlim(

    0,

    max(

        plot_data["original_count"].max(),

        plot_data["cleaned_count"].max()

    ) * 1.20

)

ax.legend()

save_figure(

    fig,

    "03_before_after_class_distribution.png"

)


# ============================================================
# 14. GRAPH 04 - REMOVED IMAGES BY CLASS
# ============================================================

plot_data = class_summary.sort_values(
    "removed_count"
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

bars = ax.barh(

    plot_data["display_class"],

    plot_data["removed_count"],

    color=COLOR_REMOVE

)

ax.bar_label(
    bars,
    padding=4
)

ax.set_xlabel("Number of Removed Images")

ax.set_title(
    "Removed Images by Original Landmark Class"
)

ax.set_xlim(

    0,

    max(
        plot_data["removed_count"].max(),
        1
    ) * 1.20

)

save_figure(

    fig,

    "04_removed_images_by_class.png"

)


# ============================================================
# 15. GRAPH 05 - RELABELLED IMAGES BY CLASS
# ============================================================

plot_data = class_summary.sort_values(
    "display_class"
)

positions = np.arange(
    len(plot_data)
)

fig, ax = plt.subplots(
    figsize=(13, 8)
)

bars_out = ax.barh(

    positions - 0.18,

    plot_data["relabelled_out"],

    height=0.36,

    color=COLOR_RELABEL,

    label="Relabelled Out"

)

bars_in = ax.barh(

    positions + 0.18,

    plot_data["relabelled_in"],

    height=0.36,

    color=COLOR_CLEANED,

    label="Relabelled In"

)

ax.bar_label(
    bars_out,
    padding=3,
    fontsize=9
)

ax.bar_label(
    bars_in,
    padding=3,
    fontsize=9
)

ax.set_yticks(positions)

ax.set_yticklabels(
    plot_data["display_class"]
)

ax.set_xlabel("Number of Images")

ax.set_title(
    "Landmark Class Corrections Through Relabelling"
)

ax.set_xlim(

    0,

    max(

        plot_data["relabelled_out"].max(),

        plot_data["relabelled_in"].max(),

        1

    ) * 1.25

)

ax.legend()

save_figure(

    fig,

    "05_relabelled_images_by_class.png"

)


# ============================================================
# 16. GRAPH 06 - CLASS-WISE RETENTION PERCENTAGE
# ============================================================

plot_data = class_summary.sort_values(
    "retention_percentage"
)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

bars = ax.barh(

    plot_data["display_class"],

    plot_data["retention_percentage"],

    color=COLOR_KEEP

)

ax.bar_label(

    bars,

    fmt="%.1f%%",

    padding=4

)

ax.axvline(

    retention_percentage,

    color=COLOR_REMOVE,

    linestyle="--",

    linewidth=1.8,

    label=(

        "Overall retention: "

        f"{retention_percentage:.2f}%"

    )

)

ax.set_xlim(0, 115)

ax.set_xlabel("Original Images Retained (%)")

ax.set_title(
    "Image Retention Percentage by Original Landmark Class"
)

ax.legend(
    loc="lower right"
)

save_figure(

    fig,

    "06_class_retention_percentage.png"

)


# ============================================================
# 17. GRAPH 07 - BEFORE AND AFTER SPLIT DISTRIBUTION
# ============================================================

positions = np.arange(
    len(split_summary)
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

original_bars = ax.bar(

    positions - 0.18,

    split_summary["original_count"],

    width=0.36,

    color=COLOR_ORIGINAL,

    label="Original Dataset"

)

cleaned_bars = ax.bar(

    positions + 0.18,

    split_summary["cleaned_count"],

    width=0.36,

    color=COLOR_CLEANED,

    label="Cleaned Dataset"

)

ax.bar_label(
    original_bars,
    padding=4
)

ax.bar_label(
    cleaned_bars,
    padding=4
)

ax.set_xticks(positions)

ax.set_xticklabels(
    split_summary["display_split"]
)

ax.set_ylabel("Number of Images")

ax.set_title(
    "Dataset Split Distribution Before and After Cleaning"
)

ax.set_ylim(

    0,

    split_summary["original_count"].max() * 1.20

)

ax.legend()

save_figure(

    fig,

    "07_before_after_split_distribution.png"

)


# ============================================================
# 18. GRAPH 08 - FINAL CLEANED SPLIT DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

split_colors = {

    "training": COLOR_TRAIN,

    "validation": COLOR_VAL,

    "testing": COLOR_TEST

}

pie_colors = [

    split_colors[str(value).strip().lower()]

    for value in split_summary["split"]

]

pie_labels = [

    f"{name}\n({count:,} images)"

    for name, count in zip(

        split_summary["display_split"],

        split_summary["cleaned_count"]

    )

]

ax.pie(

    split_summary["cleaned_count"],

    labels=pie_labels,

    colors=pie_colors,

    autopct="%1.2f%%",

    startangle=90,

    wedgeprops={

        "edgecolor": "white",

        "linewidth": 2

    }

)

ax.set_title(
    "Final Cleaned London Dataset Split Distribution"
)

save_figure(

    fig,

    "08_final_cleaned_split_distribution.png"

)


# ============================================================
# 19. GRAPH 09 - CLASS-WISE SPLIT HEATMAP
# ============================================================

heatmap_data = (

    class_split

    .set_index("display_class")[

        [

            "training",

            "validation",

            "testing"

        ]

    ]

    .astype(int)

)

heatmap_data.columns = [

    "Training",

    "Validation",

    "Testing"

]

fig, ax = plt.subplots(
    figsize=(10, 8)
)

sns.heatmap(

    heatmap_data,

    annot=True,

    fmt="d",

    cmap="Blues",

    linewidths=0.6,

    linecolor="white",

    cbar_kws={

        "label": "Number of Images"

    },

    ax=ax

)

ax.set_title(
    "Cleaned Landmark Class Distribution Across Dataset Splits"
)

ax.set_xlabel("Dataset Split")

ax.set_ylabel("Landmark Class")

ax.tick_params(
    axis="y",
    rotation=0
)

save_figure(

    fig,

    "09_class_split_distribution_heatmap.png"

)


# ============================================================
# 20. GRAPH 10 - NET CHANGE IN CLASS SIZES
# ============================================================

plot_data = class_summary.sort_values(
    "net_change"
)

net_colors = [

    COLOR_KEEP if value >= 0 else COLOR_REMOVE

    for value in plot_data["net_change"]

]

fig, ax = plt.subplots(
    figsize=(12, 7)
)

bars = ax.barh(

    plot_data["display_class"],

    plot_data["net_change"],

    color=net_colors

)

ax.bar_label(

    bars,

    fmt="%+d",

    padding=4

)

ax.axvline(

    0,

    color="black",

    linewidth=1

)

max_change = max(

    plot_data["net_change"].abs().max(),

    1

)

ax.set_xlim(

    min(

        plot_data["net_change"].min(),

        0

    ) - max_change * 0.25,

    max(

        plot_data["net_change"].max(),

        0

    ) + max_change * 0.25

)

ax.set_xlabel("Net Change in Number of Images")

ax.set_title(
    "Net Change in Landmark Class Sizes After Cleaning"
)

save_figure(

    fig,

    "10_net_change_in_class_sizes.png"

)


# ============================================================
# 21. GENERATE DISSERTATION STATISTICS REPORT
# ============================================================

report_path = (

    OUTPUT_DIR

    / "dataset_cleaning_statistics_report.txt"

)

report_lines = [

    "=" * 70,

    "LONDON LANDMARK DATASET CLEANING REPORT",

    "=" * 70,

    "",

    "OVERALL CLEANING STATISTICS",

    f"Original images: {original_total}",

    f"KEEP images: {keep_total}",

    f"RELABEL images: {relabel_total}",

    f"REMOVE images: {remove_total}",

    f"Accepted images: {cleaned_total}",

    f"Excluded images: {excluded_total}",

    f"Retention percentage: {retention_percentage:.2f}%",

    f"Removal percentage: {removal_percentage:.2f}%",

    "",

    "CLASS DISTRIBUTION STATISTICS",

    class_summary.to_string(index=False),

    "",

    "SPLIT DISTRIBUTION STATISTICS",

    split_summary.to_string(index=False),

    "",

    "CLASS-WISE SPLIT DISTRIBUTION",

    class_split.to_string(index=False),

    "",

    "VALIDATION STATUS: PASSED",

    "",

    "Original dataset split assignments were preserved",

    "according to the Step 4.7.2 validation.",

    "Original image files were not modified by Step 4.7.3.",

    "=" * 70

]

report_path.write_text(

    "\n".join(report_lines),

    encoding="utf-8"

)

print("\nSAVED:", report_path.name)


# ============================================================
# 22. VERIFY GENERATED OUTPUTS
# ============================================================

print("\n--- OUTPUT FILE VERIFICATION ---")

if len(generated_files) != 10:

    raise ValueError(
        "Expected exactly 10 generated visualisations."
    )

for file_path in generated_files:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing output: {file_path}"
        )

    if file_path.stat().st_size == 0:

        raise ValueError(
            f"Empty output: {file_path}"
        )

    print(

        f"VERIFIED: {file_path.name}"

        f" | {file_path.stat().st_size / 1024:.1f} KB"

    )

if not report_path.exists():

    raise FileNotFoundError(
        "Statistics report was not generated."
    )

if report_path.stat().st_size == 0:

    raise ValueError(
        "Statistics report is empty."
    )

print("VERIFIED:", report_path.name)

print("\nOutput file verification: PASSED")


# ============================================================
# 23. FINAL COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("STEP 4.7.3 COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\nOriginal London images:", original_total)

print("Cleaned London images:", cleaned_total)

print("Excluded images:", excluded_total)

print("Relabelled images:", relabel_total)

print(

    f"Dataset retention: "

    f"{retention_percentage:.2f}%"

)

print(

    f"Dataset removal: "

    f"{removal_percentage:.2f}%"

)

print("\nVisualisations generated:", len(generated_files))

print("Statistics reports generated: 1")

print("Total output files: 11")

print("Figure resolution: 300 DPI")

print("\nCleaning statistics validation: PASSED")

print("Output file verification: PASSED")

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nOriginal image files remain unchanged.")

print("=" * 70)
