# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 12:01:34 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

# STEP 11 - FINAL DISSERTATION RESULTS COMPILATION

from pathlib import Path
import pandas as pd
import shutil
import json


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED = PROJECT / "processed_data"

TRAINING = PROCESSED / "model_training"

EVALUATION = PROCESSED / "model_evaluation"

XAI = PROCESSED / "explainable_ai"

HYPOTHESES = PROCESSED / "hypothesis_evaluation"

OUTPUT = PROCESSED / "final_dissertation_results"

OUTPUT.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("STEP 11 - FINAL DISSERTATION RESULTS COMPILATION")
print("=" * 75)


# ============================================================
# 2. CREATE OUTPUT FOLDERS
# ============================================================

folders = {

    "dataset": OUTPUT / "01_dataset_statistics",

    "training": OUTPUT / "02_model_training",

    "evaluation": OUTPUT / "03_model_evaluation",

    "xai": OUTPUT / "04_explainable_ai",

    "hypotheses": OUTPUT / "05_hypothesis_evaluation",

    "software": OUTPUT / "06_software_testing"

}

for folder in folders.values():

    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. SUPPORT FUNCTIONS
# ============================================================

copied_files = []

missing_files = []


def copy_file(source, destination):

    source = Path(source)

    if source.is_file():

        copied_files.append({
            "file_name": source.name,
            "source": str(source),
            "destination": str(source)
        })

        print("Referenced:", source.name)

    else:

        missing_files.append(str(source))


def copy_reports(source, destination, extensions):

    if not source.is_dir():

        return

    for file in sorted(source.iterdir()):

        if (
            file.is_file()
            and file.suffix.lower() in extensions
        ):

            copy_file(file, destination)


def read_csv(path):

    if Path(path).is_file():

        try:

            return pd.read_csv(path)

        except pd.errors.EmptyDataError:

            return pd.DataFrame()

    return pd.DataFrame()


# ============================================================
# 4. DATASET STATISTICS
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATASET STATISTICS")
print("=" * 75)

manifest = read_csv(
    TRAINING / "training_manifest.csv"
)

if manifest.empty:

    raise ValueError(
        "Training manifest is missing or empty."
    )

dataset_counts = (
    manifest["dataset"]
    .value_counts()
    .rename_axis("dataset")
    .reset_index(name="images")
)

split_counts = (
    manifest["model_split"]
    .value_counts()
    .rename_axis("split")
    .reset_index(name="images")
)

class_counts = (
    manifest.groupby(
        ["model_label", "model_split"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

dataset_split_counts = (
    manifest.groupby(
        ["dataset", "model_split"]
    )
    .size()
    .reset_index(name="images")
)

dataset_counts.to_csv(
    folders["dataset"] / "final_dataset_distribution.csv",
    index=False
)

split_counts.to_csv(
    folders["dataset"] / "final_split_distribution.csv",
    index=False
)

class_counts.to_csv(
    folders["dataset"] / "final_class_distribution.csv",
    index=False
)

dataset_split_counts.to_csv(
    folders["dataset"] / "dataset_split_distribution.csv",
    index=False
)

print("\nTotal model-ready images:", len(manifest))

print("\nDataset distribution:")
print(dataset_counts.to_string(index=False))

print("\nSplit distribution:")
print(split_counts.to_string(index=False))


# ============================================================
# 5. COLLECT DATASET VISUALISATIONS
# ============================================================

print("\nCollecting dataset visualisations...")

for file in PROCESSED.glob("*.png"):

    copy_file(file, folders["dataset"])

for name in [
    "brightness_statistics.csv",
    "london_class_statistics.csv"
]:

    copy_file(
        PROCESSED / name,
        folders["dataset"]
    )


# ============================================================
# 6. COLLECT MODEL TRAINING RESULTS
# ============================================================

print("\n" + "=" * 75)
print("MODEL TRAINING RESULTS")
print("=" * 75)

for name in [
    "trained_models.csv",
    "resnet_vit_training_summary.csv",
    "class_mapping.json"
]:

    copy_file(
        TRAINING / name,
        folders["training"]
    )


# ============================================================
# 7. COLLECT MODEL EVALUATION RESULTS
# ============================================================

print("\n" + "=" * 75)
print("MODEL EVALUATION RESULTS")
print("=" * 75)

copy_reports(
    EVALUATION,
    folders["evaluation"],
    {".csv", ".png", ".json"}
)

summary = read_csv(
    EVALUATION / "model_evaluation_summary.csv"
)

if summary.empty:

    raise ValueError(
        "Model evaluation summary is missing or empty."
    )

performance_columns = [

    "model",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "top5_accuracy",
    "average_inference_ms"

]

available = [

    column for column in performance_columns

    if column in summary.columns

]

performance = summary[available].copy()

print("\nFINAL MODEL PERFORMANCE")

print(performance.to_string(index=False))


# ============================================================
# 8. SELECTED DEPLOYMENT MODEL
# ============================================================

selection = {}

selection_path = (
    EVALUATION / "selected_deployment_model.json"
)

if selection_path.is_file():

    with open(
        selection_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        selection = json.load(file)

print("\nSelected deployment model:")

print(selection.get("model", "Not available"))

print(
    "Rejection threshold:",
    selection.get("rejection_threshold", "Not available")
)


# ============================================================
# 9. COLLECT EXPLAINABLE AI RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPLAINABLE AI RESULTS")
print("=" * 75)

copy_reports(
    XAI,
    folders["xai"],
    {".csv", ".png", ".json"}
)

xai_summary = read_csv(
    XAI / "xai_method_comparison.csv"
)

if not xai_summary.empty:

    print(xai_summary.to_string(index=False))


# ============================================================
# 10. COLLECT HYPOTHESIS EVALUATION REPORTS
# ============================================================

print("\n" + "=" * 75)
print("HYPOTHESIS EVALUATION")
print("=" * 75)

copy_reports(
    HYPOTHESES,
    folders["hypotheses"],
    {".csv", ".png"}
)

hypothesis_framework = read_csv(
    HYPOTHESES / "hypothesis_evaluation_framework.csv"
)

if not hypothesis_framework.empty:

    print(
        hypothesis_framework.to_string(index=False)
    )


# ============================================================
# 11. SOFTWARE FUNCTIONAL TESTING
# ============================================================

print("\n" + "=" * 75)
print("SOFTWARE FUNCTIONAL TESTING")
print("=" * 75)

functional_path = (
    HYPOTHESES / "H3_software_functional_testing.csv"
)

copy_file(
    functional_path,
    folders["software"]
)

functional = read_csv(functional_path)

status_counts = pd.Series(dtype=int)

if not functional.empty:

    functional["status"] = (
        functional["status"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    status_counts = (
        functional["status"].value_counts()
    )

    print(functional.to_string(index=False))

    print("\nFunctional test status:")

    print(status_counts.to_string())


# ============================================================
# 12. CREATE FINAL RESEARCH RESULTS SUMMARY
# ============================================================

report_path = (
    OUTPUT / "00_final_research_results.txt"
)

report = []

report.append(
    "AI-BASED LANDMARK RECOGNITION FOR INCLUSIVE TOURISM"
)

report.append(
    "A European Perspective with a London Case Study"
)

report.append("Anchal Chauhan")
report.append("Birmingham Newman University")

report.append("\n" + "=" * 75)

report.append("\n1. FINAL DATASET STATISTICS")

report.append(f"\nModel-ready images: {len(manifest)}")

report.append("\n" + dataset_counts.to_string(index=False))

report.append("\n" + split_counts.to_string(index=False))

report.append("\n" + dataset_split_counts.to_string(index=False))


report.append("\n2. MODEL PERFORMANCE")

report.append("\n" + performance.to_string(index=False))


report.append("\n3. DEPLOYMENT MODEL")

report.append(
    "\nModel: "
    + str(selection.get("model", "Not available"))
)

report.append(
    "Threshold: "
    + str(
        selection.get(
            "rejection_threshold",
            "Not available"
        )
    )
)


report.append("\n4. HYPOTHESIS EVALUATION RESULTS")

research_files = [

    "H1_paired_model_comparison.csv",

    "H2_explainable_ai_evaluation.csv",

    "H4A_lighting_performance.csv",

    "H4B_dataset_quality.csv",

    "H4C_class_imbalance_correlation.csv",

    "H4D_top_confusions.csv",

    "H5_dataset_performance.csv",

    "H5_non_landmark_rejection.csv"

]

for name in research_files:

    data = read_csv(HYPOTHESES / name)

    report.append("\n" + "-" * 75)

    report.append(name)

    if not data.empty:

        report.append(data.to_string(index=False))

    else:

        report.append("No results available.")


report.append("\n5. SOFTWARE FUNCTIONAL TESTING")

if not functional.empty:

    report.append(functional.to_string(index=False))

    report.append("\n" + status_counts.to_string())

else:

    report.append("Functional testing records unavailable.")


# ============================================================
# 13. DOCUMENT RESEARCH LIMITATIONS
# ============================================================

report.append("\n6. RESEARCH LIMITATIONS")

limitations = [

    "Model architecture comparisons also reflect "
    "differences in training strategy.",

    "Image brightness is a proxy for lighting "
    "conditions, rather than verified day or night labels.",

    "Explainable AI evaluation used a small "
    "selected sample of images.",

    "Attribution maps do not establish causality.",

    "Dataset cleaning was not evaluated using a "
    "controlled before-and-after training experiment.",

    "Class frequency correlations do not demonstrate "
    "a causal effect of class imbalance.",

    "Prediction confusions alone do not prove "
    "visual similarity caused classification errors.",

    "Dataset-specific evaluation does not establish "
    "independent cross-dataset generalisation.",

    "The tourism assistant uses an offline "
    "knowledge base rather than live visitor information.",

    "Software functional testing does not establish "
    "improved accessibility for real users."

]

for number, limitation in enumerate(
    limitations,
    start=1
):

    report.append(
        f"{number}. {limitation}"
    )


with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report))


# ============================================================
# 14. CREATE RESULTS FILE INVENTORY
# ============================================================

pd.DataFrame(
    copied_files,
    columns=[
        "file_name",
        "source",
        "destination"
    ]
).to_csv(
    OUTPUT / "results_file_inventory.csv",
    index=False
)

pd.DataFrame(
    {"missing_file": missing_files}
).to_csv(
    OUTPUT / "missing_optional_files.csv",
    index=False
)


# ============================================================
# 15. FINAL COMPLETION REPORT
# ============================================================

pending = int(status_counts.get("PENDING", 0))

failed = int(status_counts.get("FAIL", 0))

print("\n" + "=" * 75)
print("STEP 11 - FINAL RESULTS COMPILATION COMPLETED")
print("=" * 75)

print("Model-ready images:", len(manifest))

print(
    "Models evaluated:",
    summary["model"].nunique()
)

print(
    "Hypothesis components:",
    len(hypothesis_framework)
)

print("Files copied:", len(copied_files))

print("Pending functional tests:", pending)

print("Failed functional tests:", failed)

if functional.empty:

    print("\nSoftware testing records unavailable.")

elif pending > 0 or failed > 0:

    print(
        "\nResults compiled. Outstanding software "
        "tests must still be reviewed."
    )

else:

    print(
        "\nReview the recorded functional test "
        "outcomes before final submission."
    )

print("\nFINAL RESULTS DIRECTORY:")

print(OUTPUT)

print("\nFINAL SUMMARY REPORT:")

print(report_path)

print("\nOriginal datasets and models remain unchanged.")

print("=" * 75)