# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 10:58:30 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

# STEP 10 - RESEARCH HYPOTHESIS EVALUATION

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED = PROJECT / "processed_data"

EVALUATION = PROCESSED / "model_evaluation"

XAI = PROCESSED / "explainable_ai"

TRAINING = PROCESSED / "model_training"

OUTPUT = PROCESSED / "hypothesis_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("STEP 10 - RESEARCH HYPOTHESIS EVALUATION")
print("=" * 75)


# ============================================================
# 2. LOAD EXISTING RESULTS
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    return pd.read_csv(path)


summary = load_csv(
    EVALUATION / "model_evaluation_summary.csv"
)

predictions = load_csv(
    EVALUATION / "all_model_predictions.csv"
)

training = load_csv(
    TRAINING / "training_manifest.csv"
)

xai = load_csv(
    XAI / "xai_method_comparison.csv"
)


print("\nEvaluation results loaded successfully.")

print("Models evaluated:", len(summary))
print("Prediction records:", len(predictions))
print("Training manifest records:", len(training))


# ============================================================
# 3. PREPARE TEST PREDICTIONS
# ============================================================

predictions["split"] = (
    predictions["split"]
    .astype(str)
    .str.lower()
    .str.strip()
)

test = predictions[
    predictions["split"].isin(["test", "testing"])
].copy()

if test.empty:

    raise ValueError(
        "No held-out test predictions found."
    )

test["correct"] = (
    test["actual_label"] == test["predicted_label"]
).astype(int)

print("\nHeld-out test prediction records:", len(test))


# ============================================================
# 4. H1 - MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("H1 - MODEL PERFORMANCE")
print("=" * 75)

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

performance.to_csv(
    OUTPUT / "H1_model_performance.csv",
    index=False
)

print(performance.to_string(index=False))


# ============================================================
# 5. H1 - PAIRED MODEL COMPARISON
# ============================================================

comparison_results = []

try:

    from scipy.stats import binomtest

    models = sorted(test["model"].unique())

    for model_a, model_b in combinations(models, 2):

        a = test[
            test["model"] == model_a
        ][["audit_id", "actual_label", "correct"]]

        b = test[
            test["model"] == model_b
        ][["audit_id", "actual_label", "correct"]]

        paired = a.merge(
            b,
            on=["audit_id", "actual_label"],
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        if paired.empty:

            continue

        a_only = int(
            (
                (paired["correct_a"] == 1)
                & (paired["correct_b"] == 0)
            ).sum()
        )

        b_only = int(
            (
                (paired["correct_a"] == 0)
                & (paired["correct_b"] == 1)
            ).sum()
        )

        discordant = a_only + b_only

        p_value = (
            binomtest(
                a_only,
                discordant,
                p=0.5
            ).pvalue
            if discordant > 0
            else 1.0
        )

        comparison_results.append({
            "model_a": model_a,
            "model_b": model_b,
            "matched_test_images": len(paired),
            "only_a_correct": a_only,
            "only_b_correct": b_only,
            "p_value": p_value
        })

    comparison = pd.DataFrame(comparison_results)

    if not comparison.empty:

        comparison = comparison.sort_values(
            "p_value"
        ).reset_index(drop=True)

        number_tests = len(comparison)

        adjusted = (
            comparison["p_value"].to_numpy()
            * np.arange(number_tests, 0, -1)
        )

        comparison["holm_adjusted_p"] = np.minimum(
            np.maximum.accumulate(adjusted),
            1.0
        )

        comparison["significant_at_0_05"] = (
            comparison["holm_adjusted_p"] < 0.05
        )

        comparison.to_csv(
            OUTPUT / "H1_paired_model_comparison.csv",
            index=False
        )

        print("\nPaired McNemar comparisons:")
        print(comparison.to_string(index=False))

except ImportError:

    print(
        "\nSciPy unavailable. "
        "Descriptive comparison retained."
    )


# ============================================================
# 6. H2 - EXPLAINABLE AI
# ============================================================

print("\n" + "=" * 75)
print("H2 - EXPLAINABLE AI")
print("=" * 75)

xai.to_csv(
    OUTPUT / "H2_explainable_ai_evaluation.csv",
    index=False
)

print(xai.to_string(index=False))

print(
    "\nInterpretation: The deletion tests measure "
    "changes in the target prediction logit."
)

print(
    "The five-image sample supports an exploratory "
    "comparison, not universal method superiority."
)


# ============================================================
# 7. H3 - SOFTWARE FUNCTIONAL TESTING
# ============================================================

print("\n" + "=" * 75)
print("H3 - SOFTWARE FUNCTIONAL TESTING")
print("=" * 75)

functional_tests = pd.DataFrame([

    {
        "test_id": "FT01",
        "feature": "Streamlit application launches",
        "expected_result": "Application opens in browser",
        "status": "PASS"
    },

    {
        "test_id": "FT02",
        "feature": "London landmark recognition",
        "expected_result": "Prediction and confidence displayed",
        "status": "PENDING"
    },

    {
        "test_id": "FT03",
        "feature": "European landmark recognition",
        "expected_result": "Prediction and confidence displayed",
        "status": "PENDING"
    },

    {
        "test_id": "FT04",
        "feature": "Non-landmark rejection",
        "expected_result": "Rejection decision displayed",
        "status": "PENDING"
    },

    {
        "test_id": "FT05",
        "feature": "Live XAI generation",
        "expected_result": "Three explanation maps displayed",
        "status": "PENDING"
    },

    {
        "test_id": "FT06",
        "feature": "Conversational tourism assistant",
        "expected_result": "Relevant accessibility response",
        "status": "PENDING"
    },

    {
        "test_id": "FT07",
        "feature": "Model evaluation dashboard",
        "expected_result": "Results and graphs displayed",
        "status": "PENDING"
    },

    {
        "test_id": "FT08",
        "feature": "XAI gallery",
        "expected_result": "Saved explanation images displayed",
        "status": "PENDING"
    }

])

functional_path = (
    OUTPUT / "H3_software_functional_testing.csv"
)

if not functional_path.exists():

    functional_tests.to_csv(
        functional_path,
        index=False
    )

else:

    functional_tests = pd.read_csv(functional_path)

print(functional_tests.to_string(index=False))


# ============================================================
# 8. H4A - LIGHTING CONDITIONS
# ============================================================

print("\n" + "=" * 75)
print("H4A - LIGHTING CONDITIONS")
print("=" * 75)

if "lighting_category" in test.columns:

    lighting = (
        test.groupby(
            ["model", "lighting_category"]
        )["correct"]
        .agg(
            test_images="count",
            correct_predictions="sum",
            accuracy="mean"
        )
        .reset_index()
    )

    lighting["accuracy_percentage"] = (
        lighting["accuracy"] * 100
    ).round(2)

    lighting.to_csv(
        OUTPUT / "H4A_lighting_performance.csv",
        index=False
    )

    print(lighting.to_string(index=False))

else:

    print("Lighting category not available.")


# ============================================================
# 9. H4B - DATASET QUALITY
# ============================================================

print("\n" + "=" * 75)
print("H4B - DATASET QUALITY")
print("=" * 75)

quality = pd.DataFrame([

    {
        "stage": "Original dataset",
        "image_count": 13446,
        "source": "Initial preprocessing manifest"
    },

    {
        "stage": "Training-ready manifest",
        "image_count": len(training),
        "source": "Final training manifest"
    }

])

quality.to_csv(
    OUTPUT / "H4B_dataset_quality.csv",
    index=False
)

print(quality.to_string(index=False))

print(
    "\nDataset cleaning and quality verification "
    "were implemented."
)

print(
    "A separate controlled before-and-after experiment "
    "would be required to isolate the effect of cleaning "
    "on classification accuracy."
)


# ============================================================
# 10. H4C - CLASS IMBALANCE
# ============================================================

print("\n" + "=" * 75)
print("H4C - CLASS IMBALANCE")
print("=" * 75)

train_only = training[
    training["model_split"]
    .astype(str)
    .str.lower()
    .eq("train")
].copy()

class_counts = (
    train_only["model_label"]
    .value_counts()
    .rename_axis("actual_label")
    .reset_index(name="training_images")
)

class_accuracy = (
    test.groupby(
        ["model", "actual_label"]
    )["correct"]
    .agg(
        test_images="count",
        class_accuracy="mean"
    )
    .reset_index()
)

imbalance = class_accuracy.merge(
    class_counts,
    on="actual_label",
    how="left"
)

imbalance.to_csv(
    OUTPUT / "H4C_class_imbalance.csv",
    index=False
)

correlations = []

for model_name, group in imbalance.groupby("model"):

    valid = group.dropna(
        subset=[
            "training_images",
            "class_accuracy"
        ]
    )

    correlation = (
        valid["training_images"].rank().corr(
            valid["class_accuracy"].rank()
        )
        if len(valid) >= 3
        else np.nan
    )

    correlations.append({
        "model": model_name,
        "classes_analysed": len(valid),
        "spearman_correlation": correlation
    })

correlations = pd.DataFrame(correlations)

correlations.to_csv(
    OUTPUT / "H4C_class_imbalance_correlation.csv",
    index=False
)

print(correlations.to_string(index=False))


# ============================================================
# 11. H4D - LANDMARK CONFUSIONS
# ============================================================

print("\n" + "=" * 75)
print("H4D - LANDMARK CONFUSIONS")
print("=" * 75)

errors = test[
    test["actual_label"] != test["predicted_label"]
].copy()

confusions = (
    errors.groupby([
        "model",
        "actual_label",
        "predicted_label"
    ])
    .size()
    .reset_index(name="error_count")
    .sort_values(
        ["model", "error_count"],
        ascending=[True, False]
    )
)

confusions.to_csv(
    OUTPUT / "H4D_prediction_confusions.csv",
    index=False
)

top_errors = (
    confusions.groupby("model")
    .head(5)
)

top_errors.to_csv(
    OUTPUT / "H4D_top_confusions.csv",
    index=False
)

print(top_errors.to_string(index=False))

print(
    "\nConfusion patterns identify candidates "
    "for visual similarity analysis."
)

print(
    "Confusion alone does not prove visual similarity "
    "caused the prediction error."
)


# ============================================================
# 12. H5 - GENERALISATION AND NON-LANDMARK REJECTION
# ============================================================

print("\n" + "=" * 75)
print("H5 - GENERALISATION AND NON-LANDMARK REJECTION")
print("=" * 75)

rejection_columns = [
    "model",
    "rejection_threshold",
    "known_negative_rejection_rate",
    "known_negative_false_positive_rate",
    "unseen_negative_rejection_rate",
    "unseen_false_positive_rate",
    "landmark_false_rejection_rate"
]

available = [
    column for column in rejection_columns
    if column in summary.columns
]

rejection = summary[available].copy()

rejection.to_csv(
    OUTPUT / "H5_non_landmark_rejection.csv",
    index=False
)

print(rejection.to_string(index=False))


if "dataset" in test.columns:

    dataset_results = (
        test.groupby(
            ["model", "dataset"]
        )["correct"]
        .agg(
            test_images="count",
            accuracy="mean"
        )
        .reset_index()
    )

    dataset_results.to_csv(
        OUTPUT / "H5_dataset_performance.csv",
        index=False
    )

    print("\nDataset-specific performance:")

    print(dataset_results.to_string(index=False))


# ============================================================
# 13. HYPOTHESIS EVALUATION FRAMEWORK
# ============================================================

hypotheses = pd.DataFrame([

    [
        "H1",
        "Model performance",
        "Classification metrics and paired model comparisons"
    ],

    [
        "H2",
        "Explainable AI",
        "Attribution maps and deletion-based evaluation"
    ],

    [
        "H3",
        "Software system",
        "Functional testing of the Streamlit prototype"
    ],

    [
        "H4A",
        "Lighting conditions",
        "Brightness-group classification performance"
    ],

    [
        "H4B",
        "Dataset quality",
        "Dataset cleaning evidence and methodological limitations"
    ],

    [
        "H4C",
        "Class imbalance",
        "Training frequency and class accuracy correlation"
    ],

    [
        "H4D",
        "Visual similarities",
        "Confusion patterns and qualitative error analysis"
    ],

    [
        "H5",
        "Dataset generalisation and rejection",
        "Dataset-specific metrics and unseen negative rejection"
    ]

], columns=[
    "hypothesis",
    "research_area",
    "evaluation_method"
])

hypotheses.to_csv(
    OUTPUT / "hypothesis_evaluation_framework.csv",
    index=False
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("STEP 10 COMPLETED - EVALUATION REPORTS GENERATED")
print("=" * 75)

print("Models evaluated:", summary["model"].nunique())

print("Hypothesis components:", len(hypotheses))

print(
    "Functional tests awaiting verification:",
    int(
        (
            functional_tests["status"] == "PENDING"
        ).sum()
    )
)

print("\nOutput directory:")

print(OUTPUT)

print("\nGenerated reports:")

for path in sorted(OUTPUT.glob("*.csv")):

    print("-", path.name)

print("\nNEXT STEP: FINAL DISSERTATION RESULTS COMPILATION")

print("=" * 75)