# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 10:07:42 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

import os
import sys
import subprocess
from pathlib import Path

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

ML_ENV = Path(
    r"C:\Users\Samsung\AppData\Local\landmark_ml_env"
)

ML_PYTHON = ML_ENV / "Scripts" / "python.exe"


# ============================================================
# 1. AUTOMATIC ENVIRONMENT LAUNCHER
# ============================================================

def launch():

    if Path(sys.prefix).resolve() == ML_ENV.resolve():

        evaluate_models()

    else:

        env = os.environ.copy()

        for key in list(env):

            if key.startswith(("CONDA_", "PYTHON", "QT_")):

                env.pop(key, None)

        env.pop("VIRTUAL_ENV", None)

        windows = Path(os.environ["SystemRoot"])

        env["PATH"] = os.pathsep.join([
            str(ML_PYTHON.parent),
            str(windows / "System32"),
            str(windows)
        ])

        process = subprocess.Popen(
            [
                str(ML_PYTHON),
                "-u",
                str(Path(__file__).resolve())
            ],
            cwd=str(PROJECT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace"
        )

        for line in process.stdout:

            print(line, end="", flush=True)

        if process.wait() != 0:

            raise RuntimeError("Model evaluation failed.")


# ============================================================
# 2. MAIN EVALUATION FUNCTION
# ============================================================

def evaluate_models():

    import gc
    import json
    import time

    import numpy as np
    import pandas as pd

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    import torch
    import torch.nn as nn

    from PIL import Image, ImageOps

    from ultralytics import YOLO

    from torchvision import transforms

    from torchvision.models import (
        resnet50,
        ResNet50_Weights,
        vit_b_16,
        ViT_B_16_Weights
    )

    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        classification_report,
        confusion_matrix
    )

    TRAINING = (
        PROJECT
        / "processed_data"
        / "model_training"
    )

    OUTPUT = (
        PROJECT
        / "processed_data"
        / "model_evaluation"
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    BATCH_SIZE = 16

    IMAGE_SIZE = 224

    torch.hub.set_dir(
        str(ML_ENV / "pretrained_weights")
    )

    torch.set_num_threads(
        max(1, min(8, (os.cpu_count() or 4) // 2))
    )

    print("=" * 70)
    print("STEP 7 - MODEL EVALUATION AND COMPARISON")
    print("=" * 70)

    print("Evaluation device:", DEVICE)

    # ========================================================
    # 3. LOAD DATASET AND MODEL RECORDS
    # ========================================================

    manifest = pd.read_csv(
        TRAINING / "training_manifest.csv",
        dtype=str,
        keep_default_na=False
    )

    with open(
        TRAINING / "class_mapping.json",
        encoding="utf-8"
    ) as file:

        mapping = json.load(file)

    classes = [
        mapping[str(i)]
        for i in range(len(mapping))
    ]

    yolo_models = pd.read_csv(
        TRAINING / "trained_models.csv"
    )

    other_models = pd.read_csv(
        TRAINING / "resnet_vit_training_summary.csv"
    )

    models = {}

    for row in yolo_models.itertuples(index=False):

        models[row.model] = row.best_model_path

    for row in other_models.itertuples(index=False):

        models[row.model] = row.checkpoint_path

    required_models = {
        "yolo11n-cls",
        "yolov8n-cls",
        "resnet50",
        "vit_b_16"
    }

    if not required_models.issubset(models):

        raise ValueError(
            "One or more trained models are missing."
        )

    for name in required_models:

        if not Path(models[name]).is_file():

            raise FileNotFoundError(models[name])

    data = manifest[
        manifest["model_split"].isin([
            "val",
            "test",
            "unseen_test"
        ])
    ].copy().reset_index(drop=True)

    if data["audit_id"].duplicated().any():

        raise ValueError("Duplicate evaluation image IDs.")

    for split in ["val", "test", "unseen_test"]:

        if not data["model_split"].eq(split).any():

            raise ValueError(
                f"Missing evaluation split: {split}"
            )

    print("\nEvaluation images:")

    print(
        data["model_split"].value_counts()
    )

    # ========================================================
    # 4. MEASURE ORIGINAL IMAGE BRIGHTNESS
    # ========================================================

    data["brightness"] = np.nan

    test_landmarks = data[
        (data["model_split"] == "test")
        &
        (data["model_label"] != "non_landmark")
    ]

    for index, row in test_landmarks.iterrows():

        path = Path(row["resolved_path"])

        with Image.open(path) as image:

            image = ImageOps.exif_transpose(
                image
            ).convert("L")

            image.thumbnail((128, 128))

            data.at[index, "brightness"] = (
                np.asarray(image).mean()
            )

    data["lighting_category"] = pd.cut(
        data["brightness"],
        bins=[-1, 80, 160, 256],
        labels=[
            "Low brightness",
            "Moderate brightness",
            "High brightness"
        ],
        right=False
    )

    # ========================================================
    # 5. MODEL LOADING
    # ========================================================

    def load_model(name, path):

        if name.startswith("yolo"):

            model = YOLO(path)

            names = [
                model.names[i]
                for i in range(len(model.names))
            ]

            if set(names) != set(classes):

                raise ValueError(
                    f"Class mapping mismatch: {name}"
                )

            order = [
                names.index(label)
                for label in classes
            ]

            return model, order

        # Load only checkpoints generated by our own Step 6.

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        if checkpoint["classes"] != classes:

            raise ValueError(
                f"Class mapping mismatch: {name}"
            )

        feature_dim = checkpoint["feature_dim"]

        if name == "resnet50":

            weights = ResNet50_Weights[
                checkpoint["pretrained_weights"]
            ]

            model = resnet50(weights=weights)

            model.fc = nn.Linear(
                feature_dim,
                len(classes)
            )

            model.fc.load_state_dict(
                checkpoint["head_state_dict"]
            )

        else:

            weights = ViT_B_16_Weights[
                checkpoint["pretrained_weights"]
            ]

            model = vit_b_16(weights=weights)

            model.heads = nn.Linear(
                feature_dim,
                len(classes)
            )

            model.heads.load_state_dict(
                checkpoint["head_state_dict"]
            )

        model = model.to(DEVICE)

        model.eval()

        return model, None

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ========================================================
    # 6. GENERATE PREDICTIONS
    # ========================================================

    def predict_model(name, model, order):

        records = []

        for start in range(0, len(data), BATCH_SIZE):

            batch = data.iloc[
                start:start + BATCH_SIZE
            ]

            paths = batch[
                "model_image_path"
            ].tolist()

            if name.startswith("yolo"):

                predictions = model.predict(
                    source=paths,
                    imgsz=IMAGE_SIZE,
                    device=(
                        0 if DEVICE.type == "cuda"
                        else "cpu"
                    ),
                    verbose=False,
                    batch=BATCH_SIZE
                )

                if len(predictions) != len(paths):

                    raise ValueError(
                        "YOLO prediction count mismatch."
                    )

                for result, path in zip(
                    predictions, paths
                ):

                    if Path(result.path).name != Path(path).name:

                        raise ValueError(
                            "YOLO prediction order mismatch."
                        )

                probabilities = np.stack([
                    result.probs.data.cpu().numpy()
                    for result in predictions
                ])[:, order]

                inference_times = [
                    result.speed["inference"]
                    for result in predictions
                ]

            else:

                images = []

                for path in paths:

                    with Image.open(path) as image:

                        images.append(
                            transform(
                                image.convert("RGB")
                            )
                        )

                tensor = torch.stack(
                    images
                ).to(DEVICE)

                if DEVICE.type == "cuda":

                    torch.cuda.synchronize()

                begin = time.perf_counter()

                with torch.inference_mode():

                    logits = model(tensor)

                if DEVICE.type == "cuda":

                    torch.cuda.synchronize()

                elapsed = (
                    time.perf_counter() - begin
                ) * 1000

                probabilities = torch.softmax(
                    logits,
                    dim=1
                ).cpu().numpy()

                inference_times = [
                    elapsed / len(batch)
                ] * len(batch)

            for i, row in enumerate(
                batch.to_dict("records")
            ):

                probability = probabilities[i]

                predicted_index = int(
                    probability.argmax()
                )

                predicted = classes[
                    predicted_index
                ]

                top5 = np.argsort(
                    probability
                )[-5:]

                records.append({
                    "model": name,
                    "audit_id": row["audit_id"],
                    "dataset": row["dataset"],
                    "split": row["model_split"],
                    "actual_label": row["model_label"],
                    "predicted_label": predicted,
                    "confidence": float(
                        probability[predicted_index]
                    ),
                    "top5_correct": (
                        row["model_label"] in [
                            classes[j]
                            for j in top5
                        ]
                    ),
                    "brightness": row["brightness"],
                    "lighting_category": row[
                        "lighting_category"
                    ],
                    "inference_ms": inference_times[i]
                })

            if (start // BATCH_SIZE) % 25 == 0:

                print(
                    f"{name}: "
                    f"{min(start + BATCH_SIZE, len(data))}"
                    f"/{len(data)} images"
                )

        return pd.DataFrame(records)

    # ========================================================
    # 7. CALIBRATE NON-LANDMARK REJECTION
    # ========================================================

    def select_threshold(validation):

        negative = (
            validation["actual_label"]
            == "non_landmark"
        )

        if not negative.any() or negative.all():

            raise ValueError(
                "Validation requires both landmarks "
                "and non-landmarks."
            )

        scores = []

        for threshold in np.linspace(0, 1, 21):

            rejected = (
                validation["predicted_label"].eq(
                    "non_landmark"
                )
                |
                validation["confidence"].lt(
                    threshold
                )
            )

            negative_rejection = (
                rejected[negative].mean()
            )

            landmark_acceptance = (
                (~rejected[~negative]).mean()
            )

            balanced_score = (
                negative_rejection
                + landmark_acceptance
            ) / 2

            scores.append((
                balanced_score,
                -threshold,
                threshold
            ))

        return float(max(scores)[2])

    # ========================================================
    # 8. EVALUATE ALL FOUR MODELS
    # ========================================================

    summaries = []

    all_predictions = []

    lighting_results = []

    source_results = []

    class_reports = []

    model_order = [
        "yolo11n-cls",
        "yolov8n-cls",
        "resnet50",
        "vit_b_16"
    ]

    for name in model_order:

        print("\n" + "=" * 70)
        print("EVALUATING:", name.upper())
        print("=" * 70)

        model, order = load_model(
            name,
            models[name]
        )

        result = predict_model(
            name,
            model,
            order
        )

        validation = result[
            result["split"] == "val"
        ]

        threshold = select_threshold(
            validation
        )

        result["threshold"] = threshold

        result["rejected"] = (
            result["predicted_label"].eq(
                "non_landmark"
            )
            |
            result["confidence"].lt(
                threshold
            )
        )

        result["final_label"] = np.where(
            result["rejected"],
            "non_landmark",
            result["predicted_label"]
        )

        test = result[
            result["split"] == "test"
        ].copy()

        unseen = result[
            result["split"] == "unseen_test"
        ].copy()

        actual = test["actual_label"]

        predicted = test["predicted_label"]

        supported = sorted(
            actual.unique()
        )

        precision, recall, f1, _ = (
            precision_recall_fscore_support(
                actual,
                predicted,
                labels=supported,
                average="macro",
                zero_division=0
            )
        )

        _, _, val_f1, _ = (
            precision_recall_fscore_support(
                validation["actual_label"],
                validation["predicted_label"],
                labels=classes,
                average="macro",
                zero_division=0
            )
        )

        known_negative = test[
            test["actual_label"] == "non_landmark"
        ]

        landmarks = test[
            test["actual_label"] != "non_landmark"
        ]

        if known_negative.empty or landmarks.empty:

            raise ValueError(
                "Invalid held-out test composition."
            )

        summary = {
            "model": name,

            "validation_macro_f1": val_f1,

            "test_images": len(test),

            "supported_test_classes": len(supported),

            "accuracy": accuracy_score(
                actual,
                predicted
            ),

            "macro_precision": precision,

            "macro_recall": recall,

            "macro_f1": f1,

            "top5_accuracy": (
                test["top5_correct"].mean()
            ),

            "landmark_accuracy": accuracy_score(
                landmarks["actual_label"],
                landmarks["predicted_label"]
            ),

            "rejection_threshold": threshold,

            "accuracy_after_rejection": accuracy_score(
                actual,
                test["final_label"]
            ),

            "known_negative_rejection_rate": (
                known_negative["rejected"].mean()
            ),

            "known_negative_false_positive_rate": (
                1 - known_negative["rejected"].mean()
            ),

            "unseen_negative_rejection_rate": (
                unseen["rejected"].mean()
            ),

            "unseen_false_positive_rate": (
                1 - unseen["rejected"].mean()
            ),

            "landmark_false_rejection_rate": (
                landmarks["rejected"].mean()
            ),

            "average_inference_ms": (
                test["inference_ms"].mean()
            )
        }

        summaries.append(summary)

        all_predictions.append(result)

        # Lighting-condition comparison

        for category, group in landmarks.groupby(
            "lighting_category",
            observed=True
        ):

            lighting_results.append({
                "model": name,
                "lighting_category": category,
                "images": len(group),
                "accuracy": accuracy_score(
                    group["actual_label"],
                    group["predicted_label"]
                )
            })

        # Comparison across datasets

        for dataset, group in test.groupby(
            "dataset"
        ):

            source_results.append({
                "model": name,
                "dataset": dataset,
                "images": len(group),
                "accuracy": accuracy_score(
                    group["actual_label"],
                    group["predicted_label"]
                )
            })

        report = pd.DataFrame(
            classification_report(
                actual,
                predicted,
                labels=classes,
                target_names=classes,
                output_dict=True,
                zero_division=0
            )
        ).T.reset_index()

        report = report.rename(
            columns={"index": "class"}
        )

        report["model"] = name

        class_reports.append(report)

        # Confusion matrix

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=classes
        )

        pd.DataFrame(
            matrix,
            index=classes,
            columns=classes
        ).to_csv(
            OUTPUT / f"{name}_confusion_matrix.csv"
        )

        fig, ax = plt.subplots(
            figsize=(17, 15)
        )

        plot = ax.imshow(
            matrix,
            cmap="Blues"
        )

        ax.set_xticks(
            range(len(classes))
        )

        ax.set_yticks(
            range(len(classes))
        )

        ax.set_xticklabels(
            classes,
            rotation=90,
            fontsize=7
        )

        ax.set_yticklabels(
            classes,
            fontsize=7
        )

        ax.set_xlabel("Predicted class")

        ax.set_ylabel("Actual class")

        ax.set_title(
            f"{name.upper()} - Test Confusion Matrix"
        )

        fig.colorbar(plot, ax=ax)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"{name}_confusion_matrix.png",
            dpi=180
        )

        plt.close(fig)

        # Save results after each completed model

        pd.DataFrame(summaries).to_csv(
            OUTPUT / "model_evaluation_summary.csv",
            index=False
        )

        pd.concat(
            all_predictions,
            ignore_index=True
        ).to_csv(
            OUTPUT / "all_model_predictions.csv",
            index=False
        )

        pd.DataFrame(lighting_results).to_csv(
            OUTPUT / "lighting_performance.csv",
            index=False
        )

        pd.DataFrame(source_results).to_csv(
            OUTPUT / "dataset_performance.csv",
            index=False
        )

        pd.concat(
            class_reports,
            ignore_index=True
        ).to_csv(
            OUTPUT / "class_performance.csv",
            index=False
        )

        print(
            "Test accuracy:",
            round(summary["accuracy"] * 100, 2),
            "%"
        )

        print(
            "Macro F1:",
            round(summary["macro_f1"], 4)
        )

        print(
            "Unseen rejection:",
            round(
                summary[
                    "unseen_negative_rejection_rate"
                ] * 100,
                2
            ),
            "%"
        )

        del model

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # ========================================================
    # 9. DISSERTATION COMPARISON GRAPHS
    # ========================================================

    comparison = pd.DataFrame(
        summaries
    ).set_index("model")

    ax = (
        comparison[
            [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1"
            ]
        ] * 100
    ).plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "Landmark Recognition Model Comparison"
    )

    ax.set_ylabel("Performance (%)")

    ax.set_ylim(0, 100)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "01_model_performance_comparison.png",
        dpi=200
    )

    plt.close()

    ax = (
        comparison[
            [
                "known_negative_rejection_rate",
                "unseen_negative_rejection_rate"
            ]
        ] * 100
    ).plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Non-Landmark Rejection Performance"
    )

    ax.set_ylabel("Rejection rate (%)")

    ax.set_ylim(0, 100)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "02_negative_rejection_comparison.png",
        dpi=200
    )

    plt.close()

    lighting = pd.DataFrame(
        lighting_results
    ).pivot(
        index="lighting_category",
        columns="model",
        values="accuracy"
    )

    ax = (
        lighting * 100
    ).plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        "Landmark Recognition by Image Brightness"
    )

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 100)

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "03_lighting_performance.png",
        dpi=200
    )

    plt.close()

    ax = comparison[
        "average_inference_ms"
    ].plot(
        kind="bar",
        figsize=(10, 6),
        color="steelblue"
    )

    ax.set_title(
        "Average Model Inference Time"
    )

    ax.set_ylabel("Milliseconds per image")

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "04_inference_time_comparison.png",
        dpi=200
    )

    plt.close()

    # Select the deployment model using validation,
    # not the final test data.

    selected = comparison[
        "validation_macro_f1"
    ].idxmax()

    with open(
        OUTPUT / "selected_deployment_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump({
            "model": selected,
            "checkpoint_path": models[selected],
            "selection_metric": "validation_macro_f1",
            "rejection_threshold": float(
                comparison.loc[
                    selected,
                    "rejection_threshold"
                ]
            )
        }, file, indent=4)

    # ========================================================
    # 10. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 7 COMPLETED")
    print("=" * 70)

    print(
        comparison[[
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "unseen_negative_rejection_rate",
            "average_inference_ms"
        ]].round(4).to_string()
    )

    print(
        "\nSelected deployment model:",
        selected
    )

    print("\nResults saved in:")
    print(OUTPUT)

    print("\nNEXT STEP: EXPLAINABLE AI")
    print("=" * 70)


if __name__ == "__main__":

    launch()