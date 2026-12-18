# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 06:47:24 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

import os
import sys
import subprocess
from pathlib import Path

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

ML_ENV = Path(
    r"C:\Users\Samsung\AppData\Local\landmark_ml_env"
)

ML_PYTHON = ML_ENV / "Scripts" / "python.exe"


# ============================================================
# 2. AUTOMATIC ENVIRONMENT LAUNCHER
# ============================================================

def launch_training():

    if Path(sys.prefix).resolve() == ML_ENV.resolve():

        train_models()

    else:

        if not ML_PYTHON.is_file():

            raise FileNotFoundError(ML_PYTHON)

        clean_env = os.environ.copy()

        for key in list(clean_env):

            if key.startswith(("CONDA_", "PYTHON", "QT_")):

                clean_env.pop(key, None)

        clean_env.pop("VIRTUAL_ENV", None)

        windows = Path(os.environ["SystemRoot"])

        clean_env["PATH"] = os.pathsep.join([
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
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace"
        )

        for line in process.stdout:

            print(line, end="", flush=True)

        if process.wait() != 0:

            raise RuntimeError(
                "Step 6 encountered a training error."
            )


# ============================================================
# 3. MAIN TRAINING FUNCTION
# ============================================================

def train_models():

    import gc
    import json
    import time
    import hashlib
    import random

    import numpy as np
    import pandas as pd

    import torch
    import torch.nn as nn

    from PIL import Image

    from torch.utils.data import (
        Dataset,
        DataLoader,
        TensorDataset
    )

    from torchvision import transforms

    from torchvision.models import (
        resnet50,
        ResNet50_Weights,
        vit_b_16,
        ViT_B_16_Weights
    )

    from sklearn.metrics import f1_score

    # ========================================================
    # 4. TRAINING SETTINGS
    # ========================================================

    SEED = 42
    EPOCHS = 8
    BATCH_SIZE = 16
    LEARNING_RATE = 0.001
    IMAGE_SIZE = 224

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    FEATURE_BATCH = (
        16 if torch.cuda.is_available() else 8
    )

    torch.set_num_threads(
        max(1, min(8, (os.cpu_count() or 4) // 2))
    )

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

    OUTPUT = (
        PROJECT
        / "processed_data"
        / "model_training"
    )

    MANIFEST = OUTPUT / "training_manifest.csv"

    CLASS_MAPPING = OUTPUT / "class_mapping.json"

    YOLO_REPORT = OUTPUT / "trained_models.csv"

    MODEL_OUTPUT = (
        PROJECT / "models" / "resnet50_vit"
    )

    MODEL_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    CACHE = (
        ML_ENV / "landmark_feature_cache"
    )

    CACHE.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.hub.set_dir(
        str(ML_ENV / "pretrained_weights")
    )

    print("=" * 70)
    print("STEP 6 - RESNET50 AND VISION TRANSFORMER TRAINING")
    print("=" * 70)

    print("PyTorch:", torch.__version__)
    print("Training device:", DEVICE)

    # ========================================================
    # 5. CHECK STEP 5 COMPLETION
    # ========================================================

    for file in [
        MANIFEST,
        CLASS_MAPPING,
        YOLO_REPORT
    ]:

        if not file.is_file():

            raise FileNotFoundError(file)

    yolo_results = pd.read_csv(
        YOLO_REPORT,
        dtype=str
    )

    required_models = {
        "yolo11n-cls",
        "yolov8n-cls"
    }

    if not required_models.issubset(
        set(yolo_results["model"])
    ):

        raise ValueError(
            "Step 5 YOLO model training is incomplete."
        )

    for row in yolo_results.itertuples(index=False):

        if row.model in required_models:

            if not Path(row.best_model_path).is_file():

                raise FileNotFoundError(
                    row.best_model_path
                )

    print("Step 5 model validation: PASSED")

    # ========================================================
    # 6. LOAD EXISTING DATASET
    # ========================================================

    df = pd.read_csv(
        MANIFEST,
        dtype=str,
        keep_default_na=False
    )

    required_columns = {
        "audit_id",
        "model_split",
        "model_label",
        "model_image_path"
    }

    if not required_columns.issubset(df.columns):

        raise ValueError(
            f"Missing columns: "
            f"{required_columns - set(df.columns)}"
        )

    if df["audit_id"].duplicated().any():

        raise ValueError("Duplicate image IDs.")

    with open(
        CLASS_MAPPING,
        "r",
        encoding="utf-8"
    ) as file:

        mapping = json.load(file)

    classes = [
        mapping[str(i)]
        for i in range(len(mapping))
    ]

    class_to_idx = {
        label: i
        for i, label in enumerate(classes)
    }

    train_df = df[
        df["model_split"] == "train"
    ].sort_values("audit_id").reset_index(drop=True)

    val_df = df[
        df["model_split"] == "val"
    ].sort_values("audit_id").reset_index(drop=True)

    if set(train_df["model_label"]) != set(classes):

        raise ValueError(
            "Training class mapping mismatch."
        )

    if set(val_df["model_label"]) != set(classes):

        raise ValueError(
            "Validation class mapping mismatch."
        )

    print("\nTraining images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Total classes:", len(classes))

    print(
        "Final test and unseen negative images "
        "are excluded from training."
    )

    signature_data = pd.concat([
        train_df,
        val_df
    ])[[
        "audit_id",
        "model_split",
        "model_label",
        "model_image_path"
    ]].to_csv(index=False)

    signature = hashlib.sha256(
        signature_data.encode()
    ).hexdigest()[:12]

    RUN_OUTPUT = MODEL_OUTPUT / signature

    RUN_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # 7. IMAGE TRANSFORMATION
    # ========================================================

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])

    class LandmarkDataset(Dataset):

        def __init__(self, frame):

            self.frame = frame.reset_index(drop=True)

        def __len__(self):

            return len(self.frame)

        def __getitem__(self, index):

            row = self.frame.iloc[index]

            path = Path(row["model_image_path"])

            if not path.is_file():

                raise FileNotFoundError(path)

            with Image.open(path) as original:

                image = original.convert("RGB")

                image = transform(image)

            label = class_to_idx[
                row["model_label"]
            ]

            return image, label

    # ========================================================
    # 8. PRETRAINED FEATURE EXTRACTION
    # ========================================================

    def extract_features(
        backbone,
        frame,
        model_name,
        split_name,
        feature_dim
    ):

        cache_file = (
            CACHE
            / f"{signature}_{model_name}_{split_name}.pt"
        )

        expected_labels = torch.tensor([
            class_to_idx[label]
            for label in frame["model_label"]
        ], dtype=torch.long)

        if cache_file.is_file():

            saved = torch.load(
                cache_file,
                map_location="cpu",
                weights_only=True
            )

            if (
                saved["features"].shape
                == (len(frame), feature_dim)
                and torch.equal(
                    saved["labels"],
                    expected_labels
                )
            ):

                print(
                    f"Using cached features: "
                    f"{model_name} - {split_name}"
                )

                return (
                    saved["features"],
                    saved["labels"]
                )

        dataset = LandmarkDataset(frame)

        loader = DataLoader(
            dataset,
            batch_size=FEATURE_BATCH,
            shuffle=False,
            num_workers=0
        )

        feature_list = []

        label_list = []

        backbone.eval()

        print(
            f"\nExtracting {model_name} "
            f"{split_name} features..."
        )

        with torch.inference_mode():

            for batch, (images, labels) in enumerate(
                loader, start=1
            ):

                images = images.to(DEVICE)

                features = backbone(images)

                feature_list.append(
                    features.cpu()
                )

                label_list.append(
                    labels.cpu()
                )

                if batch % 50 == 0:

                    print(
                        f"Feature batches: "
                        f"{batch}/{len(loader)}"
                    )

        features = torch.cat(
            feature_list
        ).clone()

        labels = torch.cat(
            label_list
        )

        if features.shape != (
            len(frame), feature_dim
        ):

            raise ValueError(
                "Feature extraction shape mismatch."
            )

        torch.save({
            "features": features,
            "labels": labels
        }, cache_file)

        return features, labels

    # ========================================================
    # 9. TRAIN MODEL CLASSIFICATION HEAD
    # ========================================================

    def train_classifier(
        model_name,
        weights_name,
        feature_dim,
        train_features,
        train_labels,
        val_features,
        val_labels
    ):

        torch.manual_seed(SEED)

        folder = RUN_OUTPUT / model_name

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        checkpoint_path = folder / "best_model.pth"

        history_path = folder / "training_history.csv"

        train_loader = DataLoader(
            TensorDataset(
                train_features,
                train_labels
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            TensorDataset(
                val_features,
                val_labels
            ),
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        classifier = nn.Linear(
            feature_dim,
            len(classes)
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.AdamW(
            classifier.parameters(),
            lr=LEARNING_RATE
        )

        history = []

        best_accuracy = -1

        best_epoch = 0

        best_f1 = 0.0

        for epoch in range(1, EPOCHS + 1):

            epoch_start = time.time()

            classifier.train()

            train_loss = 0.0

            train_correct = 0

            train_total = 0

            for features, labels in train_loader:

                features = features.to(DEVICE)

                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                outputs = classifier(features)

                loss = criterion(outputs, labels)

                loss.backward()

                optimizer.step()

                train_loss += (
                    loss.item() * labels.size(0)
                )

                train_correct += (
                    outputs.argmax(1) == labels
                ).sum().item()

                train_total += labels.size(0)

            classifier.eval()

            val_loss = 0.0

            val_correct = 0

            val_total = 0

            predictions = []

            actual_labels = []

            with torch.no_grad():

                for features, labels in val_loader:

                    features = features.to(DEVICE)

                    labels = labels.to(DEVICE)

                    outputs = classifier(features)

                    loss = criterion(outputs, labels)

                    predicted = outputs.argmax(1)

                    val_loss += (
                        loss.item() * labels.size(0)
                    )

                    val_correct += (
                        predicted == labels
                    ).sum().item()

                    val_total += labels.size(0)

                    predictions.extend(
                        predicted.cpu().tolist()
                    )

                    actual_labels.extend(
                        labels.cpu().tolist()
                    )

            train_accuracy = (
                train_correct / train_total
            )

            val_accuracy = (
                val_correct / val_total
            )

            macro_f1 = f1_score(
                actual_labels,
                predictions,
                labels=list(range(len(classes))),
                average="macro",
                zero_division=0
            )

            history.append({
                "epoch": epoch,
                "train_loss": train_loss / train_total,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss / val_total,
                "val_accuracy": val_accuracy,
                "val_macro_f1": macro_f1,
                "epoch_seconds": round(
                    time.time() - epoch_start,
                    2
                )
            })

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Train accuracy: {train_accuracy:.4f} | "
                f"Validation accuracy: {val_accuracy:.4f} | "
                f"Macro F1: {macro_f1:.4f}"
            )

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy

                best_epoch = epoch

                best_f1 = macro_f1

                torch.save({
                    "architecture": model_name,
                    "pretrained_weights": weights_name,
                    "training_strategy": "frozen_backbone",
                    "feature_dim": feature_dim,
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "normalization_mean": MEAN,
                    "normalization_std": STD,
                    "dataset_signature": signature,
                    "best_epoch": best_epoch,
                    "validation_accuracy": best_accuracy,
                    "validation_macro_f1": best_f1,
                    "head_state_dict": {
                        key: value.detach().cpu()
                        for key, value
                        in classifier.state_dict().items()
                    }
                }, checkpoint_path)

            pd.DataFrame(history).to_csv(
                history_path,
                index=False
            )

        return {
            "model": model_name,
            "training_strategy": "frozen_backbone",
            "best_epoch": best_epoch,
            "validation_accuracy": best_accuracy,
            "validation_macro_f1": best_f1,
            "checkpoint_path": str(checkpoint_path)
        }

    # ========================================================
    # 10. RESNET50 AND VISION TRANSFORMER
    # ========================================================

    results = []

    for model_name in [
        "resnet50",
        "vit_b_16"
    ]:

        start_time = time.time()

        print("\n" + "=" * 70)
        print("TRAINING:", model_name.upper())
        print("=" * 70)

        if model_name == "resnet50":

            weights = (
                ResNet50_Weights.IMAGENET1K_V2
            )

            backbone = resnet50(
                weights=weights
            )

            feature_dim = (
                backbone.fc.in_features
            )

            backbone.fc = nn.Identity()

        else:

            weights = (
                ViT_B_16_Weights.IMAGENET1K_V1
            )

            backbone = vit_b_16(
                weights=weights
            )

            feature_dim = backbone.hidden_dim

            backbone.heads = nn.Identity()

        for parameter in backbone.parameters():

            parameter.requires_grad = False

        backbone = backbone.to(DEVICE)

        backbone.eval()

        train_features, train_labels = extract_features(
            backbone,
            train_df,
            model_name,
            "train",
            feature_dim
        )

        val_features, val_labels = extract_features(
            backbone,
            val_df,
            model_name,
            "val",
            feature_dim
        )

        del backbone

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        result = train_classifier(
            model_name,
            weights.name,
            feature_dim,
            train_features,
            train_labels,
            val_features,
            val_labels
        )

        result["training_seconds"] = round(
            time.time() - start_time,
            2
        )

        results.append(result)

        pd.DataFrame(results).to_csv(
            OUTPUT / "resnet_vit_training_summary.csv",
            index=False
        )

        del train_features
        del val_features

        gc.collect()

        print("\nModel completed:", model_name)

        print(
            "Best validation accuracy:",
            round(
                result["validation_accuracy"] * 100,
                2
            ),
            "%"
        )

    # ========================================================
    # 11. FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("STEP 6 COMPLETED")
    print("=" * 70)

    print(
        pd.DataFrame(results).to_string(index=False)
    )

    print("\nModel files:", RUN_OUTPUT)

    print(
        "\nTraining report:",
        OUTPUT / "resnet_vit_training_summary.csv"
    )

    print("\nNEXT STEP: MODEL EVALUATION AND COMPARISON")

    print("=" * 70)


if __name__ == "__main__":

    launch_training()