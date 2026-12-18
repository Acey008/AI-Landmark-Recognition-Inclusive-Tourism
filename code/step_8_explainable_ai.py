# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 10:27:29 2026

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

        run_xai()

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

            raise RuntimeError("XAI processing failed.")


# ============================================================
# 2. EXPLAINABLE AI FUNCTION
# ============================================================

def run_xai():

    import json
    import math

    import numpy as np
    import pandas as pd

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from PIL import Image

    from ultralytics import YOLO

    from torchvision import transforms

    from torchvision.models import (
        resnet50,
        ResNet50_Weights,
        vit_b_16,
        ViT_B_16_Weights
    )

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    torch.set_num_threads(
        max(1, min(8, (os.cpu_count() or 4) // 2))
    )

    torch.hub.set_dir(
        str(ML_ENV / "pretrained_weights")
    )

    TRAINING = (
        PROJECT
        / "processed_data"
        / "model_training"
    )

    EVALUATION = (
        PROJECT
        / "processed_data"
        / "model_evaluation"
    )

    OUTPUT = (
        PROJECT
        / "processed_data"
        / "explainable_ai"
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    IG_STEPS = 24
    IG_BATCH = 4

    print("=" * 70)
    print("STEP 8 - EXPLAINABLE AI")
    print("=" * 70)

    # ========================================================
    # 3. LOAD SELECTED MODEL AND PREDICTIONS
    # ========================================================

    with open(
        EVALUATION / "selected_deployment_model.json",
        encoding="utf-8"
    ) as file:

        selected = json.load(file)

    model_name = selected["model"]

    checkpoint_path = selected["checkpoint_path"]

    predictions = pd.read_csv(
        EVALUATION / "all_model_predictions.csv"
    )

    predictions = predictions[
        predictions["model"] == model_name
    ].copy()

    manifest = pd.read_csv(
        TRAINING / "training_manifest.csv",
        dtype=str
    )

    predictions = predictions.merge(
        manifest[
            ["audit_id", "model_image_path"]
        ],
        on="audit_id",
        validate="one_to_one"
    )

    print("Selected model:", model_name)
    print("Processing device:", DEVICE)

    # ========================================================
    # 4. SELECT REPRESENTATIVE TEST IMAGES
    # ========================================================

    landmarks = predictions[
        (predictions["split"] == "test")
        &
        (predictions["actual_label"] != "non_landmark")
    ]

    correct = landmarks[
        landmarks["actual_label"]
        == landmarks["predicted_label"]
    ].sort_values("confidence")

    incorrect = landmarks[
        landmarks["actual_label"]
        != landmarks["predicted_label"]
    ].sort_values("confidence")

    unseen = predictions[
        predictions["split"] == "unseen_test"
    ].copy()

    def pick_two(frame, category):

        chosen = pd.concat([
            frame.head(1),
            frame.tail(1)
        ]).drop_duplicates("audit_id").copy()

        chosen["sample_category"] = category

        return chosen

    correct_samples = pick_two(
        correct,
        "Correct prediction"
    )

    incorrect_samples = pick_two(
        incorrect,
        "Incorrect prediction"
    )

    false_accepts = unseen[
        unseen["final_label"] != "non_landmark"
    ]

    if not false_accepts.empty:

        negative_sample = false_accepts.sort_values(
            "confidence",
            ascending=False
        ).head(1).copy()

    else:

        negative_sample = unseen.sort_values(
            "confidence",
            ascending=False
        ).head(1).copy()

    negative_sample["sample_category"] = (
        "Unseen non-landmark"
    )

    samples = pd.concat([
        correct_samples,
        incorrect_samples,
        negative_sample
    ], ignore_index=True)

    if samples.empty:

        raise ValueError(
            "No eligible explanation samples."
        )

    print("Selected explanation images:", len(samples))

    # ========================================================
    # 5. LOAD MODEL AND TARGET FEATURE LAYER
    # ========================================================

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    logit_holder = {}

    if model_name.startswith("yolo"):

        yolo = YOLO(checkpoint_path)

        # Initialise the exact YOLO preprocessing pipeline.

        yolo.predict(
            source=samples.iloc[0]["model_image_path"],
            imgsz=224,
            device=(
                0 if DEVICE.type == "cuda"
                else "cpu"
            ),
            verbose=False
        )

        preprocess = yolo.predictor.transforms

        model = yolo.model

        head = model.model[-1]

        if not (
            hasattr(head, "conv")
            and hasattr(head, "linear")
        ):

            raise ValueError(
                "Unsupported YOLO classification head."
            )

        target_layer = head.conv

        classes = [
            yolo.names[i]
            for i in range(len(yolo.names))
        ]

        mean = [0, 0, 0]
        std = [1, 1, 1]

        for operation in getattr(
            preprocess, "transforms", []
        ):

            if (
                hasattr(operation, "mean")
                and hasattr(operation, "std")
            ):

                mean = list(operation.mean)
                std = list(operation.std)

        # Capture the raw classification logits.

        def logit_hook(module, inputs, output):

            logit_holder["logits"] = output

        logit_handle = head.linear.register_forward_hook(
            logit_hook
        )

    else:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        classes = checkpoint["classes"]

        dimensions = checkpoint["feature_dim"]

        mean = checkpoint["normalization_mean"]

        std = checkpoint["normalization_std"]

        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=mean,
                std=std
            )
        ])

        if model_name == "resnet50":

            model = resnet50(
                weights=ResNet50_Weights[
                    checkpoint["pretrained_weights"]
                ]
            )

            model.fc = nn.Linear(
                dimensions,
                len(classes)
            )

            model.fc.load_state_dict(
                checkpoint["head_state_dict"]
            )

            target_layer = model.layer4[-1]

        else:

            model = vit_b_16(
                weights=ViT_B_16_Weights[
                    checkpoint["pretrained_weights"]
                ]
            )

            model.heads = nn.Linear(
                dimensions,
                len(classes)
            )

            model.heads.load_state_dict(
                checkpoint["head_state_dict"]
            )

            # Feature tokens before the final attention block.

            target_layer = (
                model.encoder.layers[-1].ln_1
            )

    model = model.float().to(DEVICE)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad = False

    def forward_logits(tensor):

        output = model(tensor)

        if model_name.startswith("yolo"):

            return logit_holder["logits"]

        return output

    # ========================================================
    # 6. NORMALISE HEATMAPS
    # ========================================================

    def normalise_map(array):

        array = np.nan_to_num(
            array,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        minimum = array.min()

        maximum = array.max()

        if maximum - minimum < 1e-8:

            return np.zeros_like(array)

        return (
            array - minimum
        ) / (
            maximum - minimum
        )

    def spatial_features(tensor):

        if tensor.ndim == 4:

            return tensor

        if tensor.ndim == 3:

            # Remove ViT's class token.

            tensor = tensor[:, 1:, :]

            n, tokens, channels = tensor.shape

            size = math.isqrt(tokens)

            if size * size != tokens:

                raise ValueError(
                    "Invalid ViT patch dimensions."
                )

            return tensor.transpose(
                1, 2
            ).reshape(
                n, channels, size, size
            )

        raise ValueError(
            "Unsupported feature shape."
        )

    def resize_map(tensor):

        result = F.interpolate(
            tensor.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        return normalise_map(
            result.squeeze().detach().cpu().numpy()
        )

    # ========================================================
    # 7. GRAD-CAM AND GRAD-CAM++
    # ========================================================

    def generate_cam(image_tensor):

        captured = {}

        def feature_hook(module, inputs, output):

            captured["activation"] = output

        handle = target_layer.register_forward_hook(
            feature_hook
        )

        try:

            x = image_tensor.detach().clone()

            x.requires_grad_(True)

            logits = forward_logits(x)

            target = int(
                logits.argmax(dim=1).item()
            )

            score = logits[0, target]

            activation = captured["activation"]

            gradient = torch.autograd.grad(
                score,
                activation
            )[0]

            features = spatial_features(
                activation.detach()
            )

            gradients = spatial_features(
                gradient.detach()
            )

            # Standard Grad-CAM

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.relu(
                (weights * features).sum(dim=1)
            )

            # Grad-CAM++ approximation

            grad2 = gradients.pow(2)

            grad3 = gradients.pow(3)

            denominator = (
                2 * grad2
                + features.sum(
                    dim=(2, 3),
                    keepdim=True
                ) * grad3
            )

            alpha = torch.where(
                denominator.abs() > 1e-8,
                grad2 / denominator,
                torch.zeros_like(grad2)
            )

            weights_pp = (
                alpha * torch.relu(gradients)
            ).sum(
                dim=(2, 3),
                keepdim=True
            )

            cam_pp = torch.relu(
                (weights_pp * features).sum(dim=1)
            )

            confidence = torch.softmax(
                logits.detach(),
                dim=1
            )[0, target].item()

            return (
                resize_map(cam),
                resize_map(cam_pp),
                target,
                confidence
            )

        finally:

            handle.remove()

    # ========================================================
    # 8. INTEGRATED GRADIENTS
    # ========================================================

    def integrated_gradients(
        image_tensor,
        baseline,
        target
    ):

        image_tensor = image_tensor.detach()

        difference = image_tensor - baseline

        accumulated = torch.zeros_like(
            image_tensor
        )

        alphas = torch.linspace(
            0,
            1,
            IG_STEPS + 1,
            device=DEVICE
        )

        for start in range(
            0,
            len(alphas),
            IG_BATCH
        ):

            values = alphas[
                start:start + IG_BATCH
            ]

            scaled = (
                baseline
                + values.view(-1, 1, 1, 1)
                * difference
            ).detach().requires_grad_(True)

            logits = forward_logits(scaled)

            score = logits[:, target].sum()

            gradients = torch.autograd.grad(
                score,
                scaled
            )[0]

            # Trapezoidal integration weights

            weights = torch.ones(
                len(values),
                device=DEVICE
            )

            if start == 0:

                weights[0] = 0.5

            if start + len(values) == len(alphas):

                weights[-1] = 0.5

            accumulated += (
                gradients
                * weights.view(-1, 1, 1, 1)
            ).sum(
                dim=0,
                keepdim=True
            ).detach()

        attribution = (
            difference
            * accumulated
            / IG_STEPS
        )

        heatmap = attribution.abs().sum(
            dim=1
        ).squeeze().cpu().numpy()

        with torch.no_grad():

            original_score = forward_logits(
                image_tensor
            )[0, target].item()

            baseline_score = forward_logits(
                baseline
            )[0, target].item()

        completeness_error = (
            original_score
            - baseline_score
            - attribution.sum().item()
        )

        return (
            normalise_map(heatmap),
            completeness_error
        )

    # ========================================================
    # 9. ATTRIBUTION DELETION TEST
    # ========================================================

    def deletion_test(
        heatmap,
        image_tensor,
        baseline,
        target
    ):

        if np.ptp(heatmap) < 1e-8:

            return np.nan

        flat = torch.tensor(
            heatmap.flatten(),
            device=DEVICE
        )

        number = int(
            flat.numel() * 0.20
        )

        indexes = torch.topk(
            flat,
            number
        ).indices

        mask = torch.zeros(
            flat.numel(),
            dtype=torch.bool,
            device=DEVICE
        )

        mask[indexes] = True

        mask = mask.reshape(
            1, 1, 224, 224
        )

        modified = torch.where(
            mask,
            baseline,
            image_tensor
        )

        with torch.no_grad():

            before = forward_logits(
                image_tensor
            )[0, target].item()

            after = forward_logits(
                modified
            )[0, target].item()

        return before - after

    # ========================================================
    # 10. CREATE EXPLANATION FIGURES
    # ========================================================

    results = []

    baseline = preprocess(
        Image.new(
            "RGB",
            (224, 224),
            (0, 0, 0)
        )
    ).unsqueeze(0).to(DEVICE)

    for _, row in samples.iterrows():

        print(
            "\nExplaining:",
            row["audit_id"],
            row["sample_category"]
        )

        with Image.open(
            row["model_image_path"]
        ) as image:

            image = image.convert("RGB")

            tensor = preprocess(
                image
            ).unsqueeze(0).to(DEVICE)

        cam, cam_pp, target, confidence = (
            generate_cam(tensor)
        )

        ig, error = integrated_gradients(
            tensor,
            baseline,
            target
        )

        target_name = classes[target]

        explanation_maps = {
            "Grad-CAM": cam,
            "Grad-CAM++": cam_pp,
            "Integrated Gradients": ig
        }

        # Reverse input normalisation for display.

        rgb = tensor.detach().cpu().squeeze(0)

        rgb = (
            rgb
            * torch.tensor(std).view(3, 1, 1)
            + torch.tensor(mean).view(3, 1, 1)
        )

        rgb = rgb.clamp(
            0, 1
        ).permute(
            1, 2, 0
        ).numpy()

        fig, axes = plt.subplots(
            1, 4,
            figsize=(17, 5)
        )

        axes[0].imshow(rgb)

        axes[0].set_title("Input Image")

        axes[0].axis("off")

        for axis, (method, heatmap) in zip(
            axes[1:],
            explanation_maps.items()
        ):

            axis.imshow(rgb)

            axis.imshow(
                heatmap,
                cmap="magma",
                alpha=heatmap * 0.65,
                vmin=0,
                vmax=1
            )

            axis.set_title(method)

            axis.axis("off")

            score_drop = deletion_test(
                heatmap,
                tensor,
                baseline,
                target
            )

            results.append({
                "model": model_name,
                "audit_id": row["audit_id"],
                "category": row["sample_category"],
                "actual_label": row["actual_label"],
                "evaluation_prediction": row[
                    "predicted_label"
                ],
                "explained_prediction": target_name,
                "prediction_matches_evaluation": (
                    target_name == row["predicted_label"]
                ),
                "final_label_after_rejection": row[
                    "final_label"
                ],
                "confidence": confidence,
                "xai_method": method,
                "deletion_logit_drop": score_drop,
                "ig_completeness_error": (
                    error
                    if method == "Integrated Gradients"
                    else np.nan
                )
            })

        fig.suptitle(
            f"{model_name.upper()} | "
            f"Actual: {row['actual_label']} | "
            f"Predicted: {target_name} | "
            f"Confidence: {confidence:.2%}",
            fontsize=11
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"{row['audit_id']}_xai.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Explanation saved.")

    # ========================================================
    # 11. SAVE XAI REPORT AND METHOD COMPARISON
    # ========================================================

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "xai_explanation_report.csv",
        index=False
    )

    comparison = report.groupby(
        "xai_method"
    ).agg(
        images=("audit_id", "nunique"),
        mean_logit_drop=(
            "deletion_logit_drop", "mean"
        ),
        valid_deletion_tests=(
            "deletion_logit_drop", "count"
        )
    )

    comparison.to_csv(
        OUTPUT / "xai_method_comparison.csv"
    )

    ax = comparison[
        "mean_logit_drop"
    ].plot(
        kind="bar",
        figsize=(10, 5),
        color="steelblue"
    )

    ax.set_title(
        "XAI Attribution Deletion Comparison"
    )

    ax.set_ylabel(
        "Mean target logit decrease"
    )

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "xai_method_comparison.png",
        dpi=200
    )

    plt.close()

    if model_name.startswith("yolo"):

        logit_handle.remove()

    print("\n" + "=" * 70)
    print("STEP 8 COMPLETED")
    print("=" * 70)

    print("Explained model:", model_name)

    print("Images explained:", len(samples))

    print("XAI techniques implemented: 3")

    print("\n", comparison)

    print("\nResults saved in:")
    print(OUTPUT)

    print("\nNEXT STEP: STREAMLIT APPLICATION")


if __name__ == "__main__":

    launch()