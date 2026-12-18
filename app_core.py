# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 19:38:45 2026

@author: Samsung
"""

# -*- coding: utf-8 -*-

# STEP 9.1 - LANDMARK TOURISM APPLICATION
# Anchal Chauhan
# Birmingham Newman University


import os
import subprocess
import webbrowser
import time
from pathlib import Path

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PROCESSED = PROJECT / "processed_data"
TRAINING = PROCESSED / "model_training"
EVALUATION = PROCESSED / "model_evaluation"
XAI = PROCESSED / "explainable_ai"
HYPOTHESES = PROCESSED / "hypothesis_evaluation"

SAMPLES = PROJECT / "application_test_images"

ML_PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local"
    r"\landmark_ml_env\Scripts\python.exe"
)

PORT = 8504
SIZE = 224


# ============================================================
# 1. APPLICATION LAUNCHER
# ============================================================

def launch():

    if not ML_PYTHON.is_file():
        raise FileNotFoundError(ML_PYTHON)

    env = os.environ.copy()

    for key in list(env):
        if key.upper().startswith(
            ("CONDA", "PYTHON", "QT_")
        ):
            env.pop(key, None)

    env.pop("VIRTUAL_ENV", None)
    env.pop("MPLBACKEND", None)

    env["PATH"] = os.pathsep.join([
        str(ML_PYTHON.parent),
        r"C:\Windows\System32",
        r"C:\Windows"
    ])

    env["LANDMARK_INTELLIGENCE_RUNNING"] = "1"

    log_path = PROJECT / "landmark_intelligence_log.txt"

    command = [
        str(ML_PYTHON),
        "-m", "streamlit", "run",
        str(Path(__file__).resolve()),
        "--server.headless=true",
        "--server.address=127.0.0.1",
        f"--server.port={PORT}",
        "--browser.gatherUsageStats=false",
        "--theme.base=light",
        "--theme.primaryColor=#087E83",
        "--theme.backgroundColor=#F5F7FA",
        "--theme.secondaryBackgroundColor=#EAF0F4",
        "--theme.textColor=#153448"
    ]

    with open(log_path, "w", encoding="utf-8") as log:

        process = subprocess.Popen(
            command,
            env=env,
            cwd=str(PROJECT),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT
        )

    print("=" * 70)
    print("LANDMARK INTELLIGENCE - RESEARCH APPLICATION")
    print("=" * 70)

    time.sleep(5)

    if process.poll() is None:

        url = f"http://127.0.0.1:{PORT}"

        print("Application started.")
        print("Open:", url)

        webbrowser.open(url)

    else:

        print("Application failed to start.")
        print(log_path.read_text(
            encoding="utf-8",
            errors="replace"
        ))


# ============================================================
# 2. TOURISM KNOWLEDGE BASE
# ============================================================

LANDMARKS = {

    "big_ben": (
        "Big Ben",
        "Westminster",
        "The Great Bell within the Elizabeth Tower.",
        "Check mobility restrictions for tower tours.",
        "Westminster",
        "https://www.parliament.uk/visiting/"
    ),

    "british_museum": (
        "British Museum",
        "Bloomsbury",
        "A museum of world history, culture and art.",
        "Check step-free entrances, lifts and sensory support.",
        "Tottenham Court Road and Holborn",
        "https://www.britishmuseum.org/"
    ),

    "buckingham_palace": (
        "Buckingham Palace",
        "Westminster",
        "The official London residence of the British monarch.",
        "Check accessible visitor routes and tour arrangements.",
        "Victoria and Green Park",
        "https://www.rct.uk/"
    ),

    "london_eye": (
        "London Eye",
        "South Bank",
        "An observation wheel beside the River Thames.",
        "Check wheelchair boarding and mobility requirements.",
        "Waterloo",
        "https://www.londoneye.com/"
    ),

    "natural_history_museum": (
        "Natural History Museum",
        "South Kensington",
        "A scientific museum dedicated to the natural world.",
        "Check accessible entrances, lifts and quiet spaces.",
        "South Kensington",
        "https://www.nhm.ac.uk/"
    ),

    "st_pauls_cathedral": (
        "St Paul's Cathedral",
        "City of London",
        "A historic cathedral designed by Christopher Wren.",
        "Check accessible entrances and floor-level routes.",
        "St Paul's",
        "https://www.stpauls.co.uk/"
    ),

    "the_shard": (
        "The Shard",
        "London Bridge",
        "A modern skyscraper designed by Renzo Piano.",
        "Confirm lift access and mobility support.",
        "London Bridge",
        "https://www.theviewfromtheshard.com/"
    ),

    "tower_bridge": (
        "Tower Bridge",
        "River Thames",
        "A historic bascule and suspension bridge opened in 1894.",
        "Check wheelchair access, lifts and visitor assistance.",
        "Tower Hill and London Bridge",
        "https://www.towerbridge.org.uk/"
    ),

    "tower_of_london": (
        "Tower of London",
        "Tower Hill",
        "A historic fortress housing the Crown Jewels.",
        "Cobblestones and stairs may restrict certain routes.",
        "Tower Hill",
        "https://www.hrp.org.uk/tower-of-london/"
    ),

    "westminster_abbey": (
        "Westminster Abbey",
        "Westminster",
        "A Gothic church associated with royal coronations.",
        "Check accessible entrances and visitor assistance.",
        "Westminster",
        "https://www.westminster-abbey.org/"
    )
}


# ============================================================
# 3. MAIN APPLICATION
# ============================================================

def app():

    import io
    import re
    import json
    import threading

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from PIL import Image, ImageOps

    import torch
    import torch.nn.functional as F

    import streamlit as st

    from ultralytics import YOLO


    # ========================================================
    # 4. PROFESSIONAL INTERFACE
    # ========================================================

    st.set_page_config(
        page_title="Landmark Intelligence",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown(
        """
        <style>

        .block-container {
            max-width: 1200px;
            padding-top: 1.8rem;
            padding-bottom: 2rem;
        }

        .brand {
            background: linear-gradient(
                115deg, #153448, #087E83
            );
            border-radius: 14px;
            padding: 20px 25px;
            color: white;
            margin-bottom: 12px;
        }

        .brand h1 {
            font-size: 30px;
            color: white;
            margin: 0;
            padding: 0;
            letter-spacing: -0.8px;
        }

        .brand p {
            color: #DCEEEF;
            font-size: 14px;
            margin: 5px 0 0 0;
        }

        h2 {
            font-size: 24px !important;
            letter-spacing: -0.4px;
        }

        h3 {
            font-size: 18px !important;
        }

        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DCE5E9;
            border-left: 4px solid #087E83;
            border-radius: 10px;
            padding: 12px 16px;
            box-shadow: 0 3px 10px rgba(21,52,72,0.035);
        }

        div[data-testid="stMetricValue"] {
            font-size: 28px;
            font-weight: 700;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #DCE5E9;
            border-radius: 12px;
        }

        section[data-testid="stSidebar"] {
            background: #EAF0F4;
            min-width: 230px;
        }

        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }

        div[data-testid="stCaptionContainer"] {
            font-size: 12px;
        }

        footer {
            visibility: hidden;
        }

        </style>

        <div class="brand">
            <h1>Landmark Intelligence</h1>
            <p>
              AI-Based Landmark Recognition for Inclusive Tourism
              · European Perspective · London Case Study
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Anchal Chauhan · MSc Dissertation · "
        "Birmingham Newman University"
    )


    # ========================================================
    # 5. LOAD EXPERIMENTAL RESULTS
    # ========================================================

    @st.cache_data(show_spinner=False)
    def cached_csv(path, timestamp):

        try:
            return pd.read_csv(path)

        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    def read_csv(path):

        if not path.is_file():
            return pd.DataFrame()

        return cached_csv(
            str(path),
            path.stat().st_mtime_ns
        )

    summary = read_csv(
        EVALUATION / "model_evaluation_summary.csv"
    )

    manifest = read_csv(
        TRAINING / "training_manifest.csv"
    )

    functional = read_csv(
        HYPOTHESES / "H3_software_functional_testing.csv"
    )

    config_path = (
        EVALUATION / "selected_deployment_model.json"
    )

    if not config_path.is_file():
        st.error("Deployment configuration not found.")
        st.stop()

    with open(
        config_path,
        encoding="utf-8-sig"
    ) as file:

        config = json.load(file)

    model_name = config["model"]

    threshold = float(
        config["rejection_threshold"]
    )

    checkpoint = Path(config["checkpoint_path"])

    if not checkpoint.is_absolute():
        checkpoint = PROJECT / checkpoint

    if not checkpoint.is_file():
        st.error(f"Model checkpoint missing: {checkpoint}")
        st.stop()

    if not 0 <= threshold <= 1:
        st.error("Invalid rejection threshold.")
        st.stop()

    samples = sorted([
        path for path in SAMPLES.glob("*")
        if path.suffix.lower()
        in {".jpg", ".jpeg", ".png", ".webp"}
    ])


    # ========================================================
    # 6. NAVIGATION
    # ========================================================

    with st.sidebar:

        st.title("Research Portal")

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Landmark Recognition",
                "Tourism Assistant",
                "Model Analytics",
                "Explainable AI",
                "Hypothesis Evaluation"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        st.subheader("Deployment Model")

        st.write(model_name)

        st.caption(
            f"CPU | {SIZE} × {SIZE} pixels"
        )

        st.metric(
            "Confidence threshold",
            f"{threshold:.2%}"
        )

        if threshold == 0:

            st.caption(
                "The recorded threshold is zero. "
                "No additional low-confidence "
                "rejection is applied."
            )

        st.caption(
            "Experimental results are loaded "
            "from the existing project reports."
        )


    # ========================================================
    # 7. ACADEMIC VISUALISATION STYLE
    # ========================================================

    NAVY = "#153448"
    TEAL = "#087E83"
    GOLD = "#D99B40"
    BLUE = "#487DA6"
    PURPLE = "#9B6DA9"

    COLORS = [
        TEAL,
        BLUE,
        GOLD,
        PURPLE,
        "#839EAE"
    ]

    plt.rcParams.update({

        "font.family": "DejaVu Sans",

        "font.size": 9,

        "axes.titlesize": 11,

        "axes.labelsize": 9,

        "axes.labelcolor": NAVY,

        "axes.titlecolor": NAVY,

        "xtick.color": NAVY,

        "ytick.color": NAVY,

        "axes.spines.top": False,

        "axes.spines.right": False,

        "axes.spines.left": False,

        "axes.spines.bottom": False,

        "figure.facecolor": "white",

        "axes.facecolor": "white"

    })


    def show_figure(fig, width=470):

        buffer = io.BytesIO()

        fig.savefig(
            buffer,
            format="png",
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.15,
            facecolor="white"
        )

        buffer.seek(0)

        st.image(
            buffer,
            width=width
        )

        plt.close(fig)


    def clean_label(value):

        value = re.sub(
            r"[^a-z0-9]+",
            "_",
            str(value).lower()
        ).strip("_")

        return {
            "st_paul_s_cathedral": "st_pauls_cathedral",
            "nonlandmark": "non_landmark",
            "non_landmarks": "non_landmark"
        }.get(value, value)


    def pretty(value):

        key = clean_label(value)

        if key in LANDMARKS:
            return LANDMARKS[key][0]

        return key.replace("_", " ").title()


    def percent(series):

        values = pd.to_numeric(
            series,
            errors="coerce"
        )

        valid = values.dropna()

        if (
            (valid < 0).any()
            or (valid > 1).any()
        ):

            raise ValueError(
                "Expected proportions between 0 and 1."
            )

        return values * 100


    # ========================================================
    # 8. COMPACT CHART FUNCTIONS
    # ========================================================

    def donut(series, title):

        series = series.dropna()

        series = series[series > 0]

        if series.empty:
            return

        fig, ax = plt.subplots(
            figsize=(4.8, 2.8)
        )

        total = series.sum()

        wedges, _ = ax.pie(
            series.values,
            colors=COLORS[:len(series)],
            startangle=90,
            wedgeprops={
                "width": 0.34,
                "edgecolor": "white"
            }
        )

        ax.text(
            0, 0.08,
            f"{int(total):,}",
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color=NAVY
        )

        ax.text(
            0, -0.15,
            "Images",
            ha="center",
            color=NAVY,
            fontsize=9
        )

        labels = [
            f"{str(name).replace('_', ' ')}: "
            f"{int(value):,} ({value / total:.1%})"
            for name, value in series.items()
        ]

        ax.legend(
            wedges,
            labels,
            loc="center left",
            bbox_to_anchor=(0.95, 0.5),
            fontsize=7.5,
            frameon=False
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        show_figure(fig)


    def horizontal_bar(
        series,
        title,
        xlabel,
        ylabel,
        percentage=False,
        decimals=0
    ):

        series = series.dropna().sort_values()

        if series.empty:
            st.info("No valid data available.")
            return

        fig, ax = plt.subplots(
            figsize=(4.8, 2.6)
        )

        y = np.arange(len(series))

        bars = ax.barh(
            y,
            series.values,
            color=[
                COLORS[i % len(COLORS)]
                for i in range(len(series))
            ],
            height=0.52
        )

        ax.set_yticks(y)

        ax.set_yticklabels(
            series.index.astype(str)
        )

        labels = [

            f"{value:.{decimals}f}%"
            if percentage
            else f"{value:,.{decimals}f}"

            for value in series.values
        ]

        ax.bar_label(
            bars,
            labels=labels,
            padding=4,
            fontsize=8
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.set_xlabel(xlabel)

        ax.set_ylabel(ylabel)

        if percentage:

            ax.set_xlim(0, 113)

            ax.set_xticks(
                [0, 25, 50, 75, 100]
            )

            ax.set_xticklabels([
                "0%", "25%", "50%",
                "75%", "100%"
            ])

        else:

            ax.margins(x=0.23)

        ax.grid(
            axis="x",
            alpha=0.16
        )

        ax.set_axisbelow(True)

        fig.tight_layout()

        show_figure(fig)


    def heatmap(
        frame,
        title,
        xlabel,
        ylabel
    ):

        values = frame.to_numpy(
            dtype=float
        )

        if not values.size:
            return

        fig, ax = plt.subplots(
            figsize=(5.0, 2.8)
        )

        cmap = plt.get_cmap(
            "YlGnBu"
        ).copy()

        cmap.set_bad("#E2E8EC")

        image = ax.imshow(
            values,
            cmap=cmap,
            aspect="auto",
            vmin=0,
            vmax=100
        )

        ax.set_xticks(
            np.arange(len(frame.columns))
        )

        ax.set_xticklabels(
            frame.columns.astype(str),
            rotation=20,
            ha="right",
            fontsize=8
        )

        ax.set_yticks(
            np.arange(len(frame))
        )

        ax.set_yticklabels(
            frame.index.astype(str),
            fontsize=8
        )

        for row in range(values.shape[0]):

            for col in range(values.shape[1]):

                value = values[row, col]

                label = (
                    "N/A"
                    if np.isnan(value)
                    else f"{value:.1f}%"
                )

                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=(
                        "white"
                        if value > 65
                        else NAVY
                    )
                )

        colorbar = fig.colorbar(
            image,
            ax=ax,
            fraction=0.045,
            pad=0.04
        )

        colorbar.set_label(
            "Percentage (%)"
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.set_xlabel(xlabel)

        ax.set_ylabel(ylabel)

        fig.tight_layout()

        show_figure(fig)


    def lollipop(
        series,
        title,
        xlabel,
        ylabel,
        decimals=2
    ):

        series = series.dropna()

        if series.empty:
            return

        fig, ax = plt.subplots(
            figsize=(4.8, 2.5)
        )

        positions = np.arange(
            len(series)
        )

        ax.hlines(
            positions,
            0,
            series.values,
            color="#91BBC1",
            linewidth=2.5
        )

        ax.scatter(
            series.values,
            positions,
            color=TEAL,
            s=85,
            edgecolor="white",
            linewidth=1.2
        )

        for y, value in zip(
            positions,
            series.values
        ):

            ax.annotate(
                f"{value:.{decimals}f}",
                (value, y),
                xytext=(
                    6 if value >= 0 else -6,
                    4
                ),
                textcoords="offset points",
                ha=(
                    "left"
                    if value >= 0
                    else "right"
                ),
                fontsize=8
            )

        ax.set_yticks(positions)

        ax.set_yticklabels(
            series.index.astype(str)
        )

        ax.set_xlabel(xlabel)

        ax.set_ylabel(ylabel)

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.axvline(
            0,
            color="#AAB9C0",
            linewidth=0.8
        )

        ax.margins(x=0.23)

        ax.grid(axis="x", alpha=0.15)

        fig.tight_layout()

        show_figure(fig)


    def lighting_line(frame):

        fig, ax = plt.subplots(
            figsize=(5.0, 3.0)
        )

        categories = list(frame.columns)

        def order(name):

            name = str(name).lower()

            if "low" in name:
                return 0

            if "moderate" in name or "normal" in name:
                return 1

            if "high" in name:
                return 2

            return 3

        categories = sorted(
            categories,
            key=order
        )

        frame = frame[categories]

        for index, (model, row) in enumerate(
            frame.iterrows()
        ):

            ax.plot(
                categories,
                row.values,
                marker="o",
                markersize=5,
                linewidth=1.8,
                color=COLORS[index % len(COLORS)],
                label=model
            )

        ax.set_xlabel(
            "Image brightness category"
        )

        ax.set_ylabel(
            "Classification accuracy (%)"
        )

        ax.set_ylim(0, 105)

        ax.set_yticks(
            [0, 25, 50, 75, 100]
        )

        ax.grid(
            axis="y",
            alpha=0.18
        )

        ax.set_title(
            "Accuracy under varying image brightness",
            fontweight="bold"
        )

        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.40),
            ncol=2,
            fontsize=8,
            frameon=False
        )

        fig.tight_layout()

        show_figure(fig)


    # ========================================================
    # 9. LANDMARK RECOGNITION FUNCTIONS
    # ========================================================

    @st.cache_resource
    def model_resource(path):

        return YOLO(path), threading.RLock()


    def prepare_image(image):

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        image = ImageOps.pad(
            image,
            (SIZE, SIZE),
            method=Image.Resampling.LANCZOS,
            color=(114, 114, 114)
        )

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=95
        )

        buffer.seek(0)

        with Image.open(buffer) as decoded:

            return decoded.convert("RGB").copy()


    def infer(image):

        model, lock = model_resource(
            str(checkpoint)
        )

        with lock:

            result = model.predict(
                source=image,
                imgsz=SIZE,
                device="cpu",
                verbose=False
            )[0]

            scores = (
                result.probs.data
                .detach()
                .cpu()
                .numpy()
            )

            transforms = model.predictor.transforms

        indices = np.argsort(scores)[::-1][:5]

        predictions = [

            {
                "index": int(i),
                "label": clean_label(result.names[int(i)]),
                "confidence": float(scores[i])
            }

            for i in indices
        ]

        top = predictions[0]

        rejected = (
            top["label"] == "non_landmark"
            or top["confidence"] < threshold
        )

        return predictions, rejected, transforms


    # ========================================================
    # 10. EXPLAINABLE AI FUNCTIONS
    # ========================================================

    def logits_of(network, tensor):

        result = network(tensor)

        if isinstance(result, (tuple, list)):

            return result[1]

        return result


    def normalise_map(tensor):

        tensor = tensor.detach().float()

        tensor = tensor.reshape(
            1, 1,
            tensor.shape[-2],
            tensor.shape[-1]
        )

        tensor = F.interpolate(
            tensor,
            size=(SIZE, SIZE),
            mode="bilinear",
            align_corners=False
        )

        array = np.nan_to_num(
            tensor.squeeze().cpu().numpy(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        if array.max() - array.min() < 1e-10:
            return np.zeros_like(array)

        return (
            (array - array.min())
            / (array.max() - array.min())
        )


    def explain(
        image,
        target,
        expected_confidence,
        transforms
    ):

        network = YOLO(
            str(checkpoint)
        ).model.float().cpu().eval()

        tensor = transforms(
            image
        ).unsqueeze(0).float().cpu()

        captured = {}

        def hook_function(module, inputs, output):

            captured["activation"] = output

        hook = network.model[-1].conv.register_forward_hook(
            hook_function
        )

        try:

            with torch.enable_grad():

                x = (
                    tensor.detach()
                    .clone()
                    .requires_grad_(True)
                )

                logits = logits_of(
                    network,
                    x
                )

                probabilities = torch.softmax(
                    logits.detach(),
                    dim=1
                )

                if (
                    int(probabilities.argmax().item())
                    != target
                    or abs(
                        float(probabilities[0, target])
                        - expected_confidence
                    ) > 0.02
                ):

                    raise RuntimeError(
                        "XAI and prediction outputs do not match."
                    )

                activation = captured["activation"]

                gradients = torch.autograd.grad(
                    logits[0, target],
                    activation
                )[0].detach()

                activation = activation.detach()

                weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                cam = torch.relu(
                    (activation * weights).sum(dim=1)
                )

                g2 = gradients.pow(2)

                g3 = gradients.pow(3)

                denominator = (
                    2 * g2
                    + activation.sum(
                        dim=(2, 3),
                        keepdim=True
                    ) * g3
                )

                valid = denominator.abs() > 1e-10

                safe = torch.where(
                    valid,
                    denominator,
                    torch.ones_like(denominator)
                )

                alpha = torch.where(
                    valid,
                    g2 / safe,
                    torch.zeros_like(denominator)
                )

                weights_pp = (
                    alpha * torch.relu(gradients)
                ).sum(
                    dim=(2, 3),
                    keepdim=True
                )

                cam_pp = torch.relu(
                    (
                        weights_pp * activation
                    ).sum(dim=1)
                )

        finally:

            hook.remove()

        baseline = torch.zeros_like(tensor)

        accumulated = torch.zeros_like(tensor)

        intervals = 24

        with torch.enable_grad():

            for step in range(intervals + 1):

                interpolated = (
                    baseline
                    + step / intervals
                    * (tensor - baseline)
                ).detach().requires_grad_(True)

                logits = logits_of(
                    network,
                    interpolated
                )

                gradient = torch.autograd.grad(
                    logits[0, target],
                    interpolated
                )[0]

                weight = (
                    0.5
                    if step in (0, intervals)
                    else 1.0
                )

                accumulated += (
                    gradient.detach() * weight
                )

        ig = (
            (tensor - baseline)
            * accumulated / intervals
        ).abs().sum(dim=1)

        return {

            "Grad-CAM": normalise_map(cam),

            "Grad-CAM++": normalise_map(cam_pp),

            "Integrated Gradients": normalise_map(ig)

        }


    def show_xai(image, maps):

        fig, axes = plt.subplots(
            1, 4,
            figsize=(8.4, 2.5)
        )

        axes[0].imshow(image)

        axes[0].set_title("Model input")

        axes[0].axis("off")

        for axis, (name, heatmap_data) in zip(
            axes[1:],
            maps.items()
        ):

            axis.imshow(image)

            overlay = axis.imshow(
                heatmap_data,
                cmap="inferno",
                alpha=0.52,
                vmin=0,
                vmax=1
            )

            axis.set_title(name)

            axis.axis("off")

        fig.colorbar(
            overlay,
            ax=list(axes[1:]),
            fraction=0.025,
            label="Normalised attribution"
        )

        show_figure(
            fig,
            width=780
        )

        st.caption(
            "Attribution scale: 0–1, independently normalised "
            "for each map. Brighter regions indicate stronger "
            "relative attribution, not prediction probability."
        )


    # ========================================================
    # 11. TOURISM INFORMATION
    # ========================================================

    def information(key):

        if key not in LANDMARKS:

            st.info(
                "Detailed visitor information is available "
                "for the ten London landmark classes."
            )

            return

        name, location, history, access, travel, url = (
            LANDMARKS[key]
        )

        with st.container(border=True):

            st.subheader(name)

            st.caption(location)

            st.write(history)

            st.markdown("**Accessibility guidance**")

            st.write(access)

            st.write(
                "**Nearby transport:** " + travel
            )

            st.markdown(
                f"[Official visitor website]({url})"
            )


    # ========================================================
    # 12. RESEARCH OVERVIEW
    # ========================================================

    if page == "Overview":

        st.header("Research Overview")

        model_count = (
            summary["model"].nunique()
            if "model" in summary.columns
            else 0
        )

        passed = (
            functional["status"]
            .astype(str)
            .str.upper()
            .str.strip()
            .eq("PASS")
            .sum()
            if "status" in functional.columns
            else 0
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "Dataset images",
            f"{len(manifest):,}"
        )

        b.metric(
            "Models evaluated",
            model_count
        )

        c.metric(
            "XAI techniques",
            3
        )

        d.metric(
            "Original app tests",
            f"{passed}/{len(functional)}"
        )

        st.markdown("### Experimental Dataset")

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                if "dataset" in manifest.columns:

                    counts = (
                        manifest["dataset"].value_counts()
                    )

                    donut(
                        counts,
                        "Composition of the final dataset"
                    )

                    st.caption(
                        "Segments represent shares of the "
                        "model-ready image collection. "
                        "The legend includes exact image "
                        "counts and percentages."
                    )

        with right:

            with st.container(border=True):

                if "model_split" in manifest.columns:

                    splits = (
                        manifest["model_split"]
                        .value_counts()
                    )

                    horizontal_bar(
                        splits,
                        "Experimental split distribution",
                        "Number of images",
                        "Dataset split"
                    )

                    st.caption(
                        "Training, validation and held-out "
                        "evaluation image counts."
                    )

        st.markdown("### Landmark Research Samples")

        preferred = [

            path for path in samples

            if any(
                name in path.name
                for name in [
                    "tower_bridge",
                    "casa_mila",
                    "colosseum"
                ]
            )

        ]

        if preferred:

            columns = st.columns(
                len(preferred[:3])
            )

            for column, image_path in zip(
                columns,
                preferred[:3]
            ):

                with column:

                    with Image.open(image_path) as image:

                        thumbnail = ImageOps.fit(
                            image.convert("RGB"),
                            (420, 245),
                            method=Image.Resampling.LANCZOS
                        )

                    st.image(
                        thumbnail,
                        caption=pretty(
                            image_path.stem.split("_", 2)[-1]
                        )
                    )

        st.markdown("### Research scope")

        st.write(
            "Comparison of YOLO11, YOLOv8, ResNet50 and "
            "Vision Transformer for European landmark "
            "recognition, prediction failure analysis, "
            "Explainable AI and London tourism information."
        )


    # ========================================================
    # 13. LANDMARK RECOGNITION
    # ========================================================

    elif page == "Landmark Recognition":

        st.header("Landmark Recognition")

        st.caption(
            "Identify a landmark, inspect class probabilities "
            "and explain the model's prediction."
        )

        input_column, preview_column = st.columns(
            [1.1, 1]
        )

        source = None

        with input_column:

            with st.container(border=True):

                mode = st.radio(
                    "Image source",
                    [
                        "Upload photograph",
                        "Use research sample"
                    ],
                    horizontal=True
                )

                if mode == "Upload photograph":

                    source = st.file_uploader(
                        "Choose an image",
                        type=[
                            "jpg",
                            "jpeg",
                            "png",
                            "webp"
                        ]
                    )

                elif samples:

                    source = st.selectbox(
                        "Held-out evaluation sample",
                        samples,
                        format_func=lambda p: p.name
                    )

                else:

                    st.info(
                        "No prepared sample images found."
                    )

                st.caption(
                    "The model receives a 224 × 224 pixel "
                    "aspect-ratio-preserved input."
                )

        with preview_column:

            if source is None and samples:

                example = next(
                    (
                        path for path in samples
                        if "tower_bridge" in path.name
                    ),
                    samples[0]
                )

                with Image.open(example) as image:

                    thumbnail = ImageOps.fit(
                        image.convert("RGB"),
                        (500, 280)
                    )

                st.image(
                    thumbnail,
                    width=400,
                    caption="Example held-out research photograph"
                )

        if source is not None:

            try:

                with Image.open(source) as opened:

                    original = ImageOps.exif_transpose(
                        opened
                    ).convert("RGB").copy()

                prepared = prepare_image(original)

                with st.spinner("Recognising landmark..."):

                    predictions, rejected, transforms = (
                        infer(prepared)
                    )

                first = predictions[0]

                left, right = st.columns(2)

                with left:

                    with st.container(border=True):

                        st.image(
                            original,
                            width=330,
                            caption="Analysed photograph"
                        )

                with right:

                    with st.container(border=True):

                        if rejected:

                            st.warning(
                                "No recognised landmark accepted"
                            )

                        else:

                            st.success(
                                pretty(first["label"])
                            )

                        st.metric(
                            "Top prediction confidence",
                            f"{first['confidence']:.2%}"
                        )

                        st.caption(
                            "Raw prediction: "
                            + pretty(first["label"])
                        )

                        chart = pd.Series(

                            [
                                item["confidence"] * 100
                                for item in predictions
                            ],

                            index=[
                                pretty(item["label"])
                                for item in predictions
                            ]

                        )

                        horizontal_bar(
                            chart,
                            "Top five class probabilities",
                            "Prediction confidence (%)",
                            "Predicted class",
                            percentage=True,
                            decimals=1
                        )

                st.caption(
                    "Prediction confidence is a model score "
                    "for an individual image, not overall "
                    "classification accuracy."
                )

                if not rejected:

                    information(first["label"])

                if st.button(
                    "Generate visual explanations",
                    type="primary"
                ):

                    with st.spinner(
                        "Calculating three XAI methods..."
                    ):

                        maps = explain(
                            prepared,
                            first["index"],
                            first["confidence"],
                            transforms
                        )

                    show_xai(
                        prepared,
                        maps
                    )

            except Exception as error:

                st.error(
                    f"Processing error: {error}"
                )


    # ========================================================
    # 14. TOURISM ASSISTANT
    # ========================================================

    elif page == "Tourism Assistant":

        st.header("London Tourism Assistant")

        left, right = st.columns(
            [1, 1.5]
        )

        with left:

            selected = st.selectbox(
                "Choose a landmark",
                [""] + list(LANDMARKS),
                format_func=lambda key: (
                    LANDMARKS[key][0]
                    if key
                    else "Select landmark"
                )
            )

            if selected:

                information(selected)

            st.caption(
                "Verify current accessibility and travel "
                "arrangements with the official attraction."
            )

        with right:

            with st.container(border=True):

                st.markdown("### Visitor questions")

                if "messages" not in st.session_state:

                    st.session_state.messages = []

                if st.button("Clear conversation"):

                    st.session_state.messages = []

                for message in st.session_state.messages:

                    with st.chat_message(message["role"]):

                        st.markdown(message["content"])

                with st.form(
                    "question_form",
                    clear_on_submit=True
                ):

                    question = st.text_input(
                        "Ask about history, access or transport",
                        placeholder=(
                            "Is Tower Bridge wheelchair accessible?"
                        )
                    )

                    submitted = st.form_submit_button(
                        "Send",
                        type="primary"
                    )

                if submitted and question.strip():

                    lower = question.lower()

                    matches = [

                        key

                        for key, data in LANDMARKS.items()

                        if data[0].lower() in lower

                        or key.replace("_", " ") in lower

                    ]

                    if len(matches) > 1:

                        response = (
                            "Please ask about one landmark at a time."
                        )

                    else:

                        key = (
                            matches[0]
                            if matches
                            else selected
                        )

                        if key not in LANDMARKS:

                            response = (
                                "Please name or select a "
                                "supported London landmark."
                            )

                        else:

                            name, loc, history, access, travel, url = (
                                LANDMARKS[key]
                            )

                            response = f"**{name}**\n\n"

                            if any(
                                word in lower
                                for word in [
                                    "wheelchair", "accessible",
                                    "accessibility", "mobility",
                                    "disabled", "step-free",
                                    "sensory", "lift"
                                ]
                            ):

                                response += access

                            elif any(
                                word in lower
                                for word in [
                                    "transport", "travel",
                                    "station", "train", "bus"
                                ]
                            ):

                                response += (
                                    "Nearby stations: "
                                    + travel
                                    + ". Check step-free routes "
                                    "with Transport for London."
                                )

                            elif any(
                                word in lower
                                for word in [
                                    "hours", "opening",
                                    "price", "tickets",
                                    "booking"
                                ]
                            ):

                                response += (
                                    "Please consult the official "
                                    "website for current opening "
                                    "times and ticket information."
                                )

                            else:

                                response += (
                                    f"{history}\n\nLocation: {loc}"
                                )

                            response += (
                                f"\n\n[Official website]({url})"
                                "\n\nVerify current arrangements "
                                "before travelling."
                            )

                    st.session_state.messages.extend([

                        {
                            "role": "user",
                            "content": question
                        },

                        {
                            "role": "assistant",
                            "content": response
                        }

                    ])

                    st.rerun()

        st.caption(
            "Offline, knowledge-based conversational assistant. "
            "Live visitor information is not retrieved."
        )


    # ========================================================
    # 15. MODEL ANALYTICS
    # ========================================================

    elif page == "Model Analytics":

        st.header("Model Analytics")

        if summary.empty:

            st.warning(
                "Model evaluation report not available."
            )

            st.stop()

        section = st.selectbox(
            "Research analysis",
            [
                "Classification Performance",
                "Lighting Conditions",
                "Dataset Comparison",
                "Non-Landmark Rejection",
                "Inference Efficiency",
                "Classification Failures"
            ]
        )

        metrics = summary.set_index("model")


        # ----------------------------------------------------
        # A. CLASSIFICATION PERFORMANCE - HEATMAP + BAR
        # ----------------------------------------------------

        if section == "Classification Performance":

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    columns = [
                        "accuracy",
                        "macro_precision",
                        "macro_recall",
                        "macro_f1"
                    ]

                    chart = metrics[columns].apply(
                        percent
                    )

                    chart.columns = [
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1-score"
                    ]

                    heatmap(
                        chart,
                        "Classification performance heatmap",
                        "Evaluation metric",
                        "Deep learning model"
                    )

            with right:

                with st.container(border=True):

                    horizontal_bar(
                        percent(metrics["macro_f1"]),
                        "Macro F1-score comparison",
                        "Macro F1-score (%)",
                        "Deep learning model",
                        percentage=True,
                        decimals=2
                    )

            st.dataframe(
                chart.round(2)
            )

            with st.expander(
                "How to interpret these results",
                expanded=True
            ):

                st.markdown(
                    """
                    - **Accuracy:** percentage of correct
                      predictions on the held-out test set.
                    - **Macro precision:** equal-weighted
                      average of class precision.
                    - **Macro recall:** equal-weighted
                      average of class recall.
                    - **Macro F1:** equal-weighted average
                      of class-level F1-scores.

                    Higher scores are preferable. The model
                    comparison also reflects differences in
                    training strategy.
                    """
                )

            if "test_images" in summary.columns:

                st.dataframe(
                    summary[
                        ["model", "test_images"]
                    ],
                    hide_index=True
                )


        # ----------------------------------------------------
        # B. LIGHTING ANALYSIS - LINE GRAPH
        # ----------------------------------------------------

        elif section == "Lighting Conditions":

            lighting = read_csv(
                HYPOTHESES
                / "H4A_lighting_performance.csv"
            )

            if not lighting.empty:

                chart = lighting.pivot(
                    index="model",
                    columns="lighting_category",
                    values="accuracy"
                ).apply(percent)

                left, right = st.columns(2)

                with left:

                    with st.container(border=True):

                        lighting_line(chart)

                with right:

                    with st.container(border=True):

                        st.subheader(
                            "RQ1 / H4A"
                        )

                        st.write(
                            "Examines how recognition accuracy "
                            "varies across image brightness "
                            "categories."
                        )

                        st.markdown(
                            """
                            **Brightness scale: 0–255**

                            - Low: below 80
                            - Moderate: 80 to below 160
                            - High: 160 or above
                            """
                        )

                        st.caption(
                            "Connecting lines guide comparison "
                            "across ordered groups. They do not "
                            "represent continuous observations."
                        )

                table = lighting.copy()

                table["Accuracy (%)"] = percent(
                    table["accuracy"]
                ).round(2)

                st.dataframe(
                    table[
                        [
                            "model",
                            "lighting_category",
                            "test_images",
                            "correct_predictions",
                            "Accuracy (%)"
                        ]
                    ],
                    hide_index=True
                )

                st.info(
                    "Image brightness is a lighting proxy, "
                    "not a verified day/night label."
                )


        # ----------------------------------------------------
        # C. DATASET COMPARISON - HEATMAP
        # ----------------------------------------------------

        elif section == "Dataset Comparison":

            data = read_csv(
                HYPOTHESES
                / "H5_dataset_performance.csv"
            )

            if not data.empty:

                chart = data.pivot(
                    index="model",
                    columns="dataset",
                    values="accuracy"
                ).apply(percent)

                chart.columns = [

                    str(column).replace("_", " ")

                    for column in chart.columns

                ]

                left, right = st.columns(2)

                with left:

                    with st.container(border=True):

                        heatmap(
                            chart,
                            "Accuracy by dataset",
                            "Held-out test dataset",
                            "Deep learning model"
                        )

                with right:

                    with st.container(border=True):

                        st.subheader("H5 — Generalisation")

                        st.write(
                            "The analysis compares recorded "
                            "classification performance "
                            "across the dataset subsets."
                        )

                        st.caption(
                            "This is not an independent "
                            "cross-dataset transfer experiment."
                        )

                data["Accuracy (%)"] = percent(
                    data["accuracy"]
                ).round(2)

                st.dataframe(
                    data[
                        [
                            "model",
                            "dataset",
                            "test_images",
                            "Accuracy (%)"
                        ]
                    ],
                    hide_index=True
                )


        # ----------------------------------------------------
        # D. REJECTION - COMPACT COMPARATIVE HEATMAPS
        # ----------------------------------------------------

        elif section == "Non-Landmark Rejection":

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    columns = [
                        "known_negative_rejection_rate",
                        "unseen_negative_rejection_rate"
                    ]

                    chart = metrics[columns].apply(
                        percent
                    )

                    chart.columns = [
                        "Known negatives",
                        "Unseen negatives"
                    ]

                    heatmap(
                        chart,
                        "Correct non-landmark rejection",
                        "Negative image group",
                        "Model"
                    )

            with right:

                with st.container(border=True):

                    columns = [
                        "known_negative_false_positive_rate",
                        "unseen_false_positive_rate",
                        "landmark_false_rejection_rate"
                    ]

                    errors = metrics[columns].apply(
                        percent
                    )

                    errors.columns = [
                        "Known false accept",
                        "Unseen false accept",
                        "Landmark false reject"
                    ]

                    heatmap(
                        errors,
                        "Incorrect acceptance and rejection",
                        "Error category",
                        "Model"
                    )

            st.markdown(
                """
                **Interpretation**

                - High negative rejection rates are desirable.
                - Low false acceptance rates are desirable.
                - Low genuine landmark rejection rates are desirable.

                Rejection must be balanced against the ability
                to correctly recognise genuine landmarks.
                """
            )

            if threshold == 0:

                st.info(
                    "The deployed model's recorded threshold "
                    "is zero. Its rejection decision is based "
                    "on the predicted non-landmark class, "
                    "without additional low-confidence rejection."
                )


        # ----------------------------------------------------
        # E. COMPUTATIONAL EFFICIENCY - LOLLIPOP CHART
        # ----------------------------------------------------

        elif section == "Inference Efficiency":

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    lollipop(
                        metrics["average_inference_ms"],
                        "Recorded inference efficiency",
                        "Average milliseconds per image",
                        "Deep learning model"
                    )

            with right:

                with st.container(border=True):

                    st.subheader(
                        "Computational interpretation"
                    )

                    st.write(
                        "The values measure average inference "
                        "time per image, in milliseconds."
                    )

                    st.info(
                        "Lower values indicate faster measured "
                        "inference under the experimental setup."
                    )

                    st.caption(
                        "Batch-derived timings are not equivalent "
                        "to end-to-end single-image Streamlit "
                        "response time."
                    )


        # ----------------------------------------------------
        # F. CLASSIFICATION FAILURES - HORIZONTAL BAR
        # ----------------------------------------------------

        elif section == "Classification Failures":

            errors = read_csv(
                HYPOTHESES
                / "H4D_top_confusions.csv"
            )

            if not errors.empty:

                chosen = st.selectbox(
                    "Model",
                    sorted(errors["model"].unique())
                )

                errors = errors[
                    errors["model"] == chosen
                ].copy()

                errors["pair"] = (

                    errors["actual_label"].map(pretty)

                    + " → "

                    + errors["predicted_label"].map(pretty)

                )

                left, right = st.columns(2)

                with left:

                    with st.container(border=True):

                        horizontal_bar(
                            errors.set_index("pair")[
                                "error_count"
                            ],
                            "Most frequent classification confusions",
                            "Incorrect predictions (count)",
                            "Actual → predicted class"
                        )

                with right:

                    with st.container(border=True):

                        st.subheader("RQ4 / H4D")

                        st.write(
                            "Identifies recurring confusion "
                            "patterns between actual and "
                            "predicted landmark classes."
                        )

                        st.caption(
                            "These are raw error counts, "
                            "not percentages or error rates."
                        )

                        st.warning(
                            "Frequent confusion does not "
                            "prove visual similarity caused "
                            "the error."
                        )

            with st.expander(
                "View original confusion matrices"
            ):

                matrices = sorted(
                    EVALUATION.glob(
                        "*confusion_matrix.png"
                    )
                )

                if matrices:

                    matrix = st.selectbox(
                        "Choose matrix",
                        matrices,
                        format_func=lambda p: p.stem
                    )

                    st.image(
                        str(matrix),
                        width=650
                    )

                    st.caption(
                        "Refer to the saved axis labels "
                        "and colour scale for matrix units."
                    )


    # ========================================================
    # 16. EXPLAINABLE AI GALLERY AND EVIDENCE
    # ========================================================

    elif page == "Explainable AI":

        st.header("Explainable AI")

        xai_results = read_csv(
            XAI / "xai_method_comparison.csv"
        )

        if not xai_results.empty:

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    lollipop(
                        xai_results.set_index(
                            "xai_method"
                        )["mean_logit_drop"],
                        "Deletion-based XAI comparison",
                        "Mean target logit drop (unitless)",
                        "Explanation method",
                        decimals=3
                    )

            with right:

                with st.container(border=True):

                    st.subheader("RQ2 / H2")

                    st.write(
                        "The deletion test measures the "
                        "change in the target classification "
                        "score after attributed regions "
                        "are masked."
                    )

                    st.caption(
                        "A positive logit drop means the "
                        "target score decreased. Values "
                        "are not percentages."
                    )

                    st.warning(
                        "Only five images were evaluated. "
                        "The results do not establish a "
                        "universally superior XAI method."
                    )

            st.dataframe(
                xai_results,
                hide_index=True
            )

        st.markdown("### Explanation Gallery")

        gallery = sorted(
            XAI.glob("*_xai.png")
        )

        if gallery:

            selected = st.selectbox(
                "Select research example",
                gallery,
                format_func=lambda p: p.stem
            )

            st.image(
                str(selected),
                width=780
            )

            report = read_csv(
                XAI / "xai_explanation_report.csv"
            )

            if (
                not report.empty
                and "audit_id" in report.columns
            ):

                audit_id = selected.stem.replace(
                    "_xai",
                    ""
                )

                st.dataframe(
                    report[
                        report["audit_id"].astype(str)
                        == audit_id
                    ],
                    hide_index=True
                )

        with st.expander(
            "Method definitions and limitations"
        ):

            st.markdown(
                """
                **Grad-CAM:** Gradient-weighted activation
                mapping for visual localisation.

                **Grad-CAM++:** Spatially weighted gradient
                approximation used to generate attribution
                maps.

                **Integrated Gradients:** Attribution
                calculated along the path between a
                zero-tensor baseline and the input image.

                Attribution maps are interpretative evidence,
                not proof of a causal mechanism.
                """
            )


    # ========================================================
    # 17. HYPOTHESIS AND STATISTICAL ANALYSIS
    # ========================================================

    elif page == "Hypothesis Evaluation":

        st.header("Hypothesis Evaluation")

        framework = read_csv(
            HYPOTHESES
            / "hypothesis_evaluation_framework.csv"
        )

        if not framework.empty:

            st.dataframe(
                framework,
                hide_index=True
            )

        st.markdown(
            "### H1 — Paired Statistical Comparison"
        )

        paired = read_csv(
            HYPOTHESES
            / "H1_paired_model_comparison.csv"
        )

        if not paired.empty:

            st.dataframe(
                paired,
                hide_index=True
            )

            st.caption(
                "McNemar comparisons assess paired "
                "classification correctness. Holm adjustment "
                "addresses multiple model comparisons. "
                "An adjusted p-value below 0.05 is considered "
                "statistically significant under the test "
                "assumptions."
            )

        st.markdown(
            "### H4B — Dataset Quality"
        )

        quality = read_csv(
            HYPOTHESES
            / "H4B_dataset_quality.csv"
        )

        if not quality.empty:

            st.dataframe(
                quality,
                hide_index=True
            )

            st.caption(
                "Recorded dataset counts document cleaning, "
                "but do not establish a causal improvement "
                "without a controlled baseline experiment."
            )

        st.markdown(
            "### H4C — Class Imbalance"
        )

        imbalance = read_csv(
            HYPOTHESES
            / "H4C_class_imbalance.csv"
        )

        correlation = read_csv(
            HYPOTHESES
            / "H4C_class_imbalance_correlation.csv"
        )

        if not imbalance.empty:

            selected_model = st.selectbox(
                "Model for class imbalance analysis",
                sorted(imbalance["model"].unique())
            )

            data = imbalance[
                imbalance["model"] == selected_model
            ].dropna(
                subset=[
                    "training_images",
                    "class_accuracy"
                ]
            )

            left, right = st.columns(2)

            with left:

                with st.container(border=True):

                    fig, ax = plt.subplots(
                        figsize=(4.8, 3)
                    )

                    ax.scatter(
                        data["training_images"],
                        percent(data["class_accuracy"]),
                        color=TEAL,
                        alpha=0.75,
                        edgecolor="white",
                        s=42
                    )

                    ax.set_xlabel(
                        "Number of training images per class"
                    )

                    ax.set_ylabel(
                        "Class-level accuracy (%)"
                    )

                    ax.set_title(
                        "Training frequency versus class accuracy",
                        fontweight="bold"
                    )

                    ax.set_ylim(0, 105)

                    ax.grid(alpha=0.15)

                    fig.tight_layout()

                    show_figure(fig)

            with right:

                with st.container(border=True):

                    st.write(
                        "Each point represents one evaluated "
                        "class. The x-axis reports training "
                        "image counts. The y-axis reports "
                        "class-level accuracy in percentage."
                    )

                    st.caption(
                        "A positive association may indicate "
                        "that more frequently represented "
                        "classes tend to perform better, "
                        "but does not establish causation."
                    )

            if not correlation.empty:

                st.dataframe(
                    correlation,
                    hide_index=True
                )

                st.caption(
                    "Spearman correlation is a unitless "
                    "coefficient between -1 and +1."
                )

        st.markdown(
            "### H3 — Software Functional Testing"
        )

        if not functional.empty:

            passed = (
                functional["status"]
                .astype(str)
                .str.upper()
                .str.strip()
                .eq("PASS")
                .sum()
            )

            a, b = st.columns(2)

            a.metric(
                "Original prototype tests passed",
                f"{passed}/{len(functional)}"
            )

            b.metric(
                "Recorded test pass rate",
                f"{passed / len(functional):.1%}"
            )

            st.dataframe(
                functional,
                hide_index=True
            )

            st.caption(
                "These are the recorded tests for the "
                "original software prototype. Functional "
                "testing is distinct from recognition accuracy."
            )


    # ========================================================
    # 18. FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "Landmark Intelligence | Anchal Chauhan | "
        "Birmingham Newman University"
    )


# ============================================================
# 19. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if os.environ.get(
        "LANDMARK_INTELLIGENCE_RUNNING"
    ) == "1":

        app()

    else:

        launch()