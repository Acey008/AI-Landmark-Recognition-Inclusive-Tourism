# -*- coding: utf-8 -*-

# STEP 9 - LANDMARK RECOGNITION AND ACCESSIBLE TOURISM APPLICATION
# AI-Based Landmark Recognition for Inclusive Tourism
# A European Perspective with a London Case Study
# Anchal Chauhan
# Birmingham Newman University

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

PROCESSED = PROJECT / "processed_data"

EVALUATION = PROCESSED / "model_evaluation"

XAI_DIRECTORY = PROCESSED / "explainable_ai"

ML_PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local"
    r"\landmark_ml_env\Scripts\python.exe"
)

SPYDER_PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local"
    r"\spyder-6\envs\spyder-runtime\python.exe"
)

IMAGE_SIZE = 224

APP_PORT = 8501


# ============================================================
# 2. LAUNCH STREAMLIT USING MACHINE LEARNING ENVIRONMENT
# ============================================================

def clean_environment():

    env = os.environ.copy()

    for key in list(env):

        if key.upper().startswith(
            ("CONDA", "PYTHON", "QT_")
        ):

            env.pop(key, None)

    env.pop("VIRTUAL_ENV", None)
    env.pop("MPLBACKEND", None)

    windows = Path(
        os.environ.get("SystemRoot", r"C:\Windows")
    )

    env["PATH"] = os.pathsep.join([
        str(ML_PYTHON.parent),
        str(windows / "System32"),
        str(windows)
    ])

    env["PYTHONUNBUFFERED"] = "1"

    return env


def launch():

    print("=" * 70)
    print("STEP 9 - LANDMARK TOURISM APPLICATION")
    print("=" * 70)

    if not ML_PYTHON.is_file():

        raise FileNotFoundError(
            f"Machine learning Python not found:\n{ML_PYTHON}"
        )

    env = clean_environment()

    check = subprocess.run(
        [
            str(ML_PYTHON),
            "-c",
            "import importlib.util; "
            "raise SystemExit(0 if "
            "importlib.util.find_spec('streamlit') else 1)"
        ],
        env=env
    )

    if check.returncode != 0:

        print("Installing Streamlit...")

        installer = (
            SPYDER_PYTHON
            if SPYDER_PYTHON.is_file()
            else Path(sys.executable)
        )

        subprocess.run(
            [
                str(installer),
                "-m",
                "uv",
                "pip",
                "install",
                "--python",
                str(ML_PYTHON),
                "streamlit"
            ],
            check=True
        )

    subprocess.run(
        [
            str(ML_PYTHON),
            "-c",
            "import torch; import ultralytics; "
            "import streamlit; import pandas; "
            "import matplotlib; "
            "print('Application dependencies verified.')"
        ],
        env=env,
        check=True
    )

    env["LANDMARK_STREAMLIT_RUNNING"] = "1"

    print("\nStarting application...")
    print(f"Open: http://localhost:{APP_PORT}")
    print("Keep this console running.\n")

    command = [
        str(ML_PYTHON),
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(APP_PORT),
        "--server.headless",
        "false",
        "--browser.gatherUsageStats",
        "false"
    ]

    process = subprocess.Popen(
        command,
        cwd=str(PROJECT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    try:

        for line in process.stdout:

            print(line, end="", flush=True)

        process.wait()

    except KeyboardInterrupt:

        process.terminate()

        print("\nApplication stopped.")


# ============================================================
# 3. LONDON TOURISM KNOWLEDGE BASE
# ============================================================

LANDMARKS = {

    "big_ben": {
        "name": "Big Ben",
        "aliases": [
            "big ben", "elizabeth tower"
        ],
        "location": "Westminster",
        "description": (
            "Big Ben is the Great Bell within the Elizabeth "
            "Tower at the Palace of Westminster. It is one of "
            "London's best-known architectural landmarks."
        ),
        "accessibility": (
            "Viewing the Elizabeth Tower from public areas "
            "around Westminster may be an alternative to "
            "climbing the tower. Check tour-specific mobility "
            "requirements before booking."
        ),
        "transport": "Westminster Underground station.",
        "website": "https://www.parliament.uk/visiting/"
    },

    "british_museum": {
        "name": "British Museum",
        "aliases": ["british museum"],
        "location": "Bloomsbury",
        "description": (
            "The British Museum houses collections covering "
            "human history, art and culture from around "
            "the world."
        ),
        "accessibility": (
            "Consult the museum's accessibility guide for "
            "step-free entrances, accessible toilets, lifts, "
            "wheelchair arrangements and sensory support."
        ),
        "transport": (
            "Tottenham Court Road and Holborn stations."
        ),
        "website": "https://www.britishmuseum.org/"
    },

    "buckingham_palace": {
        "name": "Buckingham Palace",
        "aliases": ["buckingham palace"],
        "location": "Westminster",
        "description": (
            "Buckingham Palace is the official London "
            "residence of the British monarch and an "
            "important ceremonial location."
        ),
        "accessibility": (
            "Check Royal Collection Trust information "
            "for accessible visitor routes and assistance "
            "for the particular exhibition or tour."
        ),
        "transport": (
            "Victoria and Green Park stations."
        ),
        "website": "https://www.rct.uk/"
    },

    "london_eye": {
        "name": "London Eye",
        "aliases": ["london eye", "millennium wheel"],
        "location": "South Bank",
        "description": (
            "The London Eye is an observation wheel "
            "on the southern bank of the River Thames."
        ),
        "accessibility": (
            "Check wheelchair boarding arrangements, "
            "mobility equipment restrictions and companion "
            "ticket requirements before visiting."
        ),
        "transport": "Waterloo station.",
        "website": "https://www.londoneye.com/"
    },

    "natural_history_museum": {
        "name": "Natural History Museum",
        "aliases": ["natural history museum"],
        "location": "South Kensington",
        "description": (
            "The Natural History Museum contains scientific "
            "collections relating to zoology, geology, "
            "palaeontology and the natural world."
        ),
        "accessibility": (
            "Consult the visitor accessibility guide for "
            "accessible entrances, lifts, wheelchair "
            "arrangements and quiet-space information."
        ),
        "transport": "South Kensington station.",
        "website": "https://www.nhm.ac.uk/"
    },

    "st_pauls_cathedral": {
        "name": "St Paul's Cathedral",
        "aliases": [
            "st pauls cathedral",
            "st paul's cathedral",
            "saint pauls cathedral",
            "st paul"
        ],
        "location": "City of London",
        "description": (
            "St Paul's Cathedral is a historic cathedral "
            "designed by Sir Christopher Wren and is "
            "recognised for its distinctive dome."
        ),
        "accessibility": (
            "Check accessible entrances and floor-level "
            "visitor routes. Some upper galleries may "
            "require climbing stairs."
        ),
        "transport": "St Paul's Underground station.",
        "website": "https://www.stpauls.co.uk/"
    },

    "the_shard": {
        "name": "The Shard",
        "aliases": ["the shard", "shard"],
        "location": "London Bridge",
        "description": (
            "The Shard is a modern skyscraper designed "
            "by Renzo Piano, with a public viewing attraction."
        ),
        "accessibility": (
            "Confirm lift access, mobility assistance "
            "and accessible visitor facilities with the "
            "viewing attraction."
        ),
        "transport": "London Bridge station.",
        "website": "https://www.theviewfromtheshard.com/"
    },

    "tower_bridge": {
        "name": "Tower Bridge",
        "aliases": ["tower bridge"],
        "location": "River Thames",
        "description": (
            "Tower Bridge is a historic bascule and "
            "suspension bridge opened in 1894."
        ),
        "accessibility": (
            "Consult the attraction's access guide for "
            "lift availability, accessible routes and "
            "visitor assistance."
        ),
        "transport": (
            "Tower Hill and London Bridge stations."
        ),
        "website": "https://www.towerbridge.org.uk/"
    },

    "tower_of_london": {
        "name": "Tower of London",
        "aliases": ["tower of london"],
        "location": "Tower Hill",
        "description": (
            "The Tower of London is a historic fortress "
            "and palace that houses the Crown Jewels."
        ),
        "accessibility": (
            "Historic surfaces, cobblestones and stairs "
            "may restrict access to certain areas. "
            "Check accessible routes before visiting."
        ),
        "transport": "Tower Hill Underground station.",
        "website": (
            "https://www.hrp.org.uk/tower-of-london/"
        )
    },

    "westminster_abbey": {
        "name": "Westminster Abbey",
        "aliases": ["westminster abbey"],
        "location": "Westminster",
        "description": (
            "Westminster Abbey is a historic Gothic church "
            "associated with royal coronations and "
            "national ceremonies."
        ),
        "accessibility": (
            "Check the official access guide for "
            "wheelchair entrances, accessible facilities "
            "and assistance."
        ),
        "transport": "Westminster station.",
        "website": "https://www.westminster-abbey.org/"
    }
}


# ============================================================
# 4. MAIN APPLICATION
# ============================================================

def app():

    import re
    import io
    import json
    import threading

    import numpy as np
    import pandas as pd

    from PIL import Image, ImageOps

    import matplotlib.pyplot as plt

    import torch
    import torch.nn.functional as F

    from ultralytics import YOLO

    import streamlit as st


    # ========================================================
    # 5. PAGE CONFIGURATION
    # ========================================================

    st.set_page_config(
        page_title="AI Landmark Recognition",
        page_icon="🗺️",
        layout="wide"
    )

    st.title("AI Landmark Recognition")

    st.markdown(
        "**Accessible Tourism: A European Perspective "
        "with a London Case Study**"
    )

    st.caption(
        "MSc Dissertation Project | "
        "Birmingham Newman University"
    )


    # ========================================================
    # 6. SUPPORT FUNCTIONS
    # ========================================================

    def normalise_label(value):

        label = re.sub(
            r"[^a-z0-9]+",
            "_",
            str(value).lower()
        ).strip("_")

        aliases = {
            "st_paul_s_cathedral": "st_pauls_cathedral",
            "saint_pauls_cathedral": "st_pauls_cathedral",
            "nonlandmark": "non_landmark",
            "non_landmarks": "non_landmark",
            "negative": "non_landmark"
        }

        return aliases.get(label, label)


    def display_label(value):

        key = normalise_label(value)

        if key in LANDMARKS:

            return LANDMARKS[key]["name"]

        if key == "non_landmark":

            return "Non-landmark"

        return key.replace("_", " ").title()


    def read_csv(path):

        if not path.is_file():

            return pd.DataFrame()

        try:

            return pd.read_csv(path)

        except pd.errors.EmptyDataError:

            return pd.DataFrame()


    def prepare_image(image):

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        image = ImageOps.pad(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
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


    # ========================================================
    # 7. LOAD SELECTED DEPLOYMENT MODEL
    # ========================================================

    selection_file = (
        EVALUATION / "selected_deployment_model.json"
    )

    if not selection_file.is_file():

        st.error(
            f"Deployment model configuration not found:\n"
            f"{selection_file}"
        )

        st.stop()

    try:

        with open(
            selection_file,
            "r",
            encoding="utf-8-sig"
        ) as file:

            selection = json.load(file)

        model_name = str(selection["model"])

        threshold = float(
            selection["rejection_threshold"]
        )

        checkpoint = Path(
            selection["checkpoint_path"]
        )

        if not checkpoint.is_absolute():

            checkpoint = PROJECT / checkpoint

        if not checkpoint.is_file():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}"
            )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Invalid confidence threshold."
            )

        if checkpoint.suffix.lower() != ".pt":

            raise ValueError(
                "This application expects the selected "
                "YOLO classification checkpoint."
            )

    except Exception as error:

        st.error(
            f"Unable to load model configuration: {error}"
        )

        st.stop()


    @st.cache_resource(show_spinner=False)
    def load_model(checkpoint_path):

        classifier = YOLO(checkpoint_path)

        if classifier.task != "classify":

            raise ValueError(
                "The checkpoint is not a classification model."
            )

        return classifier, threading.RLock()


    try:

        model, model_lock = load_model(str(checkpoint))

    except Exception as error:

        st.error(f"Model loading failed: {error}")

        st.stop()


    # ========================================================
    # 8. SIDEBAR
    # ========================================================

    with st.sidebar:

        st.header("System Information")

        st.success("Recognition model loaded")

        st.write("**Deployment model:**", model_name)

        st.write("**Device:** CPU")

        st.write(
            "**Confidence threshold:**",
            f"{threshold:.2%}"
        )

        st.write(
            "**Image size:**",
            f"{IMAGE_SIZE} × {IMAGE_SIZE}"
        )

        st.divider()

        st.header("Application Scope")

        st.write(
            "European landmark recognition and "
            "London tourism information."
        )

        st.caption(
            "Accessibility information is general "
            "guidance and should be verified directly "
            "with the attraction."
        )


    # ========================================================
    # 9. PREDICTION FUNCTION
    # ========================================================

    def predict_image(image):

        with model_lock:

            result = model.predict(
                source=image,
                imgsz=IMAGE_SIZE,
                device="cpu",
                verbose=False
            )[0]

            if result.probs is None:

                raise ValueError(
                    "Classification probabilities "
                    "were not returned."
                )

            probabilities = (
                result.probs.data
                .detach()
                .cpu()
                .numpy()
            )

            transforms = model.predictor.transforms

        names = result.names

        top_indices = np.argsort(
            probabilities
        )[::-1][:3]

        predictions = []

        for index in top_indices:

            index = int(index)

            predictions.append({
                "index": index,
                "raw_label": str(names[index]),
                "label": normalise_label(names[index]),
                "confidence": float(probabilities[index])
            })

        first = predictions[0]

        rejected = (
            first["label"] == "non_landmark"
            or first["confidence"] < threshold
        )

        return predictions, rejected, transforms


    # ========================================================
    # 10. EXPLAINABLE AI FUNCTIONS
    # ========================================================

    def extract_logits(network, tensor):

        output = network(tensor)

        if isinstance(output, (tuple, list)):

            if len(output) < 2:

                raise ValueError(
                    "Unable to identify model logits."
                )

            output = output[1]

        if (
            not isinstance(output, torch.Tensor)
            or output.ndim != 2
        ):

            raise ValueError(
                "Unexpected classifier output format."
            )

        return output


    def normalise_heatmap(heatmap):

        heatmap = np.nan_to_num(
            heatmap,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        heatmap = heatmap.astype(np.float32)

        minimum = heatmap.min()
        maximum = heatmap.max()

        if maximum - minimum < 1e-10:

            return np.zeros_like(heatmap)

        return (
            (heatmap - minimum)
            / (maximum - minimum)
        )


    def resize_heatmap(tensor):

        tensor = tensor.detach().float()

        tensor = tensor.reshape(
            1, 1, tensor.shape[-2], tensor.shape[-1]
        )

        tensor = F.interpolate(
            tensor,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        return normalise_heatmap(
            tensor.squeeze().cpu().numpy()
        )


    def generate_explanations(
        image,
        target_index,
        expected_confidence,
        transforms
    ):

        # A separate model is used so that inference-mode
        # settings do not interfere with gradient calculation.

        xai_model = YOLO(str(checkpoint))

        network = xai_model.model.float().cpu().eval()

        tensor = transforms(image)

        tensor = tensor.unsqueeze(0).float().cpu()

        head = network.model[-1]

        target_layer = getattr(head, "conv", None)

        if target_layer is None:

            raise RuntimeError(
                "Unable to locate the classifier's "
                "final convolutional layer."
            )

        captured = {}

        def capture_activation(module, inputs, output):

            captured["activation"] = output

        hook = target_layer.register_forward_hook(
            capture_activation
        )

        try:

            with torch.enable_grad():

                x = tensor.detach().clone()

                x.requires_grad_(True)

                logits = extract_logits(network, x)

                probabilities = torch.softmax(
                    logits.detach(),
                    dim=1
                )

                direct_index = int(
                    probabilities.argmax(dim=1).item()
                )

                direct_confidence = float(
                    probabilities[0, target_index].item()
                )

                if (
                    direct_index != target_index
                    or abs(
                        direct_confidence
                        - expected_confidence
                    ) > 0.02
                ):

                    raise RuntimeError(
                        "The XAI forward pass did not "
                        "match the recognition prediction."
                    )

                activation = captured["activation"]

                target_score = logits[0, target_index]

                gradients = torch.autograd.grad(
                    target_score,
                    activation
                )[0]

                activation = activation.detach()

                gradients = gradients.detach()


                # --------------------------------------------
                # GRAD-CAM
                # --------------------------------------------

                weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                grad_cam = torch.relu(
                    (weights * activation).sum(dim=1)
                )


                # --------------------------------------------
                # GRAD-CAM++
                # --------------------------------------------

                gradient_squared = gradients.pow(2)

                gradient_cubed = gradients.pow(3)

                activation_sum = activation.sum(
                    dim=(2, 3),
                    keepdim=True
                )

                denominator = (
                    2 * gradient_squared
                    + activation_sum * gradient_cubed
                )

                safe_denominator = torch.where(
                    denominator.abs() > 1e-10,
                    denominator,
                    torch.ones_like(denominator)
                )

                alpha = torch.where(
                    denominator.abs() > 1e-10,
                    gradient_squared / safe_denominator,
                    torch.zeros_like(denominator)
                )

                weights_pp = (
                    alpha * torch.relu(gradients)
                ).sum(
                    dim=(2, 3),
                    keepdim=True
                )

                grad_cam_pp = torch.relu(
                    (
                        weights_pp * activation
                    ).sum(dim=1)
                )

        finally:

            hook.remove()


        # ----------------------------------------------------
        # INTEGRATED GRADIENTS
        # ----------------------------------------------------

        steps = 24

        baseline = torch.zeros_like(tensor)

        accumulated = torch.zeros_like(tensor)

        with torch.enable_grad():

            for step in range(steps + 1):

                alpha = step / steps

                interpolated = (
                    baseline
                    + alpha * (tensor - baseline)
                ).detach()

                interpolated.requires_grad_(True)

                logits = extract_logits(
                    network,
                    interpolated
                )

                score = logits[0, target_index]

                gradient = torch.autograd.grad(
                    score,
                    interpolated
                )[0]

                weight = (
                    0.5
                    if step in (0, steps)
                    else 1.0
                )

                accumulated += (
                    weight * gradient.detach()
                )

        average_gradient = accumulated / steps

        integrated_gradients = (
            (tensor - baseline) * average_gradient
        )

        ig_map = (
            integrated_gradients
            .abs()
            .sum(dim=1)
        )

        return {
            "Grad-CAM": resize_heatmap(grad_cam),
            "Grad-CAM++": resize_heatmap(grad_cam_pp),
            "Integrated Gradients": resize_heatmap(ig_map)
        }


    # ========================================================
    # 11. XAI VISUALISATION
    # ========================================================

    def show_explanations(image, heatmaps):

        fig, axes = plt.subplots(
            1,
            4,
            figsize=(15, 4)
        )

        axes[0].imshow(image)

        axes[0].set_title("Model input")

        axes[0].axis("off")

        for axis, item in zip(
            axes[1:],
            heatmaps.items()
        ):

            method, heatmap = item

            axis.imshow(image)

            axis.imshow(
                heatmap,
                cmap="jet",
                alpha=0.45,
                vmin=0,
                vmax=1
            )

            axis.set_title(method)

            axis.axis("off")

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Highlighted regions represent model "
            "attributions for the predicted class. "
            "They do not establish causality."
        )


    # ========================================================
    # 12. TOURISM INFORMATION DISPLAY
    # ========================================================

    def show_landmark_information(key):

        if key not in LANDMARKS:

            st.info(
                "Detailed tourism information is currently "
                "available for the ten London landmarks."
            )

            return

        information = LANDMARKS[key]

        st.subheader(information["name"])

        st.write(
            "**Location:**",
            information["location"]
        )

        st.write(information["description"])

        st.markdown("**Accessibility guidance**")

        st.write(information["accessibility"])

        st.markdown("**Nearby transport**")

        st.write(information["transport"])

        st.markdown(
            f"[Official visitor website]"
            f"({information['website']})"
        )

        st.caption(
            "Check current attraction access arrangements "
            "and step-free transport routes before travelling."
        )


    # ========================================================
    # 13. CONVERSATIONAL TOURISM ASSISTANT
    # ========================================================

    def assistant_response(question, selected_landmark):

        question_lower = question.lower()

        matches = []

        for key, information in LANDMARKS.items():

            if any(
                alias in question_lower
                for alias in information["aliases"]
            ):

                matches.append(key)

        matches = list(dict.fromkeys(matches))

        if len(matches) > 1:

            return (
                "Please ask about one landmark at a time "
                "so I can provide specific information."
            )

        if matches:

            key = matches[0]

        elif selected_landmark in LANDMARKS:

            key = selected_landmark

        else:

            return (
                "Please specify one of the ten supported "
                "London landmarks or select it above."
            )

        information = LANDMARKS[key]

        name = information["name"]

        responses = []


        if any(
            word in question_lower
            for word in [
                "wheelchair",
                "disabled",
                "disability",
                "accessible",
                "accessibility",
                "step-free",
                "mobility",
                "blind",
                "deaf",
                "sensory",
                "toilet",
                "lift",
                "stairs"
            ]
        ):

            responses.append(
                "**Accessibility:**\n\n"
                + information["accessibility"]
            )


        if any(
            word in question_lower
            for word in [
                "transport",
                "station",
                "travel",
                "tube",
                "bus",
                "train",
                "get there",
                "route",
                "directions"
            ]
        ):

            responses.append(
                "**Transport:**\n\n"
                + information["transport"]
                + "\n\nVerify step-free routes with "
                "[Transport for London](https://tfl.gov.uk/)."
            )


        if any(
            word in question_lower
            for word in [
                "history",
                "historical",
                "built",
                "architecture",
                "famous",
                "about",
                "what is"
            ]
        ):

            responses.append(
                "**Historical information:**\n\n"
                + information["description"]
            )


        if any(
            word in question_lower
            for word in [
                "opening",
                "open",
                "closing",
                "hours",
                "tickets",
                "price",
                "cost",
                "booking",
                "free entry"
            ]
        ):

            responses.append(
                "**Visiting information:**\n\n"
                "Current opening times, ticket prices and "
                "booking arrangements are not available "
                "in this offline knowledge base. "
                "Please check the official website."
            )


        if "where" in question_lower:

            responses.append(
                "**Location:** "
                + information["location"]
            )


        if not responses:

            responses = [
                information["description"],
                "**Accessibility guidance:**\n\n"
                + information["accessibility"],
                "**Nearby transport:**\n\n"
                + information["transport"]
            ]

        response = (
            f"### {name}\n\n"
            + "\n\n".join(responses)
            + "\n\n[Official visitor website]"
            + f"({information['website']})"
            + "\n\nPlease verify current visitor "
            "arrangements before travelling."
        )

        return response


    # ========================================================
    # 14. APPLICATION TABS
    # ========================================================

    tab1, tab2, tab3, tab4 = st.tabs([
        "Landmark Recognition",
        "Tourism Assistant",
        "Model Evaluation",
        "Explainable AI"
    ])


    # ========================================================
    # 15. TAB 1 - LANDMARK RECOGNITION
    # ========================================================

    with tab1:

        st.header("Identify a Landmark")

        uploaded = st.file_uploader(
            "Upload a landmark or non-landmark photograph",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded is not None:

            try:

                with Image.open(uploaded) as opened:

                    original = (
                        ImageOps.exif_transpose(opened)
                        .convert("RGB")
                        .copy()
                    )

                prepared = prepare_image(original)

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        original,
                        caption="Uploaded photograph"
                    )

                with st.spinner(
                    "Analysing the photograph..."
                ):

                    predictions, rejected, transforms = (
                        predict_image(prepared)
                    )

                first = predictions[0]

                with col2:

                    if rejected:

                        st.warning(
                            "No recognised landmark accepted"
                        )

                        st.write(
                            "The model rejected this image "
                            "because it predicted a "
                            "non-landmark or did not reach "
                            "the confidence threshold."
                        )

                    else:

                        st.success(
                            display_label(first["label"])
                        )

                    st.metric(
                        "Top prediction confidence",
                        f"{first['confidence']:.2%}"
                    )

                    st.metric(
                        "Acceptance threshold",
                        f"{threshold:.2%}"
                    )

                    st.write(
                        "**Raw model prediction:**",
                        display_label(first["label"])
                    )

                    st.subheader("Top Predictions")

                    for prediction in predictions:

                        st.write(
                            f"{display_label(prediction['label'])}"
                            f" — {prediction['confidence']:.2%}"
                        )

                        st.progress(
                            float(prediction["confidence"])
                        )

                st.divider()

                if not rejected:

                    show_landmark_information(
                        first["label"]
                    )

                else:

                    st.info(
                        "A rejected prediction does not "
                        "prove that the image contains "
                        "no landmark."
                    )

                st.divider()

                st.subheader(
                    "Explain This Prediction"
                )

                st.caption(
                    "The explanation targets the raw "
                    "predicted class, including rejected "
                    "predictions."
                )

                if st.button(
                    "Generate XAI Explanations",
                    key="generate_xai"
                ):

                    try:

                        with st.spinner(
                            "Generating three explanation "
                            "maps. CPU processing may take "
                            "a few minutes..."
                        ):

                            heatmaps = generate_explanations(
                                prepared,
                                first["index"],
                                first["confidence"],
                                transforms
                            )

                        show_explanations(
                            prepared,
                            heatmaps
                        )

                    except Exception as error:

                        st.error(
                            f"XAI generation failed: {error}"
                        )

            except Exception as error:

                st.error(
                    f"Unable to process this image: {error}"
                )


    # ========================================================
    # 16. TAB 2 - TOURISM ASSISTANT
    # ========================================================

    with tab2:

        st.header("London Tourism Assistant")

        st.caption(
            "Ask about landmark history, location, "
            "transport and accessibility."
        )

        options = [""] + list(LANDMARKS.keys())

        selected_landmark = st.selectbox(
            "Select a London landmark",
            options,
            format_func=lambda key: (
                LANDMARKS[key]["name"]
                if key
                else "Choose a landmark"
            )
        )

        if selected_landmark:

            show_landmark_information(
                selected_landmark
            )

        st.divider()

        st.write(
            "Example: Is Tower Bridge wheelchair accessible?"
        )

        if "tourism_messages" not in st.session_state:

            st.session_state.tourism_messages = []

        if st.button(
            "Clear conversation",
            key="clear_chat"
        ):

            st.session_state.tourism_messages = []

        for message in (
            st.session_state.tourism_messages
        ):

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        with st.form(
            "tourism_question_form",
            clear_on_submit=True
        ):

            question = st.text_input(
                "Ask a tourism question"
            )

            submitted = st.form_submit_button(
                "Send"
            )

        if submitted and question.strip():

            response = assistant_response(
                question,
                selected_landmark
            )

            st.session_state.tourism_messages.append({
                "role": "user",
                "content": question
            })

            st.session_state.tourism_messages.append({
                "role": "assistant",
                "content": response
            })

            st.rerun()

        st.caption(
            "This is an offline, knowledge-based "
            "conversational assistant. It does not "
            "retrieve live visitor information."
        )


    # ========================================================
    # 17. TAB 3 - MODEL EVALUATION
    # ========================================================

    with tab3:

        st.header("Model Performance Evaluation")

        summary = read_csv(
            EVALUATION / "model_evaluation_summary.csv"
        )

        if not summary.empty:

            st.dataframe(
                summary,
                hide_index=True
            )

            metrics = [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1"
            ]

            available_metrics = [
                metric
                for metric in metrics
                if metric in summary.columns
            ]

            if (
                "model" in summary.columns
                and available_metrics
            ):

                comparison = summary.set_index("model")[
                    available_metrics
                ].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                st.subheader("Classification Performance")

                st.bar_chart(comparison)

            if (
                "model" in summary.columns
                and "unseen_negative_rejection_rate"
                in summary.columns
            ):

                st.subheader(
                    "Unseen Non-Landmark Rejection"
                )

                rejection = summary.set_index("model")[
                    ["unseen_negative_rejection_rate"]
                ].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                st.bar_chart(rejection)

        else:

            st.warning(
                "Model evaluation summary unavailable."
            )


        st.divider()

        st.subheader("Lighting Conditions")

        lighting = read_csv(
            EVALUATION / "lighting_performance.csv"
        )

        if not lighting.empty:

            st.dataframe(
                lighting,
                hide_index=True
            )

        st.caption(
            "Lighting groups are based on image "
            "brightness and are not verified "
            "day/night classifications."
        )


        st.subheader("Dataset Performance")

        dataset = read_csv(
            EVALUATION / "dataset_performance.csv"
        )

        if not dataset.empty:

            st.dataframe(
                dataset,
                hide_index=True
            )


        st.subheader("Class Performance")

        classes = read_csv(
            EVALUATION / "class_performance.csv"
        )

        if not classes.empty:

            st.dataframe(
                classes,
                hide_index=True
            )


        st.divider()

        st.subheader("Evaluation Graphs")

        graph_names = [
            "01_model_performance_comparison.png",
            "02_negative_rejection_comparison.png",
            "03_lighting_performance.png",
            "04_inference_time_comparison.png"
        ]

        for name in graph_names:

            path = EVALUATION / name

            if path.is_file():

                st.image(
                    str(path),
                    caption=name
                    .replace(".png", "")
                    .replace("_", " ")
                )


        st.subheader("Confusion Matrices")

        matrices = sorted(
            EVALUATION.glob("*confusion_matrix.png")
        )

        if matrices:

            selected_matrix = st.selectbox(
                "Select confusion matrix",
                matrices,
                key="confusion_matrix_selection",
                format_func=lambda path: (
                    path.stem.replace("_", " ")
                )
            )

            st.image(str(selected_matrix))

        else:

            st.info(
                "No confusion matrix images found."
            )


    # ========================================================
    # 18. TAB 4 - EXPLAINABLE AI EVALUATION
    # ========================================================

    with tab4:

        st.header("Explainable AI Evaluation")

        st.write(
            "Comparison of Grad-CAM, Grad-CAM++ "
            "and Integrated Gradients."
        )

        xai_summary = read_csv(
            XAI_DIRECTORY / "xai_method_comparison.csv"
        )

        if not xai_summary.empty:

            st.subheader("Explanation Method Comparison")

            st.dataframe(
                xai_summary,
                hide_index=True
            )

            if (
                "xai_method" in xai_summary.columns
                and "mean_logit_drop" in xai_summary.columns
            ):

                comparison = xai_summary.set_index(
                    "xai_method"
                )[["mean_logit_drop"]]

                st.bar_chart(comparison)

        report = read_csv(
            XAI_DIRECTORY / "xai_explanation_report.csv"
        )

        if not report.empty:

            st.subheader("Explanation Results")

            st.dataframe(
                report,
                hide_index=True
            )

        st.divider()

        st.subheader("Explanation Gallery")

        gallery = sorted(
            XAI_DIRECTORY.glob("*_xai.png")
        )

        if gallery:

            selected_image = st.selectbox(
                "Select an explanation",
                gallery,
                format_func=lambda path: path.stem,
                key="xai_gallery"
            )

            st.image(str(selected_image))

            audit_id = selected_image.stem.replace(
                "_xai",
                ""
            )

            if (
                not report.empty
                and "audit_id" in report.columns
            ):

                details = report[
                    report["audit_id"].astype(str)
                    == audit_id
                ]

                if not details.empty:

                    st.dataframe(
                        details,
                        hide_index=True
                    )

        else:

            st.info(
                "No saved XAI explanation images found."
            )

        st.caption(
            "Deletion-based logit changes provide "
            "supporting evidence about model behaviour. "
            "The five-image explanation sample does not "
            "establish universal method superiority."
        )


    # ========================================================
    # 19. FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "Anchal Chauhan | MSc Dissertation | "
        "Birmingham Newman University"
    )


# ============================================================
# 20. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if os.environ.get(
        "LANDMARK_STREAMLIT_RUNNING"
    ) == "1":

        app()

    else:

        launch()