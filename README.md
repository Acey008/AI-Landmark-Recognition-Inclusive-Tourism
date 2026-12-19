
# AI-Based Landmark Recognition for Inclusive Tourism

### A European Perspective with a London Case Study

**Anchal Chauhan**
 
MSc Dissertation | CMM701 | Birmingham Newman University

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B)
![XAI](https://img.shields.io/badge/Explainable%20AI-3%20Methods-008080)
![Models](https://img.shields.io/badge/Models%20Evaluated-4-2563EB)

---

## Live Interactive Application

[![Open Application](https://img.shields.io/badge/Launch-Interactive%20Research%20Application-008080?style=for-the-badge)](https://landmark-intelligence-acey008.streamlit.app/)

**Application URL:**  
https://landmark-intelligence-acey008.streamlit.app/

The deployed application provides an interactive demonstration of landmark recognition, Explainable AI, comparative model evaluation and accessible tourism information.

No local software installation is required to access the hosted prototype.

---

## Research Overview

This dissertation investigates the application of deep learning and Explainable Artificial Intelligence (XAI) to European landmark recognition, with a London-based case study focusing on inclusive tourism.

The research combines comparative model evaluation, dataset integrity verification, lighting-condition analysis, prediction failure analysis and interactive software development.

| Research component | Value |
|---|---:|
| Original dataset images | 13,446 |
| Model-ready images | 12,362 |
| Deep learning models evaluated | 4 |
| Explainable AI techniques | 3 |
| London landmark classes | 10 |
| Selected deployment model | YOLO11n-cls |
| Highest recorded accuracy | 95.28% |
| Highest recorded macro F1-score | 88.47% |

---

## Research Objectives

- Compare deep learning models for European landmark recognition under varying lighting conditions.
- Evaluate Explainable AI techniques for correct and incorrect landmark predictions.
- Investigate dataset quality, class imbalance and visual similarities between landmarks.
- Assess non-landmark rejection and dataset-specific generalisation.
- Integrate landmark recognition, Explainable AI and conversational tourism support into a functional software prototype.

---

## Research Methodology

The research followed a structured experimental methodology:

1. Dataset collection and preprocessing.
2. Exploratory data analysis and lighting assessment.
3. Image label verification and dataset cleaning.
4. Duplicate detection and data integrity auditing.
5. Training, validation and testing.
6. Comparative deep learning model evaluation.
7. Explainable AI implementation and evaluation.
8. Accessible tourism application development.
9. Research hypothesis evaluation.
10. Cloud deployment and functional testing.

---

## Final Dataset Distribution

| Dataset | Number of images |
|---|---:|
| European landmarks | 7,338 |
| London landmarks | 1,319 |
| Training non-landmark images | 3,631 |
| Unseen non-landmark images | 74 |
| **Total** | **12,362** |

### Dataset Partitioning

| Partition | Images |
|---|---:|
| Training | 10,369 |
| Validation | 1,198 |
| Testing | 721 |
| Unseen non-landmark testing | 74 |
| **Total** | **12,362** |

The final dataset was prepared through image verification, label cleaning, duplicate auditing and integrity checks.

---

## System Architecture

```mermaid
flowchart TD
    A[European and London Landmark Datasets] --> C[Dataset Preparation and Integrity Verification]
    B[Non-Landmark Datasets] --> C
    C --> D[Training, Validation and Testing]

    D --> E[YOLO11n-cls]
    D --> F[YOLOv8n-cls]
    D --> G[ResNet50]
    D --> H[Vision Transformer]

    E --> I[Comparative Model Evaluation]
    F --> I
    G --> I
    H --> I

    I --> J[Validation-Based Model Selection]
    J --> K[Selected YOLO11 Model]
    K --> L[Landmark Recognition]
    K --> M[Explainable AI]

    M --> N[Grad-CAM]
    M --> O[Grad-CAM++]
    M --> P[Integrated Gradients]

    L --> Q[Streamlit Application]
    N --> Q
    O --> Q
    P --> Q

    R[Tourism Knowledge Base] --> Q
    I --> Q

    Q --> S[Landmark Identification and Inclusive Tourism Support]
```

Additional documentation: [System architecture](docs/system_architecture.md)

---

## Comparative Model Performance

The following results were obtained from the held-out model evaluation.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| **YOLO11n-cls** | **95.28%** | **89.33%** | **89.12%** | **88.47%** |
| YOLOv8n-cls | 94.73% | 87.35% | 87.28% | 85.89% |
| ResNet50 | 92.79% | 82.66% | 83.01% | 80.98% |
| Vision Transformer | 94.45% | 80.95% | 81.76% | 79.88% |

YOLO11n-cls was selected for deployment using validation macro F1-score.

The recorded held-out results also demonstrate its comparatively strong performance across the reported evaluation metrics.

### Evaluation Metrics

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix analysis
- Inference time
- Lighting-specific performance
- Non-landmark rejection performance
- Class-specific performance

[View detailed model evaluation results](model_evaluation_summary.csv)

### Confusion Matrices

| YOLO11n-cls | YOLOv8n-cls |
|---|---|
| ![YOLO11](yolo11n-cls_confusion_matrix.png) | ![YOLOv8](yolov8n-cls_confusion_matrix.png) |

| ResNet50 | Vision Transformer |
|---|---|
| ![ResNet50](resnet50_confusion_matrix.png) | ![Vision Transformer](vit_b_16_confusion_matrix.png) |

---

## Explainable Artificial Intelligence

Three Explainable AI techniques were implemented to examine the image features influencing landmark predictions.

| Technique | Purpose | Mean Logit Drop |
|---|---|---:|
| Grad-CAM | Gradient-based spatial visualisation | 5.8340 |
| Grad-CAM++ | Gradient-based localisation using weighted activations | 5.2634 |
| Integrated Gradients | Pixel-level feature attribution | 11.3959 |

The deletion-based evaluation examined five selected images, including correct predictions, incorrect predictions and an unseen non-landmark image.

Mean logit drop represents a unitless change in the model output score following deletion of attributed image regions. It is not a percentage.

Integrated Gradients produced the largest mean logit drop within this selected sample. This result does not establish universal superiority across all images or explanation methods.

[View Explainable AI evaluation](xai_method_comparison.csv)

---

## Experimental Visualisations

The experimental analysis includes:

- Comparative model performance.
- Known and unseen non-landmark rejection.
- Landmark recognition under different brightness conditions.
- Average model inference time.
- Class imbalance analysis.
- Prediction failure analysis.
- Explainable AI deletion-based evaluation.

[Explore research visualisations](figures/)

[Explore experimental results](results/)

---

## London Case Study

The tourism application incorporates ten London landmark categories:

1. Big Ben
2. British Museum
3. Buckingham Palace
4. London Eye
5. Natural History Museum
6. St Paul's Cathedral
7. The Shard
8. Tower Bridge
9. Tower of London
10. Westminster Abbey

The application combines image recognition with contextual tourism information and accessibility-related guidance.

---

## Application Features

### Research Dashboard

Provides an overview of the research methodology, dataset composition and comparative experimental results.

### Landmark Recognition

Supports image uploads, landmark classification, prediction confidence and non-landmark rejection.

### Tourism Assistant

Provides knowledge-based information about supported London landmarks, visitor facilities and accessibility considerations.

### Explainable AI

Generates Grad-CAM, Grad-CAM++ and Integrated Gradients visualisations to support interpretation of model predictions.

### Model Evaluation

Presents comparative performance metrics, confusion matrices, lighting-condition analysis and dataset-specific results.

### Hypothesis Evaluation

Provides access to the experimental evidence associated with the research hypotheses.

---

## Application Demonstration Evidence

| Component | Demonstration |
|---|---|
| Research dashboard | [View PDF](01_research_dashboard.pdf) |
| Landmark recognition | [View PDF](02_landmark_recognition.pdf) |
| Explainable AI | [View PDF](03_explainable_ai.pdf) |
| Tourism assistant | [View PDF](04_tourism_assistant.pdf) |

Live demonstration:

https://landmark-intelligence-acey008.streamlit.app/

---

## Research Hypothesis Evaluation

| Hypothesis | Research focus | Supporting evidence |
|---|---|---|
| H1 | Comparative model performance | [Model performance](H1_model_performance.csv) |
| H2 | Explainable AI | [XAI evaluation](H2_explainable_ai_evaluation.csv) |
| H3 | Software integration | [Functional testing](H3_software_functional_testing.csv) |
| H4A | Lighting conditions | [Lighting analysis](H4A_lighting_performance.csv) |
| H4B | Dataset quality | [Dataset quality analysis](H4B_dataset_quality.csv) |
| H4C | Class imbalance | [Class imbalance analysis](H4C_class_imbalance.csv) |
| H4D | Prediction confusion | [Prediction failure analysis](H4D_prediction_confusions.csv) |
| H5 | Dataset-specific performance and non-landmark rejection | [Dataset evaluation](H5_dataset_performance.csv) |

Additional evidence:

- [Paired model comparison](H1_paired_model_comparison.csv)
- [Class imbalance correlation](H4C_class_imbalance_correlation.csv)
- [Most frequent prediction confusions](H4D_top_confusions.csv)
- [Non-landmark rejection](H5_non_landmark_rejection.csv)

---

## Software Functional Testing

Functional tests conducted during the development and evaluation of the prototype included:

| Functionality | Reported outcome |
|---|---|
| London landmark recognition | Pass |
| European landmark recognition | Pass |
| Non-landmark rejection | Pass |
| Live XAI visualisation generation | Pass |
| Conversational tourism assistant | Pass |
| Model evaluation dashboard | Pass |
| Explainable AI gallery | Pass |

The deployed application was subsequently checked by the author, who confirmed that the relevant online functional tests passed.

Functional testing demonstrates the operation of the prototype and should not be interpreted as evidence of perfect classification accuracy or validated accessibility outcomes.

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Research implementation |
| PyTorch | Deep learning and gradient computation |
| Ultralytics | YOLO classification |
| ResNet50 | Convolutional neural network modelling |
| Vision Transformer | Transformer-based image classification |
| OpenCV | Image processing |
| NumPy and Pandas | Numerical and statistical analysis |
| Matplotlib and Seaborn | Research visualisation |
| Pillow | Image handling |
| Streamlit | Interactive application interface |
| Spyder 6 | Development environment |
| GitHub | Version control and research documentation |
| Streamlit Community Cloud | Application deployment |

---

## Repository Structure

```text
AI-Landmark-Recognition-Inclusive-Tourism/
|
|-- code/
|-- docs/
|-- figures/
|-- results/
|
|-- streamlit_app.py
|-- app_core.py
|-- deployment_model.pt
|-- selected_deployment_model.json
|
|-- training_manifest.csv
|-- model_evaluation_summary.csv
|-- class_performance.csv
|-- dataset_performance.csv
|-- lighting_performance.csv
|
|-- xai_method_comparison.csv
|-- xai_explanation_report.csv
|
|-- Hypothesis evaluation CSV reports
|-- Confusion matrix visualisations
|-- Application demonstration PDFs
|
|-- requirements.txt
|-- packages.txt
|-- .gitignore
|-- README.md
```

---

## Running the Application Locally

The hosted application is recommended for demonstration and assessment.

For local execution, clone the repository:

```bash
git clone https://github.com/Acey008/AI-Landmark-Recognition-Inclusive-Tourism.git
```

Navigate to the project:

```bash
cd AI-Landmark-Recognition-Inclusive-Tourism
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run streamlit_app.py
```

Python 3.12 is recommended.

The complete experimental training pipeline was originally developed using Spyder 6 on Windows. Reproducing the training experiments requires the original datasets, relevant dependencies and appropriate local path configuration.

---

## Research Limitations

- Image brightness is used as an approximation of lighting conditions.
- Model training configurations and computational requirements differ.
- Class imbalance may influence classification performance.
- Visually similar landmarks can contribute to prediction errors.
- Explainable AI evaluation uses a limited selected image sample.
- Dataset-specific testing does not necessarily demonstrate independent cross-dataset generalisation.
- The selected deployment configuration has a zero confidence threshold and therefore does not provide additional confidence-threshold rejection.
- Tourism information is knowledge-based rather than continuously updated from live sources.
- No formal accessibility user study was conducted.

The software is an academic research prototype and is not intended to replace verified accessibility or travel information.

---

## Data Availability and Licensing

The repository provides source code, selected research results, application demonstration evidence and the model checkpoint used for deployment.

Complete original image datasets and all experimental model checkpoints are not included.

Third-party datasets, pretrained models, libraries and photographs remain subject to their respective licences and redistribution conditions.

---

## Citation

If referencing this dissertation project, please cite:

Chauhan, A. (2026). *AI-Based Landmark Recognition for Inclusive Tourism: A European Perspective with a London Case Study*. MSc Dissertation, Birmingham Newman University.

GitHub repository:

https://github.com/Acey008/AI-Landmark-Recognition-Inclusive-Tourism

---

## Author

**Anchal Chauhan**

MSc Dissertation — CMM701  
Birmingham Newman University  
2026

---

Developed as part of an MSc dissertation investigating deep learning, Explainable Artificial Intelligence and inclusive tourism.
https://github.com/Acey008/AI-Landmark-Recognition-Inclusive-Tourism )
