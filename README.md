<div align='center'>

# AI-Based Landmark Recognition for Inclusive Tourism

### A European Perspective with a London Case Study

**Anchal Chauhan**

MSc Dissertation | Birmingham Newman University

![Python](https://img.shields.io/badge/Python-Research-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-orange)
![XAI](https://img.shields.io/badge/Explainable_AI-3_Methods-teal)

</div>

---
## Interactive Streamlit Application

The research prototype integrates landmark recognition,
Explainable AI, model evaluation and accessible tourism
information.

### Local Demo

Run `step_9_1_academic_landmark_tourism_app.py` using
Spyder 6 with the configured machine learning environment.

Local application URL: http://localhost:8504

Note: The application currently runs locally and has not
been deployed to a public cloud hosting service.

## Research Overview

This dissertation investigates European landmark recognition using deep learning, Explainable AI and accessible tourism information within an interactive software prototype.

- **Model-ready images:** 12,362
- **Models evaluated:** 4
- **XAI methods:** 3
- **London case study:** 10 landmark classes

## Research Contributions

- Dataset preparation, cleaning and integrity verification.
- Comparative evaluation of YOLO11, YOLOv8, ResNet50 and ViT.
- Lighting condition and prediction failure analysis.
- Non-landmark rejection and confidence evaluation.
- Grad-CAM, Grad-CAM++ and Integrated Gradients.
- Streamlit recognition and tourism assistant prototype.

## Final Dataset

| Dataset | Images |
|---|---:|
| europe_landmarks | 7,338 |
| negatives_train | 3,631 |
| london_landmarks | 1,319 |
| negatives_unseen | 74 |
| **Total** | **12,362** |

## System Architecture

```mermaid
flowchart TD
A[Landmark and Non-Landmark Datasets] --> B[Dataset Cleaning]
B --> C[Training Validation and Testing]
C --> D[YOLO11]
C --> E[YOLOv8]
C --> F[ResNet50]
C --> G[Vision Transformer]
D --> H[Model Evaluation]
E --> H
F --> H
G --> H
H --> I[Validation-Based Model Selection]
I --> J[Explainable AI]
I --> K[Streamlit Application]
J --> K
L[Tourism Knowledge Base] --> K
K --> M[Landmark Recognition and Visitor Information]
```

## Actual Model Performance

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| yolo11n-cls | 95.28% | 89.33% | 89.12% | 88.47% |
| yolov8n-cls | 94.73% | 87.35% | 87.28% | 85.89% |
| resnet50 | 92.79% | 82.66% | 83.01% | 80.98% |
| vit_b_16 | 94.45% | 80.95% | 81.76% | 79.88% |

All percentage values refer to recorded held-out performance.

## Explainable AI Results

| Explanation method | Mean logit drop |
|---|---:|
| Grad-CAM | 5.8340 |
| Grad-CAM++ | 5.2634 |
| Integrated Gradients | 11.3959 |

Logit drop is unitless, not a percentage. This comparison uses five selected images.

## Experimental Visualisations

### 01 model performance comparison

![Research graph](figures/01_model_performance_comparison.png)

### 02 negative rejection comparison

![Research graph](figures/02_negative_rejection_comparison.png)

### 03 lighting performance

![Research graph](figures/03_lighting_performance.png)

### 04 inference time comparison

![Research graph](figures/04_inference_time_comparison.png)


## Repository Structure

- code/ - Python research and application scripts
- results/ - Aggregated experimental results
- figures/ - Selected evaluation graphs
- docs/ - System architecture and documentation

## Reproduction Instructions

The original project was developed using Spyder 6 on Windows.

The scripts require the original prepared datasets, trained checkpoints and processed evaluation reports.

Update absolute project and interpreter paths for your environment.

Main application: code/step_9_1_academic_landmark_tourism_app.py

This repository documents the research implementation. It is not a self-contained cloud deployment.

## Research Limitations

- Brightness is a proxy for lighting conditions.
- Model training strategies differ.
- XAI evaluation uses a small selected sample.
- Dataset-specific performance does not establish independent cross-dataset generalisation.
- Tourism information is offline and knowledge-based.
- No formal accessibility user study was conducted.

## Data Availability

Complete datasets, model weights and per-image audit records are excluded from this repository.

Third-party licences and redistribution terms apply.

## Author

**Anchal Chauhan**

Birmingham Newman University

[GitHub Profile](https://github.com/Acey008)
