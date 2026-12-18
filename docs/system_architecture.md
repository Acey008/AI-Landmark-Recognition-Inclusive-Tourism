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