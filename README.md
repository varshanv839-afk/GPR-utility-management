# GPR Utility Management
### AI-Based Underground Utility Detection, Mapping and Excavation Safety System

## About the Project

GPR Utility Management is an AI-powered software application designed to analyze Ground Penetrating Radar (GPR) B-scan images for underground utility detection, mapping and excavation risk assessment.

The system aims to identify underground utilities such as water pipelines, drainage pipelines, electrical cables and communication cables using computer vision and deep learning.

It also provides image preprocessing, depth estimation using calibration, underground route reconstruction and excavation safety decision support.

## Objectives

- Analyze GPR B-scan images.
- Detect underground utility reflections using AI.
- Improve image quality through preprocessing.
- Estimate utility depth and position using calibration.
- Visualize underground utility locations.
- Reconstruct continuous utility routes from multiple scans.
- Support safer excavation planning.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.14 | Programming language |
| YOLO11 | Object detection |
| OpenCV | Image preprocessing |
| Streamlit | Web application |
| SQLite | Database |
| NumPy | Numerical processing |
| Pandas | Data management |
| Plotly | Interactive charts and 3D visualization |
| Matplotlib | Image analysis |

## Main Features

### 1. GPR Image Upload
Upload and display single or multiple GPR B-scan images.

### 2. Image Preprocessing
Apply noise reduction, contrast enhancement and image normalization.

### 3. AI-Based Utility Detection
Use a trained YOLO11 model to identify and classify underground utility reflections.

### 4. Depth and Position Estimation
Estimate underground utility depth using GPR travel time and soil velocity calibration.

### 5. Underground Utility Mapping
Visualize detected utilities and their estimated locations.

### 6. Continuous Route Reconstruction
Combine multiple scan detections to reconstruct possible underground utility routes.

### 7. Simulated vs Real GPR Comparison
Evaluate model performance on simulated and real GPR datasets.

### 8. Smart Excavation Risk Planner
Analyze possible conflicts between detected utilities and proposed excavation areas.

### 9. 3D Underground Visualization
Explore underground utility locations and routes in an interactive 3D view.

### 10. GPR Scan Quality Analysis
Analyze scan quality based on image noise, contrast and clarity.

### 11. PDF Report Generation
Generate downloadable reports containing scan analysis and detection results.

### 12. AI Project Assistant
Explain scan results, confidence scores and excavation risk assessments using available project data.

## Project Structure

```text
GPR-utility-management/
│
├── app.py
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml
│
├── scripts/
│   ├── generate_simulated_gpr_dataset.py
│   └── train_yolo11.py
│
├── subsurface/
│   ├── assistant.py
│   ├── config.py
│   ├── database.py
│   ├── detector.py
│   ├── evaluation.py
│   ├── pdf_report.py
│   ├── physics.py
│   ├── preprocessing.py
│   ├── quality.py
│   ├── risk_planner.py
│   ├── route_reconstruction.py
│   ├── synthetic_gpr.py
│   └── visualization.py
│
└── tests/
    └── test_core.py
```

## Installation and Setup

### Prerequisites
- Python 3.14
- Git
- Google Antigravity or Visual Studio Code

### Step 1: Clone the repository

```bash
git clone https://github.com/varshanv839-afk/GPR-utility-management.git
```

### Step 2: Open the project folder

```bash
cd GPR-utility-management
```

### Step 3: Create a virtual environment

```bash
py -3.14 -m venv .venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

## Dataset and Model Requirements

The application requires suitable GPR B-scan images for training and evaluation.

A properly trained YOLO11 model with annotated GPR utility classes is required for actual utility classification.

Depth estimation requires appropriate GPR calibration data, including travel time and soil electromagnetic velocity.

GPS mapping and continuous route reconstruction require suitable survey coordinates and spatial information.

## Research Contributions

This project focuses on three areas:

1. Continuous underground utility route reconstruction from multiple GPR scans.
2. Performance evaluation using simulated and real GPR datasets.
3. Intelligent excavation risk analysis based on detected underground utilities.

## Limitations

- Detection accuracy depends on dataset quality and model training.
- Depth estimation requires calibration.
- Continuous mapping requires multiple spatially referenced scans.
- GPS mapping requires actual survey coordinates.
- Risk analysis is a decision-support feature and does not certify excavation safety.

## Future Enhancements

- Improve detection performance using larger GPR datasets.
- Integrate real-time GPR acquisition systems.
- Improve 3D underground mapping.
- Add advanced utility route tracking.
- Evaluate the system using real field survey data.

## Project Status

Academic engineering mini-project under development.

## Author

**Varsha N.**

Artificial Intelligence and Machine Learning Engineering

Srinivas Institute of Technology, Mangaluru

---

*This project is developed for academic and research purposes.*