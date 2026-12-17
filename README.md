# SUBSURFACE AI
## AI-Based Underground Utility Detection, Mapping & Excavation Safety System

SUBSURFACE AI is an academic engineering platform that analyzes Ground Penetrating Radar (GPR) B-scan imagery to detect underground utilities (`water_pipeline`, `drainage_pipeline`, `electrical_cable`, `communication_cable`), calibrate electromagnetic travel-time depth, reconstruct multi-scan utility routes, assess excavation risks, and export technical PDF reports.

---

## Python 3.14 Compatibility & Installation

All dependencies in `requirements.txt` have been verified against **Python 3.14.0 (`win_amd64`)** via `pip install --dry-run`:
- `streamlit >= 1.68.0` (`1.68.0`)
- `ultralytics >= 8.4.0` (`8.4.244`)
- `torch >= 2.10.0` (`2.15.0` `cp314`) & `torchvision >= 0.25.0` (`0.29.2`)
- `opencv-python >= 5.0.0` (`5.1.0.95`)
- `numpy >= 2.3.0`, `pandas >= 2.3.0`, `scipy >= 1.17.0` (`1.18.1` `cp314`)
- `plotly >= 7.0.0` (`7.2.0`), `matplotlib >= 3.10.0`, `pillow >= 12.0.0`, `fpdf2 >= 2.8.0` (`2.9.0`)

### Installation Commands (Windows PowerShell with Python 3.14)

```powershell
# 1. Create a Python 3.14 virtual environment (do not downgrade Python)
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Verify Python version
python --version   # Python 3.14.x

# 3. Install verified compatible packages
pip install --upgrade pip
pip install -r requirements.txt

# 4. Launch SUBSURFACE AI
streamlit run app.py
```

---

## Core Modules & Advanced Features

1. **GPR Image Upload & History (`Module 1`)** — Single/multi PNG/JPG/JPEG upload, SQLite metadata persistence, plus optional physics-simulated corridor demo data (explicitly tagged `SIMULATED`).
2. **Image Preprocessing (`Module 2`)** — Mean/Median-trace horizontal background removal, depth time-gain compensation, Bilateral/Median/Gaussian denoising, CLAHE contrast enhancement, and normalization with side-by-side comparison.
3. **AI Utility Detection (`Module 3`)** — Real YOLO11 integration. Rejects generic COCO pretrained weights; displays a **Model Setup & Training Screen** when no GPR-trained `.pt` checkpoint is loaded.
4. **Depth & Position Estimation (`Module 4`)** — EM velocity $v = c / \sqrt{\varepsilon_r}$ and two-way travel time depth $d = v \cdot (t - t_0) / 2$, known-depth back-calibration, and explicit `UNCALIBRATED` badges.
5. **Underground Utility Mapping (`Module 5`)** — Interactive 2D plan-view and depth cross-section maps.
6. **Continuous Utility Route Reconstruction (`Feature A`)** — Associates compatible detections across ordered scans while flagging uncertain links and missing intermediate sections without fabricating connections.
7. **Simulated vs Real GPR Evaluation (`Feature B`)** — Separate Precision, Recall, F1, and mAP@50 tracking with Sim-to-Real domain-gap analysis.
8. **Smart Excavation Risk Planner (`Feature C`)** — Transparent rule engine computing 3D clearances, `LOW / MEDIUM / HIGH` warnings, safety recommendations, and explicit decision-support disclaimer.
9. **Interactive 3D Underground Visualization (`Feature D`)** — Rotatable 3D scene with utility routes, calibration status labels, and excavation prism wireframe.
10. **GPR Scan Quality Analyzer (`Feature E`)** — Explainable 0–100 score from SNR, contrast, sharpness, horizontal banding, and clipping.
11. **Explainable AI (`Feature F`)** — YOLO11 backbone feature activation heatmaps, hyperbola symmetry support scores, and low-confidence review flags.
12. **PDF Engineering Report (`Feature G`)** — Multi-section PDF download with imagery, depth tables, maps, risk summary, and evaluation metrics.
13. **Grounded AI Project Assistant (`Feature H`)** — Queries live SQLite records only; never fabricates results.
14. **GPS Survey Mapping (`Feature I`)** — CSV or manual GPS endpoint entry; never generates fake coordinates.
15. **Detection Verification (`Feature J`)** — Confirm, Reject, or Correct detections with an immutable `verification_history` audit table.

---

## CLI Training & Dataset Scripts

```powershell
# Generate Simulated GPR dataset (YOLO11 format) + sample corridor scans
python scripts/generate_simulated_gpr_dataset.py --train 80 --val 24

# Train & validate YOLO11 on the dataset
python scripts/train_yolo11.py --epochs 25 --output subsurface_yolo11_sim_gpr.pt
```
