"""SUBSURFACE AI — Underground Utility Detection, Mapping & Excavation Safety Platform."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from subsurface.acquisition import ingest_gpr_scan_files_detailed, validate_and_decode_uploaded_image
from subsurface.assistant import answer_project_question
from subsurface.camera import (
    CAMERA_SCOPE_NOTICE,
    open_camera_stream,
    probe_camera_devices,
    read_camera_frame_rgb,
    release_camera_stream,
    save_camera_capture,
)
from subsurface.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    SAMPLE_SCANS_DIR,
    SIMULATED_DATASET_DIR,
    SOIL_PRESETS,
    THEME,
    UPLOADS_DIR,
    UTILITY_CLASSES,
    UTILITY_METADATA,
    ensure_directories,
)
from subsurface.database import DatabaseManager
from subsurface.detector import (
    discover_trained_models,
    is_ultralytics_available,
    predict_with_xai,
    render_detections_overlay,
    train_yolo11_gpr,
    validate_gpr_checkpoint,
    validate_yolo11_gpr,
)
from subsurface.evaluation import evaluate_predictions_against_ground_truth, explain_sim_vs_real_gap
from subsurface.pdf_report import generate_engineering_pdf_report
from subsurface.physics import (
    calibrate_velocity_from_known_target,
    compute_detection_physics,
    interpolate_gps_along_scan,
    velocity_from_permittivity,
)
from subsurface.preprocessing import PreprocessConfig, load_image_rgb, preprocess_gpr_image, save_image_rgb
from subsurface.quality import analyze_scan_quality
from subsurface.risk_planner import DECISION_SUPPORT_DISCLAIMER, evaluate_excavation_risk
from subsurface.route_reconstruction import reconstruct_utility_routes
from subsurface.synthetic_gpr import create_sample_corridor_scans, create_simulated_yolo_dataset
from subsurface.visualization import (
    build_2d_utility_map,
    build_3d_underground_scene,
    build_depth_profile_chart,
    build_gps_survey_map,
    build_sim_vs_real_chart,
)

# ---------------------------------------------------------------------------
# Page Setup & Dark Navy Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SUBSURFACE AI | Underground Utility Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background: radial-gradient(circle at top right, #0D1F3C 0%, {THEME["bg_primary"]} 58%);
        color: {THEME["text_primary"]};
    }}
    section[data-testid="stSidebar"] {{
        background-color: #091528;
        border-right: 1px solid {THEME["border"]};
    }}
    .subsurface-hero {{
        background: linear-gradient(135deg, #0F2342 0%, #09182E 100%);
        border: 1px solid {THEME["border"]};
        border-left: 4px solid {THEME["accent"]};
        border-radius: 10px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 1rem;
    }}
    .subsurface-card {{
        background-color: {THEME["bg_secondary"]};
        border: 1px solid {THEME["border"]};
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }}
    .badge {{
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
    }}
    .badge-ok {{ background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid #10B981; }}
    .badge-warn {{ background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid #F59E0B; }}
    .badge-danger {{ background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid #EF4444; }}
    .badge-info {{ background: rgba(56, 189, 248, 0.18); color: #38BDF8; border: 1px solid #38BDF8; }}
    div[data-testid="stMetric"] {{
        background-color: {THEME["bg_secondary"]};
        border: 1px solid {THEME["border"]};
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_db() -> DatabaseManager:
    ensure_directories()
    return DatabaseManager()


db = get_db()

if "active_model_path" not in st.session_state:
    st.session_state["active_model_path"] = ""
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "last_xai" not in st.session_state:
    st.session_state["last_xai"] = {}
if "camera_streaming" not in st.session_state:
    st.session_state["camera_streaming"] = False
if "camera_handle" not in st.session_state:
    st.session_state["camera_handle"] = None
if "camera_index" not in st.session_state:
    st.session_state["camera_index"] = 0
if "camera_probe" not in st.session_state:
    st.session_state["camera_probe"] = None
if "camera_status_msg" not in st.session_state:
    st.session_state["camera_status_msg"] = "Camera stopped."
if "latest_camera_frame" not in st.session_state:
    st.session_state["latest_camera_frame"] = None
if "latest_camera_capture" not in st.session_state:
    st.session_state["latest_camera_capture"] = None
if "gpr_upload_key" not in st.session_state:
    st.session_state["gpr_upload_key"] = 0
if "upload_feedback" not in st.session_state:
    st.session_state["upload_feedback"] = None


def _recompute_scan_detections_physics(scan_id: int) -> None:
    """Recalculate depth, horizontal position, and GPS projections when scan calibration or GPS changes."""
    sc = db.get_scan(scan_id)
    if not sc:
        return
    dets = db.list_detections_for_scan(scan_id, include_rejected=True)
    for d in dets:
        phys = compute_detection_physics(
            bbox=(d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]),
            image_width_px=sc["width_px"],
            image_height_px=sc["height_px"],
            scan_length_m=sc["scan_length_m"],
            time_window_ns=sc["time_window_ns"],
            time_zero_ns=sc["time_zero_ns"],
            velocity_m_per_ns=sc["velocity_m_per_ns"],
            is_calibrated=sc["is_calibrated"],
            survey_line_y_m=sc["survey_line_y_m"],
        )
        lat, lon = interpolate_gps_along_scan(
            phys["horizontal_pos_m"],
            sc["scan_length_m"],
            sc.get("gps_start_lat"),
            sc.get("gps_start_lon"),
            sc.get("gps_end_lat"),
            sc.get("gps_end_lon"),
        )
        db.update_detection_geometry(
            detection_id=d["id"],
            horizontal_pos_m=float(phys["horizontal_pos_m"]),
            survey_y_m=float(phys["survey_y_m"]),
            travel_time_ns=float(phys["travel_time_ns"]),
            estimated_depth_m=float(phys["estimated_depth_m"]),
            depth_uncertainty_m=float(phys["depth_uncertainty_m"]),
            is_calibrated=bool(sc["is_calibrated"]),
            gps_lat=lat,
            gps_lon=lon,
        )


# ---------------------------------------------------------------------------
# Sidebar: Workspace, Model Status & Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📡 SUBSURFACE AI")
    st.caption("GPR Utility Intelligence & Excavation Safety")

    projects = db.list_projects()
    proj_names = [p["name"] for p in projects]
    sel_proj_name = st.selectbox("Active Survey Project", proj_names)
    active_project = next(p for p in projects if p["name"] == sel_proj_name)
    project_id = int(active_project["id"])

    with st.expander("Create New Project"):
        new_p_name = st.text_input("Project Name", placeholder="Corridor B Survey")
        new_p_loc = st.text_input("Site Location", placeholder="Sector 4 Main Road")
        if st.button("Create Project", use_container_width=True):
            if new_p_name.strip():
                try:
                    db.create_project(new_p_name.strip(), new_p_loc.strip())
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not create project: {exc}")

    st.divider()
    nav_page = st.radio(
        "Platform Modules",
        [
            "1. Scan Upload & Quality",
            "2. Preprocessing Studio",
            "3. AI Detection & Verification",
            "4. Depth, Routes & 3D Map",
            "5. Smart Excavation Risk",
            "6. GPS Survey Mapping",
            "7. Sim vs Real Evaluation",
            "8. PDF Report & AI Assistant",
            "9. Live Camera (OpenCV)",
        ],
    )

    st.divider()
    trained_models = discover_trained_models()
    if trained_models:
        model_opts = {m["name"]: m["path"] for m in trained_models}
        default_idx = 0
        if st.session_state["active_model_path"] in model_opts.values():
            default_idx = list(model_opts.values()).index(st.session_state["active_model_path"])
        chosen_name = st.selectbox("GPR YOLO11 Model", list(model_opts.keys()), index=default_idx)
        st.session_state["active_model_path"] = model_opts[chosen_name]
        st.markdown('<span class="badge badge-ok">GPR Model Ready</span>', unsafe_allow_html=True)
    else:
        st.session_state["active_model_path"] = ""
        st.markdown('<span class="badge badge-warn">No GPR Model Loaded</span>', unsafe_allow_html=True)
        st.caption("Configure or train YOLO11 in Module 3.")

# Release active OpenCV camera handle cleanly when navigating away from Module 9
if nav_page != "9. Live Camera (OpenCV)" and st.session_state.get("camera_handle") is not None:
    release_camera_stream(st.session_state["camera_handle"])
    st.session_state["camera_handle"] = None
    st.session_state["camera_streaming"] = False
    st.session_state["camera_status_msg"] = "Camera released when switching modules."

# Load live project records from SQLite
scans = db.list_scans(project_id)
detections = db.list_detections_for_project(project_id, include_rejected=False)
all_detections_incl_rej = db.list_detections_for_project(project_id, include_rejected=True)
evaluations = db.list_evaluations()
risk_history = db.list_risk_assessments(project_id)
latest_risk = (
    {
        "overall_risk": risk_history[0]["overall_risk"],
        "excavation_zone": {
            "x_min_m": risk_history[0]["x_min_m"],
            "x_max_m": risk_history[0]["x_max_m"],
            "y_min_m": risk_history[0]["y_min_m"],
            "y_max_m": risk_history[0]["y_max_m"],
            "depth_m": risk_history[0]["excavation_depth_m"],
            "safety_buffer_m": risk_history[0]["buffer_m"],
        },
        "conflicts": risk_history[0]["conflicts"],
        "recommendations": risk_history[0]["recommendations"],
        "disclaimer": DECISION_SUPPORT_DISCLAIMER,
    }
    if risk_history
    else None
)

# Header Banner + Live KPI Strip
st.markdown(
    f"""
    <div class="subsurface-hero">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
                <h2 style="margin:0; color:#F8FAFC;">SUBSURFACE AI</h2>
                <div style="color:#94A3B8; font-size:0.9rem;">
                    Project: <strong style="color:#38BDF8;">{active_project["name"]}</strong>
                    {f" · {active_project['location']}" if active_project.get("location") else ""}
                </div>
            </div>
            <div>
                <span class="badge badge-info">Water · Drainage · Electrical · Telecom</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("GPR Scans", len(scans))
k2.metric("Active Utilities", len(detections))
k3.metric("Calibrated Scans", f"{sum(1 for s in scans if s['is_calibrated'])}/{len(scans)}")
route_preview = reconstruct_utility_routes(scans, detections)
k4.metric("Reconstructed Routes", route_preview["summary"]["total_routes"])
k5.metric("Excavation Risk", latest_risk["overall_risk"] if latest_risk else "Pending")


# ---------------------------------------------------------------------------
# MODULE 1 & FEATURE E: GPR Image Upload & Scan Quality Analyzer
# ---------------------------------------------------------------------------
if nav_page == "1. Scan Upload & Quality":
    st.subheader("Module 1 & Feature E: GPR B-Scan Upload & Quality Analyzer")

    col_u1, col_u2 = st.columns([1.4, 1.0])
    with col_u1:
        with st.container(border=True):
            st.markdown("#### Upload GPR B-Scan Images")
            st.caption("Upload genuine GPR radargram B-scans (PNG, JPG, JPEG; max 50 MB each). Ordinary photographs should not be used as GPR scans.")

            feedback = st.session_state.get("upload_feedback")
            if feedback:
                if feedback.get("saved"):
                    names_str = ", ".join(item["scan_name"] for item in feedback["saved"])
                    st.success(f"Saved {len(feedback['saved'])} GPR scan(s) with automated quality analysis: {names_str}")
                for dup in feedback.get("duplicates", []):
                    st.warning(f"Duplicate skipped — {dup['filename']}: {dup['reason']}")
                for err in feedback.get("errors", []):
                    st.error(f"Rejected — {err['filename']}: {err['error']}")
                st.session_state["upload_feedback"] = None

            dataset_tag = st.radio(
                "Dataset Origin Classification",
                ["real", "simulated"],
                horizontal=True,
                help="Used to separate Real vs Simulated GPR performance in Module 7.",
            )
            uploaded_files = st.file_uploader(
                "Select one or more GPR B-scan images (PNG, JPG, JPEG)",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                key=f"gpr_uploader_{st.session_state['gpr_upload_key']}",
            )
            c_up1, c_up2, c_up3 = st.columns(3)
            default_line_y = c_up1.number_input("Starting Line Y (m)", min_value=0.0, value=float(len(scans) * 2.0), step=0.5)
            line_spacing = c_up2.number_input("Line Spacing (m)", min_value=0.0, value=2.0, step=0.5)
            default_scan_len = c_up3.number_input("Scan Length (m)", min_value=0.5, max_value=200.0, value=10.0, step=0.5)

            if uploaded_files:
                staged_valid: List[Dict[str, Any]] = []
                seen_batch_hashes = set()
                for uf in uploaded_files:
                    decoded = validate_and_decode_uploaded_image(uf)
                    if not decoded["valid"]:
                        st.error(f"{decoded['filename']}: {decoded['error']}")
                        continue
                    f_hash = decoded["file_hash"]
                    if f_hash in seen_batch_hashes:
                        st.warning(f"Duplicate in selection — {decoded['filename']} (skipped).")
                        continue
                    dup_row = db.find_duplicate_scan(project_id, f_hash)
                    if dup_row is not None:
                        st.warning(f"Duplicate upload — {decoded['filename']} already exists in project as '{dup_row['scan_name']}' (Scan #{dup_row['id']}).")
                        continue
                    seen_batch_hashes.add(f_hash)
                    staged_valid.append(decoded)

                if staged_valid:
                    st.markdown(f"**Uploaded Scan Preview ({len(staged_valid)} valid)**")
                    prev_cols = st.columns(min(3, len(staged_valid)))
                    for idx, item in enumerate(staged_valid):
                        size_kb = item["size_bytes"] / 1024.0
                        resize_note = " · resized" if item["was_resized"] else ""
                        prev_cols[idx % len(prev_cols)].image(
                            item["rgb"],
                            caption=f"{item['filename']} ({item['format']}, {item['width_px']}x{item['height_px']} px, {size_kb:.0f} KB{resize_note})",
                            use_container_width=True,
                        )

                    if st.button("Save Uploaded Scans to Project", type="primary", use_container_width=True):
                        ingest_res = ingest_gpr_scan_files_detailed(
                            db=db,
                            project_id=project_id,
                            uploaded_files=uploaded_files,
                            dataset_type=dataset_tag,
                            starting_line_y_m=default_line_y,
                            line_spacing_m=line_spacing,
                            scan_length_m=default_scan_len,
                        )
                        st.session_state["upload_feedback"] = ingest_res
                        if ingest_res["saved"]:
                            st.session_state["gpr_upload_key"] += 1
                        st.rerun()
                else:
                    st.info("No new valid GPR images ready to save.")

    with col_u2:
        with st.container(border=True):
            st.markdown("#### Simulated Demo Corridor (Academic Testing)")
            st.info(
                "Generates 4 physics-simulated GPR B-scans (explicitly tagged **SIMULATED**) with "
                "parallel transects and matching CSV coordinates so you can test preprocessing, "
                "quality scoring, route reconstruction, 3D mapping, and risk planning."
            )
            if st.button("Load Simulated Corridor Sample Scans", use_container_width=True):
                info = create_sample_corridor_scans(SAMPLE_SCANS_DIR)
                existing_names = {s["scan_name"] for s in scans}
                loaded = 0
                for idx, sc_item in enumerate(info["scans"], start=1):
                    if sc_item["scan_name"] in existing_names:
                        continue
                    arr = load_image_rgb(sc_item["path"])
                    q_res = analyze_scan_quality(arr)
                    db.add_scan(
                        project_id=project_id,
                        scan_name=sc_item["scan_name"],
                        original_path=sc_item["path"],
                        width_px=arr.shape[1],
                        height_px=arr.shape[0],
                        dataset_type="simulated",
                        scan_order=len(scans) + loaded + 1,
                        survey_line_y_m=sc_item["survey_line_y_m"],
                        scan_length_m=10.0,
                        time_window_ns=60.0,
                        time_zero_ns=2.0,
                        soil_type="Moist Loam Soil (eps_r = 12.0)",
                        soil_permittivity=12.0,
                        velocity_m_per_ns=velocity_from_permittivity(12.0),
                        is_calibrated=False,
                        quality_score=q_res["overall_score"],
                        quality_grade=q_res["grade"],
                        quality_details=q_res,
                        notes="Physics-simulated corridor B-scan (not real field data).",
                    )
                    loaded += 1
                st.success(f"Loaded {loaded} simulated corridor scan(s). GPS CSV saved at `{info['gps_csv']}`.")
                st.rerun()

    st.divider()
    if not scans:
        st.info("No scans in this project yet. Upload GPR B-scan images above.")
    else:
        st.markdown("#### Scan History & Quality Inspection")
        hist_df = pd.DataFrame(
            [
                {
                    "ID": s["id"],
                    "Scan Name": s["scan_name"],
                    "Origin": s["dataset_type"].upper(),
                    "Resolution": f"{s['width_px']}x{s['height_px']}",
                    "Line Y (m)": s["survey_line_y_m"],
                    "Calibrated": "Yes" if s["is_calibrated"] else "NO",
                    "Quality Score": s.get("quality_score"),
                    "Grade": s.get("quality_grade"),
                    "GPS": "Yes" if s.get("gps_start_lat") is not None else "None",
                    "Created": s["created_at"],
                }
                for s in scans
            ]
        )
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        sel_id = st.selectbox("Inspect Scan Quality & Original Image", [s["id"] for s in scans], format_func=lambda i: next(s["scan_name"] for s in scans if s["id"] == i))
        sel_scan = next(s for s in scans if s["id"] == sel_id)
        if not Path(sel_scan["original_path"]).exists():
            st.error(f"Scan image file missing on disk: `{sel_scan['original_path']}`")
            if st.button("Delete Missing Scan Record", type="secondary"):
                db.delete_scan(sel_id)
                st.rerun()
        else:
            img_rgb = load_image_rgb(sel_scan["original_path"])
            q_details = sel_scan.get("quality_details") or analyze_scan_quality(img_rgb)

            c1, c2 = st.columns([1.2, 1.0])
            with c1:
                st.image(img_rgb, caption=f"Original GPR B-Scan: {sel_scan['scan_name']} [{sel_scan['dataset_type'].upper()}]", use_container_width=True)
            with c2:
                grade = q_details["grade"]
                badge_cls = "badge-ok" if grade == "Good" else ("badge-warn" if grade == "Fair" else "badge-danger")
                st.markdown(
                    f"#### Quality Score: {q_details['overall_score']}/100 <span class='badge {badge_cls}'>{grade}</span>",
                    unsafe_allow_html=True,
                )
                sub = q_details.get("subscores", {})
                q_fig = go.Figure(
                    go.Bar(
                        x=list(sub.values()),
                        y=list(sub.keys()),
                        orientation="h",
                        marker_color="#38BDF8",
                    )
                )
                q_fig.update_layout(
                    height=240,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor=THEME["bg_secondary"],
                    plot_bgcolor=THEME["bg_primary"],
                    font=dict(color=THEME["text_primary"]),
                    xaxis=dict(range=[0, 100]),
                )
                st.plotly_chart(q_fig, use_container_width=True)
                st.caption(
                    f"SNR: {q_details.get('snr_db')} dB | Dynamic Range: {q_details.get('dynamic_range')} | "
                    f"Banding Ratio: {q_details.get('banding_ratio')}"
                )
                for sug in q_details.get("suggestions", []):
                    st.write(f"- {sug}")

                if st.button("Delete Selected Scan", type="secondary"):
                    db.delete_scan(sel_id)
                    st.rerun()


# ---------------------------------------------------------------------------
# MODULE 2: Image Preprocessing Studio
# ---------------------------------------------------------------------------
elif nav_page == "2. Preprocessing Studio":
    st.subheader("Module 2: GPR B-Scan Preprocessing Studio")
    if not scans:
        st.warning("Upload at least one GPR scan in Module 1 first.")
    else:
        sel_id = st.selectbox("Select Scan to Preprocess", [s["id"] for s in scans], format_func=lambda i: next(s["scan_name"] for s in scans if s["id"] == i))
        sc = next(s for s in scans if s["id"] == sel_id)
        orig_rgb = load_image_rgb(sc["original_path"])

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            bg_rem = st.checkbox("Background Removal", value=True)
            bg_method = st.selectbox("Background Method", ["mean_trace", "median_trace"], disabled=not bg_rem)
        with p2:
            denoise_method = st.selectbox("Noise Reduction", ["bilateral", "median", "gaussian", "none"])
            denoise_k = st.slider("Filter Kernel / Diameter", 3, 11, 5, step=2)
        with p3:
            time_gain = st.checkbox("Depth Time-Gain", value=True)
            gain_factor = st.slider("Time-Gain Multiplier", 1.0, 3.0, 1.6, 0.1, disabled=not time_gain)
        with p4:
            clahe_on = st.checkbox("CLAHE Contrast", value=True)
            clahe_clip = st.slider("CLAHE Clip Limit", 1.0, 5.0, 2.5, 0.2, disabled=not clahe_on)
            norm_out = st.checkbox("Normalize [0-255]", value=True)

        cfg = PreprocessConfig(
            background_removal=bg_rem,
            background_method=bg_method,
            denoise_method=denoise_method,
            denoise_strength=denoise_k,
            apply_time_gain=time_gain,
            time_gain_factor=gain_factor,
            apply_clahe=clahe_on,
            clahe_clip_limit=clahe_clip,
            normalize_output=norm_out,
        )
        proc_rgb, stats = preprocess_gpr_image(orig_rgb, cfg)

        c_orig, c_proc = st.columns(2)
        c_orig.image(orig_rgb, caption=f"Original ({sc['scan_name']}) | Mean={stats['input_mean']}, Std={stats['input_std']}", use_container_width=True)
        c_proc.image(proc_rgb, caption=f"Preprocessed Output | Mean={stats['output_mean']}, Std={stats['output_std']}", use_container_width=True)

        if not stats["opencv_active"]:
            st.warning("OpenCV (`cv2`) is not currently installed in this environment; using NumPy fallback. Install `opencv-python` for full CLAHE & bilateral filtering.")

        q_after = analyze_scan_quality(proc_rgb)
        st.info(
            f"Quality Comparison — Original: **{sc.get('quality_score', 'N/A')}** -> "
            f"Preprocessed: **{q_after['overall_score']}/100 ({q_after['grade']})**"
        )

        if st.button("Save Preprocessed Image to Scan Record", type="primary"):
            out_path = PROCESSED_DIR / f"proc_{sc['id']}_{Path(sc['original_path']).stem}.png"
            save_image_rgb(proc_rgb, out_path)
            db.update_scan_preprocessing(sc["id"], str(out_path), cfg.to_dict())
            st.success("Preprocessed image saved and linked to scan history.")
            st.rerun()


# ---------------------------------------------------------------------------
# MODULE 3 + FEATURE F + FEATURE J: AI Detection, Model Setup, XAI & Verification
# ---------------------------------------------------------------------------
elif nav_page == "3. AI Detection & Verification":
    st.subheader("Module 3, F & J: YOLO11 Detection, Explainable AI & Verification")

    yolo_ok, yolo_status = is_ultralytics_available()
    if not yolo_ok:
        st.error(f"YOLO11 / PyTorch runtime is not installed yet: `{yolo_status}`. Install dependencies with `pip install -r requirements.txt` on Python 3.14.")

    # Model Setup & Training Screen (always accessible; mandatory notice when no GPR model exists)
    if not st.session_state["active_model_path"]:
        st.warning(
            "**No GPR-trained YOLO11 model is currently available.** Generic COCO pretrained weights "
            "(e.g. `yolo11n.pt`) cannot detect underground pipes or cables, so **no fake predictions will be generated**. "
            "Set up a GPR model below, or add manual annotations in the Verification section."
        )

    with st.expander("YOLO11 GPR Model Setup, Upload & Training", expanded=not bool(st.session_state["active_model_path"])):
        tab_m1, tab_m2, tab_m3 = st.tabs(["Train on Simulated GPR Dataset", "Train on Custom Real/YOLO Dataset", "Upload Trained .pt Checkpoint"])

        with tab_m1:
            st.write("Generate a physics-informed Simulated GPR B-scan dataset and train a real YOLO11 detector for the 4 utility classes.")
            c_tr1, c_tr2, c_tr3 = st.columns(3)
            n_train = c_tr1.number_input("Simulated Train Images", 20, 400, 60, step=10)
            n_val = c_tr2.number_input("Simulated Val Images", 8, 120, 18, step=6)
            epochs = c_tr3.number_input("Training Epochs", 3, 100, 15, step=5)
            out_ckpt_name = st.text_input("Checkpoint Filename", value="subsurface_yolo11_sim_gpr.pt")

            if st.button("Generate Dataset & Train YOLO11", type="primary", disabled=not yolo_ok):
                with st.spinner("Generating simulated GPR B-scans and training YOLO11..."):
                    yaml_p = create_simulated_yolo_dataset(SIMULATED_DATASET_DIR, num_train=int(n_train), num_val=int(n_val))
                    res = train_yolo11_gpr(
                        data_yaml=yaml_p,
                        epochs=int(epochs),
                        output_filename=out_ckpt_name,
                        model_origin="simulated_gpr",
                    )
                    m = res["metrics"]
                    db.add_evaluation(
                        model_name=out_ckpt_name,
                        model_origin="simulated_gpr",
                        dataset_type="simulated",
                        dataset_name="Simulated GPR Val Split",
                        precision_score=m["precision"],
                        recall_score=m["recall"],
                        f1_score=m["f1"],
                        map50=m["map50"],
                        map50_95=m["map50_95"],
                        per_class=m["per_class"],
                        notes=f"Trained {epochs} epochs on {n_train} simulated B-scans.",
                    )
                    st.session_state["active_model_path"] = res["model_path"]
                st.success(f"Model trained and saved! Val F1={m['f1']:.3f}, mAP@50={m['map50']:.3f}")
                st.rerun()

        with tab_m2:
            custom_yaml = st.text_input("Path to YOLO11 `data.yaml`", placeholder="G:/datasets/real_gpr/data.yaml")
            c_origin = st.selectbox("Dataset Origin", ["real_gpr", "custom_gpr", "simulated_gpr"])
            c_epochs = st.number_input("Epochs", 5, 200, 30, key="custom_epochs")
            c_out = st.text_input("Output Checkpoint Name", value="subsurface_yolo11_real_gpr.pt")
            if st.button("Train YOLO11 on Custom Dataset", disabled=not yolo_ok):
                if not custom_yaml or not Path(custom_yaml).exists():
                    st.error("Please provide a valid path to `data.yaml`.")
                else:
                    with st.spinner("Training YOLO11 on custom GPR dataset..."):
                        res = train_yolo11_gpr(
                            data_yaml=custom_yaml,
                            epochs=int(c_epochs),
                            output_filename=c_out,
                            model_origin=c_origin,
                        )
                        m = res["metrics"]
                        db.add_evaluation(
                            model_name=c_out,
                            model_origin=c_origin,
                            dataset_type="real" if c_origin == "real_gpr" else "simulated",
                            dataset_name=Path(custom_yaml).parent.name,
                            precision_score=m["precision"],
                            recall_score=m["recall"],
                            f1_score=m["f1"],
                            map50=m["map50"],
                            map50_95=m["map50_95"],
                            per_class=m["per_class"],
                        )
                        st.session_state["active_model_path"] = res["model_path"]
                    st.success(f"Trained & validated! mAP@50={m['map50']:.3f}")
                    st.rerun()

        with tab_m3:
            pt_upload = st.file_uploader("Upload GPR-trained YOLO11 `.pt` weights", type=["pt"])
            if pt_upload and st.button("Validate & Register Checkpoint"):
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                dest = MODELS_DIR / pt_upload.name
                dest.write_bytes(pt_upload.getbuffer())
                ok_v, msg_v, _ = validate_gpr_checkpoint(dest)
                if ok_v:
                    st.session_state["active_model_path"] = str(dest)
                    st.success(msg_v)
                    st.rerun()
                else:
                    dest.unlink(missing_ok=True)
                    st.error(msg_v)

    if scans:
        st.divider()
        sel_id = st.selectbox("Select Scan for Detection & Verification", [s["id"] for s in scans], format_func=lambda i: next(s["scan_name"] for s in scans if s["id"] == i))
        sc = next(s for s in scans if s["id"] == sel_id)

        use_processed = bool(sc.get("processed_path") and Path(sc["processed_path"]).exists())
        img_source_choice = st.radio(
            "Input Image for Detection",
            ["Preprocessed (Recommended)" if use_processed else "Original (Preprocessed not saved yet)", "Original"],
            horizontal=True,
        )
        target_img_path = sc["processed_path"] if (use_processed and "Preprocessed" in img_source_choice) else sc["original_path"]
        active_img = load_image_rgb(target_img_path)

        if st.session_state["active_model_path"]:
            c_inf1, c_inf2, c_inf3 = st.columns(3)
            conf_thr = c_inf1.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
            rev_thr = c_inf2.slider("Uncertain Review Threshold", 0.25, 0.85, 0.50, 0.05)
            show_xai = c_inf3.checkbox("Overlay XAI Activation Map", value=True)

            if st.button("Run YOLO11 Detection + Explainable AI", type="primary"):
                with st.spinner("Running YOLO11 inference and extracting backbone activation saliency..."):
                    pred_out = predict_with_xai(
                        st.session_state["active_model_path"],
                        active_img,
                        conf_threshold=conf_thr,
                        review_threshold=rev_thr,
                    )
                db.clear_ai_detections_for_scan(sc["id"])
                for det in pred_out["detections"]:
                    x1, y1, x2, y2 = det["bbox"]
                    phys = compute_detection_physics(
                        bbox=(x1, y1, x2, y2),
                        image_width_px=sc["width_px"],
                        image_height_px=sc["height_px"],
                        scan_length_m=sc["scan_length_m"],
                        time_window_ns=sc["time_window_ns"],
                        time_zero_ns=sc["time_zero_ns"],
                        velocity_m_per_ns=sc["velocity_m_per_ns"],
                        is_calibrated=sc["is_calibrated"],
                        survey_line_y_m=sc["survey_line_y_m"],
                    )
                    lat, lon = interpolate_gps_along_scan(
                        phys["horizontal_pos_m"],
                        sc["scan_length_m"],
                        sc.get("gps_start_lat"),
                        sc.get("gps_start_lon"),
                        sc.get("gps_end_lat"),
                        sc.get("gps_end_lon"),
                    )
                    db.add_detection(
                        {
                            "scan_id": sc["id"],
                            "utility_class": det["utility_class"],
                            "confidence": det["confidence"],
                            "bbox_x1": x1,
                            "bbox_y1": y1,
                            "bbox_x2": x2,
                            "bbox_y2": y2,
                            **phys,
                            "source": "yolo11",
                            "model_name": Path(st.session_state["active_model_path"]).name,
                            "verification_status": "pending",
                            "verification_notes": f"Hyperbola support={det['hyperbola_support']} | {det['review_reason']}",
                            "gps_lat": lat,
                            "gps_lon": lon,
                        }
                    )
                st.session_state["last_xai"][sc["id"]] = pred_out["xai_heatmap"]
                st.success(f"Detected {len(pred_out['detections'])} utility reflection(s).")
                st.rerun()
        else:
            show_xai = False

        # Display current scan detections + XAI overlay
        scan_dets = db.list_detections_for_scan(sc["id"], include_rejected=True)
        xai_map = st.session_state["last_xai"].get(sc["id"]) if show_xai else None
        overlay_img = render_detections_overlay(active_img, scan_dets, xai_heatmap=xai_map)
        st.image(
            overlay_img,
            caption=f"Detections & XAI Saliency Overlay — {sc['scan_name']}",
            use_container_width=True,
        )

        # Feature J: Detection Verification & Manual Annotation
        col_v1, col_v2 = st.columns([1.3, 1.0])
        with col_v1:
            st.markdown("#### Feature J: Detection Verification & Correction")
            if not scan_dets:
                st.info("No detections recorded for this scan yet.")
            else:
                for d in scan_dets:
                    status = d["verification_status"]
                    st_lbl = f"#{d['id']} | {d['utility_class']} | conf={d['confidence']:.2f} | depth={d['estimated_depth_m']:.2f}m | [{status.upper()}]"
                    with st.expander(st_lbl):
                        st.caption(d.get("verification_notes", ""))
                        vc1, vc2, vc3 = st.columns(3)
                        new_cls = vc1.selectbox(
                            "Utility Class",
                            UTILITY_CLASSES,
                            index=UTILITY_CLASSES.index(d["utility_class"]),
                            key=f"cls_{d['id']}",
                        )
                        reviewer = vc2.text_input("Reviewer", value="Engineer", key=f"rev_{d['id']}")
                        notes = vc3.text_input("Verification Notes", value="", key=f"note_{d['id']}")

                        bc1, bc2, bc3, bc4 = st.columns(4)
                        nx1 = bc1.number_input("x1", value=float(d["bbox_x1"]), key=f"x1_{d['id']}")
                        ny1 = bc2.number_input("y1", value=float(d["bbox_y1"]), key=f"y1_{d['id']}")
                        nx2 = bc3.number_input("x2", value=float(d["bbox_x2"]), key=f"x2_{d['id']}")
                        ny2 = bc4.number_input("y2", value=float(d["bbox_y2"]), key=f"y2_{d['id']}")

                        ac1, ac2, ac3 = st.columns(3)
                        if ac1.button("Confirm", key=f"conf_{d['id']}", use_container_width=True):
                            db.verify_detection(d["id"], "confirm", reviewer=reviewer, notes=notes)
                            st.rerun()
                        if ac2.button("Save Correction", key=f"corr_{d['id']}", type="primary", use_container_width=True):
                            phys_upd = compute_detection_physics(
                                (nx1, ny1, nx2, ny2),
                                sc["width_px"],
                                sc["height_px"],
                                sc["scan_length_m"],
                                sc["time_window_ns"],
                                sc["time_zero_ns"],
                                sc["velocity_m_per_ns"],
                                sc["is_calibrated"],
                                sc["survey_line_y_m"],
                            )
                            db.verify_detection(
                                d["id"],
                                "correct",
                                new_class=new_cls,
                                new_bbox=[nx1, ny1, nx2, ny2],
                                reviewer=reviewer,
                                notes=notes,
                                updated_physics=phys_upd,
                            )
                            st.rerun()
                        if ac3.button("Reject", key=f"rej_{d['id']}", use_container_width=True):
                            db.verify_detection(d["id"], "reject", reviewer=reviewer, notes=notes)
                            st.rerun()

        with col_v2:
            st.markdown("#### Manual Utility Box Entry")
            st.caption("Manually mark a utility hyperbola (saved as verified ground-truth/manual pick).")
            m_cls = st.selectbox("Class", UTILITY_CLASSES, key="man_cls")
            mc1, mc2 = st.columns(2)
            mx1 = mc1.number_input("x1 (px)", 0.0, float(sc["width_px"]), float(sc["width_px"] * 0.2))
            my1 = mc2.number_input("y1 (px)", 0.0, float(sc["height_px"]), float(sc["height_px"] * 0.25))
            mx2 = mc1.number_input("x2 (px)", 0.0, float(sc["width_px"]), float(sc["width_px"] * 0.35))
            my2 = mc2.number_input("y2 (px)", 0.0, float(sc["height_px"]), float(sc["height_px"] * 0.45))
            if st.button("Add Manual Verified Detection", use_container_width=True):
                if mx2 > mx1 and my2 > my1:
                    phys = compute_detection_physics(
                        (mx1, my1, mx2, my2),
                        sc["width_px"],
                        sc["height_px"],
                        sc["scan_length_m"],
                        sc["time_window_ns"],
                        sc["time_zero_ns"],
                        sc["velocity_m_per_ns"],
                        sc["is_calibrated"],
                        sc["survey_line_y_m"],
                    )
                    lat, lon = interpolate_gps_along_scan(
                        phys["horizontal_pos_m"],
                        sc["scan_length_m"],
                        sc.get("gps_start_lat"),
                        sc.get("gps_start_lon"),
                        sc.get("gps_end_lat"),
                        sc.get("gps_end_lon"),
                    )
                    db.add_detection(
                        {
                            "scan_id": sc["id"],
                            "utility_class": m_cls,
                            "confidence": 1.0,
                            "bbox_x1": mx1,
                            "bbox_y1": my1,
                            "bbox_x2": mx2,
                            "bbox_y2": my2,
                            **phys,
                            "source": "manual",
                            "model_name": "Engineer Manual Pick",
                            "verification_status": "confirmed",
                            "verified_by": "Engineer",
                            "verification_notes": "Manually annotated in UI.",
                            "gps_lat": lat,
                            "gps_lon": lon,
                        }
                    )
                    st.rerun()
                else:
                    st.error("Ensure x2 > x1 and y2 > y1.")

            st.markdown("#### Correction Audit History")
            vh = db.list_verification_history(project_id)
            if vh:
                st.dataframe(
                    pd.DataFrame(vh)[["id", "scan_name", "action", "old_class", "new_class", "new_status", "reviewer", "created_at"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No verification actions logged yet.")


# ---------------------------------------------------------------------------
# MODULE 4 & 5 + FEATURE A & D: Calibration, Route Reconstruction, 2D & 3D Map
# ---------------------------------------------------------------------------
elif nav_page == "4. Depth, Routes & 3D Map":
    st.subheader("Modules 4 & 5 + Features A & D: Depth Calibration, Routes & 3D Map")
    if not scans:
        st.warning("Upload GPR scans in Module 1 first.")
    else:
        with st.expander("Module 4: GPR Depth & Position Calibration", expanded=True):
            sel_id = st.selectbox("Select Scan to Calibrate", [s["id"] for s in scans], format_func=lambda i: next(s["scan_name"] for s in scans if s["id"] == i))
            sc = next(s for s in scans if s["id"] == sel_id)

            c1, c2, c3 = st.columns(3)
            soil_keys = list(SOIL_PRESETS.keys())
            cur_soil_idx = soil_keys.index(sc["soil_type"]) if sc["soil_type"] in soil_keys else 0
            soil_choice = c1.selectbox("Soil Dielectric Preset", soil_keys, index=cur_soil_idx)
            preset_eps = SOIL_PRESETS[soil_choice].epsilon_r
            eps_val = c1.number_input("Relative Permittivity (eps_r)", 1.0, 40.0, float(sc["soil_permittivity"] if "Custom" in soil_choice else preset_eps), 0.5)
            vel_val = velocity_from_permittivity(eps_val)
            c1.caption(f"EM Wave Velocity: **{vel_val:.4f} m/ns**")

            scan_len = c2.number_input("Scan Length (m)", 0.5, 200.0, float(sc["scan_length_m"]), 0.5)
            t_win = c2.number_input("Time Window (ns)", 5.0, 300.0, float(sc["time_window_ns"]), 5.0)
            t_zero = c2.number_input("Time-Zero Offset t0 (ns)", 0.0, 30.0, float(sc["time_zero_ns"]), 0.5)

            line_y = c3.number_input("Survey Line Y (m)", -100.0, 500.0, float(sc["survey_line_y_m"]), 0.5)
            sc_order = c3.number_input("Scan Sequence Order", 1, 500, int(sc["scan_order"]), 1)
            mark_cal = c3.checkbox("Confirm Parameters as Calibrated", value=bool(sc["is_calibrated"]))

            with st.popover("Back-Calibrate Velocity from Known Target Depth"):
                kt_depth = st.number_input("Known Ground-Truth Depth (m)", 0.1, 10.0, 1.0, 0.05)
                kt_apex_y = st.number_input("Measured Apex Y (px)", 1.0, float(sc["height_px"]), float(sc["height_px"] * 0.35))
                if st.button("Compute Calibrated eps_r"):
                    cal = calibrate_velocity_from_known_target(kt_depth, kt_apex_y, sc["height_px"], t_win, t_zero)
                    st.info(f"Calculated Velocity = **{cal['velocity_m_per_ns']} m/ns** (eps_r = **{cal['soil_permittivity']}**)")

            if st.button("Save Calibration & Recompute Scan Depths", type="primary"):
                db.update_scan_calibration(
                    scan_id=sc["id"],
                    scan_length_m=scan_len,
                    time_window_ns=t_win,
                    time_zero_ns=t_zero,
                    soil_type=soil_choice,
                    soil_permittivity=eps_val,
                    velocity_m_per_ns=vel_val,
                    survey_line_y_m=line_y,
                    scan_order=int(sc_order),
                    is_calibrated=mark_cal,
                )
                _recompute_scan_detections_physics(sc["id"])
                st.success("Calibration saved and all detections updated.")
                st.rerun()

        # Reload updated detections
        detections = db.list_detections_for_project(project_id, include_rejected=False)
        uncal_count = sum(1 for d in detections if not d.get("is_calibrated"))
        if uncal_count > 0:
            st.warning(f"**{uncal_count} detection(s) are UNCALIBRATED** and marked as indicative only in maps and 3D views.")

        # Feature A: Route Reconstruction Parameters
        st.divider()
        st.markdown("#### Feature A: Continuous Utility Route Reconstruction")
        rc1, rc2, rc3 = st.columns(3)
        max_dx = rc1.slider("Max Lateral Jump Between Scans (m)", 0.3, 4.0, 1.5, 0.1)
        max_dz = rc2.slider("Max Depth Variation Between Scans (m)", 0.1, 1.5, 0.40, 0.05)
        min_c = rc3.slider("Min Confidence for Certain Link", 0.2, 0.9, 0.50, 0.05)

        route_res = reconstruct_utility_routes(scans, detections, max_dx, max_dz, min_c)
        sm = route_res["summary"]
        st.caption(
            f"Routes: **{sm['total_routes']}** | High-Confidence Segments: **{sm['certain_segments']}** | "
            f"Uncertain Links: **{sm['uncertain_segments']}** | Missing Sections: **{sm['missing_sections']}** | "
            f"Isolated Detections: **{sm['isolated_count']}**"
        )

        if route_res["missing_sections"]:
            for gap in route_res["missing_sections"]:
                st.warning(f"Missing Section ({gap['route_id']}): {gap['reason']}")

        t_2d, t_3d, t_tbl = st.tabs(["2D Plan & Depth Cross-Section", "Interactive 3D Underground Model", "Depth & Route Tables"])
        with t_2d:
            st.plotly_chart(
                build_2d_utility_map(scans, detections, route_res, latest_risk["excavation_zone"] if latest_risk else None),
                use_container_width=True,
            )
            st.plotly_chart(build_depth_profile_chart(detections), use_container_width=True)
        with t_3d:
            st.plotly_chart(
                build_3d_underground_scene(scans, detections, route_res, latest_risk["excavation_zone"] if latest_risk else None),
                use_container_width=True,
            )
        with t_tbl:
            if detections:
                det_df = pd.DataFrame(
                    [
                        {
                            "ID": d["id"],
                            "Scan": d["scan_name"],
                            "Utility": d["utility_class"],
                            "X (m)": d["horizontal_pos_m"],
                            "Line Y (m)": d["survey_y_m"],
                            "Time (ns)": d["travel_time_ns"],
                            "Depth (m)": d["estimated_depth_m"],
                            "Uncertainty (±m)": d["depth_uncertainty_m"],
                            "Calibrated": "Yes" if d["is_calibrated"] else "UNCALIBRATED",
                            "Confidence": d["confidence"],
                            "Status": d["verification_status"],
                        }
                        for d in detections
                    ]
                )
                st.dataframe(det_df, use_container_width=True, hide_index=True)
            else:
                st.info("No active detections to display.")


# ---------------------------------------------------------------------------
# FEATURE C: Smart Excavation Risk Planner
# ---------------------------------------------------------------------------
elif nav_page == "5. Smart Excavation Risk":
    st.subheader("Feature C: Smart Excavation Risk Planner")
    st.error(DECISION_SUPPORT_DISCLAIMER)

    with st.container(border=True):
        st.markdown("#### Define Proposed Excavation Envelope")
        e1, e2, e3 = st.columns(3)
        zone_name = e1.text_input("Excavation Zone Label", value="Trench Sector A")
        x_min = e1.number_input("X Start (m)", -50.0, 200.0, 1.8, 0.2)
        x_max = e1.number_input("X End (m)", -50.0, 200.0, 6.2, 0.2)

        y_min = e2.number_input("Y Start (m)", -50.0, 200.0, 0.0, 0.5)
        y_max = e2.number_input("Y End (m)", -50.0, 200.0, 4.5, 0.5)

        exc_depth = e3.number_input("Proposed Excavation Depth (m)", 0.2, 15.0, 1.2, 0.1)
        buf_m = e3.number_input("Safety Buffer Radius (m)", 0.2, 5.0, 1.0, 0.1)

        if st.button("Evaluate Excavation Risk", type="primary"):
            route_res = reconstruct_utility_routes(scans, detections)
            risk_res = evaluate_excavation_risk(
                detections=detections,
                x_min_m=x_min,
                x_max_m=x_max,
                y_min_m=y_min,
                y_max_m=y_max,
                excavation_depth_m=exc_depth,
                safety_buffer_m=buf_m,
                routes=route_res["routes"],
            )
            db.save_risk_assessment(
                project_id=project_id,
                zone_name=zone_name,
                x_min_m=x_min,
                x_max_m=x_max,
                y_min_m=y_min,
                y_max_m=y_max,
                excavation_depth_m=exc_depth,
                buffer_m=buf_m,
                overall_risk=risk_res["overall_risk"],
                conflicts=risk_res["conflicts"],
                recommendations=risk_res["recommendations"],
            )
            latest_risk = risk_res
            st.rerun()

    if latest_risk:
        lvl = latest_risk["overall_risk"]
        badge = "badge-danger" if lvl == "HIGH" else ("badge-warn" if lvl == "MEDIUM" else "badge-ok")
        st.markdown(f"### Overall Risk Rating: <span class='badge {badge}'>{lvl} RISK</span>", unsafe_allow_html=True)

        if latest_risk["conflicts"]:
            st.markdown("#### Detected Utility Conflicts (Transparent Rule Triggers)")
            conf_df = pd.DataFrame(
                [
                    {
                        "Risk": c["risk_level"],
                        "Det #": c["detection_id"],
                        "Utility": c["utility_label"],
                        "Pos (X, Y) m": f"({c['pos_x_m']:.2f}, {c['pos_y_m']:.2f})",
                        "Depth (m)": f"{c['depth_m']:.2f} ({'Cal' if c['is_calibrated'] else 'UNCAL'})",
                        "Effective Clear (m)": c["effective_clearance_m"],
                        "Rule Triggers": "; ".join(c["rule_triggers"]),
                    }
                    for c in latest_risk["conflicts"]
                ]
            )
            st.dataframe(conf_df, use_container_width=True, hide_index=True)

        st.markdown("#### Safety Recommendations")
        for rec in latest_risk["recommendations"]:
            st.write(f"- {rec}")

        route_res = reconstruct_utility_routes(scans, detections)
        st.plotly_chart(
            build_3d_underground_scene(scans, detections, route_res, latest_risk["excavation_zone"]),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# FEATURE I: GPS Survey Mapping
# ---------------------------------------------------------------------------
elif nav_page == "6. GPS Survey Mapping":
    st.subheader("Feature I: GPS Survey Coordinate Mapping")
    st.caption("Associate genuine survey GPS coordinates with GPR scan transects. Fake GPS coordinates are never generated.")

    if not scans:
        st.warning("Upload GPR scans in Module 1 first.")
    else:
        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.markdown("#### Import GPS Survey CSV")
                st.caption("Expected columns: `scan_name, gps_start_lat, gps_start_lon, gps_end_lat, gps_end_lon` (optional: `survey_line_y_m, gps_elevation_m`).")
                csv_file = st.file_uploader("Upload Survey CSV", type=["csv"])
                if csv_file and st.button("Import CSV Coordinates", type="primary"):
                    df_csv = pd.read_csv(csv_file)
                    matched = 0
                    for _, row in df_csv.iterrows():
                        target_sc = next((s for s in scans if s["scan_name"] == str(row["scan_name"])), None)
                        if target_sc:
                            db.update_scan_gps(
                                scan_id=target_sc["id"],
                                gps_start_lat=float(row["gps_start_lat"]),
                                gps_start_lon=float(row["gps_start_lon"]),
                                gps_end_lat=float(row.get("gps_end_lat", row["gps_start_lat"])),
                                gps_end_lon=float(row.get("gps_end_lon", row["gps_start_lon"])),
                                gps_elevation_m=float(row["gps_elevation_m"]) if "gps_elevation_m" in row and pd.notna(row["gps_elevation_m"]) else None,
                            )
                            _recompute_scan_detections_physics(target_sc["id"])
                            matched += 1
                    st.success(f"Matched and updated GPS coordinates for {matched} scan(s).")
                    st.rerun()

        with g2:
            with st.container(border=True):
                st.markdown("#### Manual GPS Coordinate Entry")
                sel_id = st.selectbox("Scan", [s["id"] for s in scans], format_func=lambda i: next(s["scan_name"] for s in scans if s["id"] == i), key="gps_scan_sel")
                sc = next(s for s in scans if s["id"] == sel_id)
                mc1, mc2 = st.columns(2)
                s_lat = mc1.number_input("Start Latitude", value=float(sc["gps_start_lat"] or 0.0), format="%.6f")
                s_lon = mc2.number_input("Start Longitude", value=float(sc["gps_start_lon"] or 0.0), format="%.6f")
                e_lat = mc1.number_input("End Latitude", value=float(sc["gps_end_lat"] or 0.0), format="%.6f")
                e_lon = mc2.number_input("End Longitude", value=float(sc["gps_end_lon"] or 0.0), format="%.6f")
                elev = st.number_input("Elevation (m)", value=float(sc["gps_elevation_m"] or 0.0), format="%.2f")
                if st.button("Save Scan GPS"):
                    if s_lat == 0.0 and s_lon == 0.0:
                        st.error("Enter valid non-zero survey coordinates.")
                    else:
                        db.update_scan_gps(sc["id"], s_lat, s_lon, e_lat, e_lon, elev)
                        _recompute_scan_detections_physics(sc["id"])
                        st.success("GPS coordinates saved.")
                        st.rerun()

        scans = db.list_scans(project_id)
        detections = db.list_detections_for_project(project_id, include_rejected=False)
        gps_fig = build_gps_survey_map(scans, detections)
        if gps_fig is None:
            st.info("No genuine GPS coordinates have been entered or imported for this project's scans yet.")
        else:
            st.plotly_chart(gps_fig, use_container_width=True)


# ---------------------------------------------------------------------------
# FEATURE B: Simulated vs Real GPR Comparison
# ---------------------------------------------------------------------------
elif nav_page == "7. Sim vs Real Evaluation":
    st.subheader("Feature B: Simulated vs Real GPR Performance Evaluation")

    ev1, ev2 = st.columns(2)
    with ev1:
        with st.container(border=True):
            st.markdown("#### Validate YOLO11 Checkpoint on Dataset YAML")
            ds_type = st.radio("Dataset Type", ["simulated", "real"], horizontal=True, key="eval_ds_type")
            ds_yaml = st.text_input("YOLO `data.yaml` Path", value=str(SIMULATED_DATASET_DIR / "data.yaml") if ds_type == "simulated" else "")
            ds_name = st.text_input("Benchmark Label", value="Simulated Val Split" if ds_type == "simulated" else "Field Real GPR Val")
            if st.button("Run YOLO11 Validation & Log Metrics", type="primary"):
                if not st.session_state["active_model_path"]:
                    st.error("Load or train a GPR YOLO11 model in Module 3 first.")
                elif not ds_yaml or not Path(ds_yaml).exists():
                    st.error("Dataset `data.yaml` path not found.")
                else:
                    with st.spinner("Running YOLO11 validation..."):
                        m = validate_yolo11_gpr(st.session_state["active_model_path"], ds_yaml)
                        db.add_evaluation(
                            model_name=Path(st.session_state["active_model_path"]).name,
                            model_origin="yolo11_checkpoint",
                            dataset_type=ds_type,
                            dataset_name=ds_name,
                            precision_score=m["precision"],
                            recall_score=m["recall"],
                            f1_score=m["f1"],
                            map50=m["map50"],
                            map50_95=m["map50_95"],
                            per_class=m["per_class"],
                        )
                    st.success("Validation metrics logged.")
                    st.rerun()

    with ev2:
        with st.container(border=True):
            st.markdown("#### Evaluate Against Verified Project Ground-Truth")
            st.caption("Compare AI (`yolo11`) predictions against human-verified/manual Ground Truth boxes in SQLite, grouped separately for Simulated vs Real scans.")
            eval_split = st.radio("Project Scan Subset", ["real", "simulated"], horizontal=True, key="sql_eval_split")
            if st.button("Compute IoU Metrics on Project Scans"):
                subset_scan_ids = {s["id"] for s in scans if s["dataset_type"] == eval_split}
                preds = [
                    {
                        "scan_id": d["scan_id"],
                        "utility_class": d["utility_class"],
                        "confidence": d["confidence"],
                        "bbox": [d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]],
                    }
                    for d in all_detections_incl_rej
                    if d["scan_id"] in subset_scan_ids and d["source"] == "yolo11"
                ]
                gts = [
                    {
                        "scan_id": d["scan_id"],
                        "utility_class": d["utility_class"],
                        "bbox": [d["bbox_x1"], d["bbox_y1"], d["bbox_x2"], d["bbox_y2"]],
                    }
                    for d in all_detections_incl_rej
                    if d["scan_id"] in subset_scan_ids and d["verification_status"] in ("confirmed", "corrected")
                ]
                if not preds or not gts:
                    st.warning("Need both AI (`yolo11`) detections and verified (`confirmed`/`corrected`) ground truth on that scan subset.")
                else:
                    m = evaluate_predictions_against_ground_truth(preds, gts)
                    db.add_evaluation(
                        model_name=Path(st.session_state["active_model_path"]).name if st.session_state["active_model_path"] else "project_yolo11",
                        model_origin="project_verification",
                        dataset_type=eval_split,
                        dataset_name=f"{active_project['name']} ({eval_split})",
                        precision_score=m["precision"],
                        recall_score=m["recall"],
                        f1_score=m["f1"],
                        map50=m["map50"],
                        map50_95=m["map50_95"],
                        per_class=m["per_class"],
                    )
                    st.success(f"Logged {eval_split.upper()} evaluation: F1={m['f1']:.3f}, mAP50={m['map50']:.3f}")
                    st.rerun()

    evaluations = db.list_evaluations()
    if evaluations:
        st.plotly_chart(build_sim_vs_real_chart(evaluations), use_container_width=True)
        eval_df = pd.DataFrame(
            [
                {
                    "Dataset Type": e["dataset_type"].upper(),
                    "Dataset": e["dataset_name"],
                    "Model": e["model_name"],
                    "Precision": e["precision_score"],
                    "Recall": e["recall_score"],
                    "F1-Score": e["f1_score"],
                    "mAP@50": e["map50"],
                    "mAP@50-95": e["map50_95"],
                    "Logged": e["created_at"],
                }
                for e in evaluations
            ]
        )
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

    sim_evals = [e for e in evaluations if e["dataset_type"] == "simulated"]
    real_evals = [e for e in evaluations if e["dataset_type"] == "real"]
    st.markdown("#### Engineering Analysis: Why Simulated & Real GPR Performance Differ")
    for note in explain_sim_vs_real_gap(sim_evals, real_evals):
        st.write(f"- {note}")


# ---------------------------------------------------------------------------
# FEATURE G & H: PDF Report Generation & Grounded AI Project Assistant
# ---------------------------------------------------------------------------
elif nav_page == "8. PDF Report & AI Assistant":
    st.subheader("Features G & H: Engineering PDF Report & Grounded AI Project Assistant")

    col_rep, col_chat = st.columns([0.9, 1.3])
    with col_rep:
        with st.container(border=True):
            st.markdown("#### Feature G: PDF Engineering Report")
            st.write(
                "Generates a downloadable report containing original & processed GPR images, "
                "detections, classifications, confidence scores, calibrated/uncalibrated depth tables, "
                "2D utility maps, excavation risk assessments, and Sim-vs-Real metrics."
            )
            if st.button("Generate PDF Engineering Report", type="primary", use_container_width=True):
                route_res = reconstruct_utility_routes(scans, detections)
                pdf_path = generate_engineering_pdf_report(
                    project=active_project,
                    scans=scans,
                    detections=detections,
                    route_result=route_res,
                    risk_result=latest_risk,
                    evaluations=evaluations,
                )
                st.session_state["latest_pdf_path"] = str(pdf_path)
                st.success(f"PDF generated: `{pdf_path.name}`")

            if st.session_state.get("latest_pdf_path") and Path(st.session_state["latest_pdf_path"]).exists():
                pdf_bytes = Path(st.session_state["latest_pdf_path"]).read_bytes()
                st.download_button(
                    "Download Engineering Report (PDF)",
                    data=pdf_bytes,
                    file_name=Path(st.session_state["latest_pdf_path"]).name,
                    mime="application/pdf",
                    use_container_width=True,
                )

    with col_chat:
        with st.container(border=True):
            st.markdown("#### Feature H: Grounded AI Project Assistant")
            st.caption("Queries actual SQLite project records only — never invents detections, depths, or coordinates.")

            q_cols = st.columns(3)
            quick_q = None
            if q_cols[0].button("Summarize Detections & Depths", use_container_width=True):
                quick_q = "Explain detected utilities and depth calibration"
            if q_cols[1].button("Explain Excavation Risks", use_container_width=True):
                quick_q = "What are the excavation risks and conflicts?"
            if q_cols[2].button("Routes & Limitations", use_container_width=True):
                quick_q = "Explain continuous routes, gaps, and project limitations"

            user_prompt = st.chat_input("Ask about scan quality, utilities, depths, routes, risks, or limitations...")
            final_q = quick_q or user_prompt
            if final_q:
                route_res = reconstruct_utility_routes(scans, detections)
                ans = answer_project_question(
                    question=final_q,
                    project=active_project,
                    scans=scans,
                    detections=detections,
                    route_result=route_res,
                    risk_result=latest_risk,
                    evaluations=evaluations,
                )
                st.session_state["chat_history"].append(("user", final_q))
                st.session_state["chat_history"].append(("assistant", ans))

            for role, msg in st.session_state["chat_history"][-8:]:
                with st.chat_message(role):
                    st.markdown(msg)


# ---------------------------------------------------------------------------
# MODULE 9: Live Camera (OpenCV Surface Monitoring)
# ---------------------------------------------------------------------------
elif nav_page == "9. Live Camera (OpenCV)":
    st.subheader("Module 9: Live Camera (OpenCV)")
    st.caption("Optical surface-site monitoring, live video preview, and timestamped image capture.")

    cam_col_left, cam_col_right = st.columns([1.45, 1.0])

    with cam_col_right:
        with st.container(border=True):
            st.markdown("#### Camera Device & Stream Controls")

            if st.button("Detect Camera Devices", use_container_width=True):
                if st.session_state.get("camera_handle") is not None:
                    release_camera_stream(st.session_state["camera_handle"])
                    st.session_state["camera_handle"] = None
                    st.session_state["camera_streaming"] = False
                    st.session_state["camera_status_msg"] = "Camera released for device detection."
                st.session_state["camera_probe"] = probe_camera_devices(max_index=4)

            probe_res = st.session_state.get("camera_probe")
            if probe_res is None:
                probe_res = probe_camera_devices(max_index=3)
                st.session_state["camera_probe"] = probe_res

            if not probe_res.get("opencv_available", False):
                st.error(f"OpenCV camera unavailable: {probe_res.get('status_text', 'OpenCV not installed.')}")
            elif probe_res.get("available_indices"):
                st.success(probe_res["status_text"])
            else:
                st.info(probe_res["status_text"])

            avail_indices = probe_res.get("available_indices") or []
            default_cam_idx = avail_indices[0] if avail_indices else int(st.session_state["camera_index"])
            if avail_indices:
                index_options = sorted(set(avail_indices + list(range(5))))
                cam_idx = st.selectbox(
                    "Camera Index",
                    options=index_options,
                    index=index_options.index(default_cam_idx) if default_cam_idx in index_options else 0,
                    format_func=lambda idx: f"Camera {idx} (Detected)" if idx in avail_indices else f"Camera {idx}",
                )
            else:
                cam_idx = st.number_input("Camera Index", min_value=0, max_value=10, value=int(default_cam_idx), step=1)
            st.session_state["camera_index"] = int(cam_idx)

            btn_c1, btn_c2 = st.columns(2)
            if btn_c1.button("Start Camera", type="primary", use_container_width=True):
                # Always release any existing handle so only one camera handle is ever open
                if st.session_state.get("camera_handle") is not None:
                    release_camera_stream(st.session_state["camera_handle"])
                    st.session_state["camera_handle"] = None
                    st.session_state["camera_streaming"] = False

                cap, status_msg = open_camera_stream(int(cam_idx))
                if cap is None:
                    st.session_state["camera_handle"] = None
                    st.session_state["camera_streaming"] = False
                    st.session_state["camera_status_msg"] = status_msg
                    st.error(status_msg)
                else:
                    ok_init, init_frame, init_msg = read_camera_frame_rgb(cap)
                    if ok_init and init_frame is not None:
                        st.session_state["camera_handle"] = cap
                        st.session_state["camera_streaming"] = True
                        st.session_state["camera_status_msg"] = status_msg
                        st.session_state["latest_camera_frame"] = init_frame
                        st.rerun()
                    else:
                        release_camera_stream(cap)
                        err_text = f"Camera {cam_idx} failed initial frame read: {init_msg}"
                        st.session_state["camera_handle"] = None
                        st.session_state["camera_streaming"] = False
                        st.session_state["camera_status_msg"] = err_text
                        st.error(err_text)

            if btn_c2.button("Stop Camera", use_container_width=True):
                release_camera_stream(st.session_state.get("camera_handle"))
                st.session_state["camera_handle"] = None
                st.session_state["camera_streaming"] = False
                st.session_state["camera_status_msg"] = "Camera stopped and released."
                st.rerun()

            conn_badge = "badge-ok" if st.session_state["camera_streaming"] else "badge-warn"
            conn_label = "STREAMING" if st.session_state["camera_streaming"] else "STOPPED"
            st.markdown(
                f"Status: <span class='badge {conn_badge}'>{conn_label}</span> — `{st.session_state['camera_status_msg']}`",
                unsafe_allow_html=True,
            )

            st.divider()
            capture_notes = st.text_input("Surface Documentation Note (Optional)", placeholder="Surface utility marking / trench perimeter")
            if st.button("Capture Image", use_container_width=True):
                frame_to_save = st.session_state.get("latest_camera_frame")
                if st.session_state["camera_streaming"] and st.session_state.get("camera_handle") is not None:
                    ok_cap, fresh_frame, cap_msg = read_camera_frame_rgb(st.session_state["camera_handle"])
                    if ok_cap and fresh_frame is not None:
                        frame_to_save = fresh_frame
                        st.session_state["latest_camera_frame"] = fresh_frame
                    else:
                        release_camera_stream(st.session_state["camera_handle"])
                        st.session_state["camera_handle"] = None
                        st.session_state["camera_streaming"] = False
                        st.session_state["camera_status_msg"] = cap_msg
                        st.error(f"Capture failed — {cap_msg}")
                        frame_to_save = None

                if frame_to_save is None:
                    st.warning("No live frame available to capture. Start a working camera first.")
                else:
                    saved_meta = save_camera_capture(frame_to_save, camera_index=int(cam_idx))
                    db.add_camera_capture(
                        project_id=project_id,
                        image_path=saved_meta["image_path"],
                        width_px=saved_meta["width_px"],
                        height_px=saved_meta["height_px"],
                        camera_index=int(cam_idx),
                        purpose="surface_monitoring",
                        notes=capture_notes.strip(),
                    )
                    st.session_state["latest_camera_capture"] = saved_meta
                    st.success(f"Surface image captured and saved: `{saved_meta['image_path']}`")
                    st.rerun()

            if probe_res.get("details"):
                with st.expander("Detected Camera Probe Details"):
                    st.dataframe(pd.DataFrame(probe_res["details"]), use_container_width=True, hide_index=True)

    with cam_col_left:
        with st.container(border=True):
            st.markdown("#### Live Camera Preview (Surface Site Only)")

            @st.fragment(run_every=0.35 if st.session_state["camera_streaming"] else None)
            def _render_live_camera_feed() -> None:
                if st.session_state["camera_streaming"] and st.session_state.get("camera_handle") is not None:
                    ok_f, frame_rgb, err_msg = read_camera_frame_rgb(st.session_state["camera_handle"])
                    if ok_f and frame_rgb is not None:
                        st.session_state["latest_camera_frame"] = frame_rgb
                        st.image(
                            frame_rgb,
                            caption=f"Live Camera Feed — Camera {st.session_state['camera_index']}",
                            use_container_width=True,
                        )
                    else:
                        release_camera_stream(st.session_state["camera_handle"])
                        st.session_state["camera_handle"] = None
                        st.session_state["camera_streaming"] = False
                        st.session_state["camera_status_msg"] = err_msg
                        st.error(f"Camera disconnected or unreadable: {err_msg}")
                elif st.session_state.get("latest_camera_frame") is not None:
                    st.image(
                        st.session_state["latest_camera_frame"],
                        caption="Last Optical Frame (Camera Stopped)",
                        use_container_width=True,
                    )
                else:
                    st.info("Camera stream is stopped. Click **Start Camera** to begin live surface monitoring.")

            _render_live_camera_feed()

    st.divider()
    latest_cap = st.session_state.get("latest_camera_capture")
    cam_history = db.list_camera_captures(project_id)

    c_latest, c_hist = st.columns([1.0, 1.35])
    with c_latest:
        with st.container(border=True):
            st.markdown("#### Latest Captured Surface Image")
            display_cap_path = None
            display_cap_time = None
            if latest_cap and Path(latest_cap["image_path"]).exists():
                display_cap_path = latest_cap["image_path"]
                display_cap_time = latest_cap["timestamp"]
            elif cam_history and Path(cam_history[0]["image_path"]).exists():
                display_cap_path = cam_history[0]["image_path"]
                display_cap_time = cam_history[0]["captured_at"]

            if display_cap_path:
                st.image(load_image_rgb(display_cap_path), caption=f"Captured: {display_cap_time}", use_container_width=True)
                st.code(display_cap_path, language=None)
                st.caption("Saved surface documentation capture.")
            else:
                st.info("No surface camera images captured for this project yet.")

    with c_hist:
        with st.container(border=True):
            st.markdown(f"#### Surface Documentation History ({len(cam_history)})")
            if not cam_history:
                st.caption("Captured images will appear here with timestamps and file paths.")
            else:
                hist_df = pd.DataFrame(
                    [
                        {
                            "ID": c["id"],
                            "Camera": c["camera_index"],
                            "Resolution": f"{c['width_px']}x{c['height_px']}",
                            "Purpose": c["purpose"],
                            "File Path": c["image_path"],
                            "Notes": c["notes"],
                            "Captured At": c["captured_at"],
                        }
                        for c in cam_history
                    ]
                )
                st.dataframe(hist_df, use_container_width=True, hide_index=True)
                del_cap_id = st.selectbox(
                    "Remove Surface Capture Record",
                    [c["id"] for c in cam_history],
                    format_func=lambda cid: next(f"#{c['id']} · {Path(c['image_path']).name}" for c in cam_history if c["id"] == cid),
                )
                if st.button("Delete Selected Surface Capture"):
                    db.delete_camera_capture(del_cap_id)
                    st.rerun()
