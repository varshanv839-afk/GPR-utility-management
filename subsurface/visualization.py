"""Interactive Plotly visualizations (2D utility map, 3D underground scene, GPS survey map, Sim vs Real)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import plotly.graph_objects as go

from subsurface.config import THEME, UTILITY_METADATA


def _base_layout(title: str, height: int = 500) -> Dict[str, Any]:
    return {
        "title": {"text": title, "font": {"color": THEME["text_primary"], "size": 16}},
        "paper_bgcolor": THEME["bg_secondary"],
        "plot_bgcolor": THEME["bg_primary"],
        "font": {"color": THEME["text_primary"]},
        "height": height,
        "margin": {"l": 45, "r": 25, "t": 50, "b": 45},
        "legend": {
            "bgcolor": "rgba(15, 30, 54, 0.85)",
            "bordercolor": THEME["border"],
            "borderwidth": 1,
        },
    }


def build_2d_utility_map(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Optional[Dict[str, Any]] = None,
    excavation_zone: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """Create 2D plan-view map (X along scan vs Survey Line Y) with routes, gaps, and excavation zone."""
    fig = go.Figure()

    # Plot scan transect lines
    for s in scans:
        y_m = float(s["survey_line_y_m"])
        x_end = float(s["scan_length_m"])
        fig.add_trace(
            go.Scatter(
                x=[0.0, x_end],
                y=[y_m, y_m],
                mode="lines+text",
                line={"color": "#334155", "width": 2, "dash": "dot"},
                text=[s["scan_name"], ""],
                textposition="top right",
                name=f"Transect: {s['scan_name']}",
                showlegend=False,
                hoverinfo="text",
                hovertext=f"Scan: {s['scan_name']} (Y={y_m:.2f} m, Len={x_end:.2f} m)",
            )
        )

    # Plot reconstructed routes
    if route_result:
        for rt in route_result.get("routes", []):
            cls_name = rt["utility_class"]
            color = str(UTILITY_METADATA.get(cls_name, {}).get("color", "#38BDF8"))
            for seg in rt.get("segments", []):
                x1, y1, z1 = seg["from_pos"]
                x2, y2, z2 = seg["to_pos"]
                is_uncertain = seg["status"] == "uncertain"
                fig.add_trace(
                    go.Scatter(
                        x=[x1, x2],
                        y=[y1, y2],
                        mode="lines",
                        line={
                            "color": color,
                            "width": 3 if not is_uncertain else 2,
                            "dash": "dash" if is_uncertain else "solid",
                        },
                        name=f"{rt['route_id']} ({'Uncertain' if is_uncertain else 'Connected'})",
                        hovertext=f"{rt['route_id']} [{cls_name}]<br>Status: {seg['status']}<br>{seg['reason']}",
                        hoverinfo="text",
                    )
                )

        # Plot explicit missing sections
        gaps = route_result.get("missing_sections", [])
        if gaps:
            fig.add_trace(
                go.Scatter(
                    x=[g["expected_x_m"] for g in gaps],
                    y=[g["expected_y_m"] for g in gaps],
                    mode="markers",
                    marker={"symbol": "x", "size": 12, "color": THEME["warning"], "line": {"width": 2}},
                    name="Missing Section / Gap",
                    hovertext=[f"{g['route_id']}: {g['reason']}" for g in gaps],
                    hoverinfo="text",
                )
            )

    # Plot detection points grouped by utility class
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in active:
        by_cls.setdefault(d["utility_class"], []).append(d)

    for cls_name, items in by_cls.items():
        meta = UTILITY_METADATA.get(cls_name, {})
        fig.add_trace(
            go.Scatter(
                x=[d["horizontal_pos_m"] for d in items],
                y=[d.get("survey_y_m", 0.0) for d in items],
                mode="markers",
                marker={
                    "size": 11,
                    "color": str(meta.get("color", "#38BDF8")),
                    "symbol": ["circle" if d.get("is_calibrated") else "diamond-open" for d in items],
                    "line": {"width": 2, "color": "#FFFFFF"},
                },
                name=str(meta.get("label", cls_name)),
                hovertext=[
                    (
                        f"<b>{meta.get('label', cls_name)}</b> (#{d['id']})<br>"
                        f"X={d['horizontal_pos_m']:.2f} m, Y={d.get('survey_y_m', 0.0):.2f} m<br>"
                        f"Depth={d['estimated_depth_m']:.2f} m ({'Calibrated' if d.get('is_calibrated') else 'UNCALIBRATED'})<br>"
                        f"Conf={d['confidence']:.2f} | Status={d.get('verification_status', 'pending')}"
                    )
                    for d in items
                ],
                hoverinfo="text",
            )
        )

    # Proposed excavation rectangle
    if excavation_zone:
        x0, x1 = excavation_zone["x_min_m"], excavation_zone["x_max_m"]
        y0, y1 = excavation_zone["y_min_m"], excavation_zone["y_max_m"]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, x1, x0, x0],
                y=[y0, y0, y1, y1, y0],
                mode="lines",
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.16)",
                line={"color": "#EF4444", "width": 2.5},
                name="Proposed Excavation Zone",
            )
        )

    layout = _base_layout("2D Underground Utility Plan Map (Circles = Calibrated, Open Diamonds = Uncalibrated)", 480)
    layout["xaxis"] = {"title": "Horizontal Distance Along Scan X (m)", "gridcolor": "#1E293B"}
    layout["yaxis"] = {"title": "Survey Line Position Y (m)", "gridcolor": "#1E293B"}
    fig.update_layout(**layout)
    return fig


def build_depth_profile_chart(detections: List[Dict[str, Any]]) -> go.Figure:
    """Create cross-sectional depth profile (X vs Depth) with uncertainty bars."""
    fig = go.Figure()
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in active:
        by_cls.setdefault(d["utility_class"], []).append(d)

    for cls_name, items in by_cls.items():
        meta = UTILITY_METADATA.get(cls_name, {})
        fig.add_trace(
            go.Scatter(
                x=[d["horizontal_pos_m"] for d in items],
                y=[d["estimated_depth_m"] for d in items],
                error_y={
                    "type": "data",
                    "array": [d.get("depth_uncertainty_m", 0.1) for d in items],
                    "visible": True,
                },
                mode="markers",
                marker={
                    "size": 12,
                    "color": str(meta.get("color", "#38BDF8")),
                    "symbol": ["circle" if d.get("is_calibrated") else "diamond-open" for d in items],
                },
                name=str(meta.get("label", cls_name)),
                hovertext=[
                    f"{meta.get('label', cls_name)} | Depth={d['estimated_depth_m']:.2f}±{d.get('depth_uncertainty_m', 0):.2f} m "
                    f"({'Calibrated' if d.get('is_calibrated') else 'UNCALIBRATED'})"
                    for d in items
                ],
                hoverinfo="text",
            )
        )

    layout = _base_layout("Subsurface Depth Cross-Section (Depth Inverted Downward)", 400)
    layout["xaxis"] = {"title": "Horizontal Distance X (m)", "gridcolor": "#1E293B"}
    layout["yaxis"] = {"title": "Estimated Depth Below Surface (m)", "autorange": "reversed", "gridcolor": "#1E293B"}
    fig.update_layout(**layout)
    return fig


def build_3d_underground_scene(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Optional[Dict[str, Any]] = None,
    excavation_zone: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """Feature D: Interactive 3D Underground Visualization with rotation, zoom, and calibration labels."""
    fig = go.Figure()

    max_x = max([float(s["scan_length_m"]) for s in scans] + [10.0])
    min_y = min([float(s["survey_line_y_m"]) for s in scans] + [0.0]) - 0.5
    max_y = max([float(s["survey_line_y_m"]) for s in scans] + [2.0]) + 0.5

    # Semi-transparent ground surface plane (z = 0)
    fig.add_trace(
        go.Mesh3d(
            x=[0.0, max_x, max_x, 0.0],
            y=[min_y, min_y, max_y, max_y],
            z=[0.0, 0.0, 0.0, 0.0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#1E3A5F",
            opacity=0.25,
            name="Ground Surface (0.0 m)",
            showlegend=True,
        )
    )

    # Surface GPR survey scan paths
    for s in scans:
        y_m = float(s["survey_line_y_m"])
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, float(s["scan_length_m"])],
                y=[y_m, y_m],
                z=[0.0, 0.0],
                mode="lines",
                line={"color": "#64748B", "width": 3, "dash": "dot"},
                name=f"Survey Line: {s['scan_name']}",
                showlegend=False,
            )
        )

    # 3D Reconstructed Utility Routes
    if route_result:
        for rt in route_result.get("routes", []):
            cls_name = rt["utility_class"]
            meta = UTILITY_METADATA.get(cls_name, {})
            color = str(meta.get("color", "#38BDF8"))
            for seg in rt.get("segments", []):
                x1, y1, z1 = seg["from_pos"]
                x2, y2, z2 = seg["to_pos"]
                uncertain = seg["status"] == "uncertain"
                fig.add_trace(
                    go.Scatter3d(
                        x=[x1, x2],
                        y=[y1, y2],
                        z=[-z1, -z2],  # negative Z is downward underground
                        mode="lines",
                        line={
                            "color": color,
                            "width": 7 if not uncertain else 4,
                            "dash": "dash" if uncertain else "solid",
                        },
                        name=f"{rt['route_id']} ({meta.get('short', cls_name)})",
                        hovertext=f"{rt['route_id']} | {seg['status'].upper()}<br>{seg['reason']}",
                        hoverinfo="text",
                    )
                )

    # 3D Detection Nodes
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in active:
        by_cls.setdefault(d["utility_class"], []).append(d)

    for cls_name, items in by_cls.items():
        meta = UTILITY_METADATA.get(cls_name, {})
        fig.add_trace(
            go.Scatter3d(
                x=[d["horizontal_pos_m"] for d in items],
                y=[d.get("survey_y_m", 0.0) for d in items],
                z=[-float(d["estimated_depth_m"]) for d in items],
                mode="markers+text",
                marker={
                    "size": 7,
                    "color": str(meta.get("color", "#38BDF8")),
                    "symbol": ["circle" if d.get("is_calibrated") else "diamond-open" for d in items],
                    "line": {"width": 1.5, "color": "#FFFFFF"},
                },
                text=[
                    f"{d['estimated_depth_m']:.2f}m" if d.get("is_calibrated") else f"~{d['estimated_depth_m']:.2f}m (Uncal)"
                    for d in items
                ],
                textposition="top center",
                name=str(meta.get("label", cls_name)),
                hovertext=[
                    (
                        f"<b>{meta.get('label', cls_name)}</b> (#{d['id']})<br>"
                        f"X={d['horizontal_pos_m']:.2f}m, Y={d.get('survey_y_m', 0.0):.2f}m<br>"
                        f"Depth={d['estimated_depth_m']:.2f}±{d.get('depth_uncertainty_m', 0):.2f}m<br>"
                        f"Calibration: {'CALIBRATED' if d.get('is_calibrated') else 'UNCALIBRATED (Illustrative)'}"
                    )
                    for d in items
                ],
                hoverinfo="text",
            )
        )

    # Proposed Excavation Wireframe Prism
    if excavation_zone:
        x0, x1 = excavation_zone["x_min_m"], excavation_zone["x_max_m"]
        y0, y1 = excavation_zone["y_min_m"], excavation_zone["y_max_m"]
        z1 = -float(excavation_zone["depth_m"])
        edges_x = [x0, x1, x1, x0, x0, None, x0, x1, x1, x0, x0, None, x0, x0, None, x1, x1, None, x1, x1, None, x0, x0]
        edges_y = [y0, y0, y1, y1, y0, None, y0, y0, y1, y1, y0, None, y0, y0, None, y0, y0, None, y1, y1, None, y1, y1]
        edges_z = [0, 0, 0, 0, 0, None, z1, z1, z1, z1, z1, None, 0, z1, None, 0, z1, None, 0, z1, None, 0, z1]
        fig.add_trace(
            go.Scatter3d(
                x=edges_x,
                y=edges_y,
                z=edges_z,
                mode="lines",
                line={"color": "#EF4444", "width": 5},
                name=f"Proposed Excavation ({excavation_zone['depth_m']:.2f} m deep)",
            )
        )

    layout = _base_layout("Interactive 3D Subsurface Utility Model (Negative Z = Depth Below Ground)", 580)
    layout["scene"] = {
        "xaxis": {"title": "Scan X (m)", "backgroundcolor": THEME["bg_primary"], "gridcolor": "#1E293B"},
        "yaxis": {"title": "Survey Y (m)", "backgroundcolor": THEME["bg_primary"], "gridcolor": "#1E293B"},
        "zaxis": {"title": "Elevation / Depth (m)", "backgroundcolor": THEME["bg_primary"], "gridcolor": "#1E293B"},
        "bgcolor": THEME["bg_primary"],
    }
    fig.update_layout(**layout)
    return fig


def build_gps_survey_map(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
) -> Optional[go.Figure]:
    """Feature I: Plot genuine user-supplied GPS survey coordinates. Returns None if no GPS exists."""
    gps_scans = [
        s for s in scans
        if s.get("gps_start_lat") is not None and s.get("gps_start_lon") is not None
    ]
    if not gps_scans:
        return None

    fig = go.Figure()
    all_lats: List[float] = []
    all_lons: List[float] = []

    for s in gps_scans:
        s_lat, s_lon = float(s["gps_start_lat"]), float(s["gps_start_lon"])
        e_lat = float(s["gps_end_lat"]) if s.get("gps_end_lat") is not None else s_lat
        e_lon = float(s["gps_end_lon"]) if s.get("gps_end_lon") is not None else s_lon
        all_lats.extend([s_lat, e_lat])
        all_lons.extend([s_lon, e_lon])
        fig.add_trace(
            go.Scattermap(
                lat=[s_lat, e_lat],
                lon=[s_lon, e_lon],
                mode="lines+markers",
                line={"width": 3, "color": "#38BDF8"},
                marker={"size": 8, "color": "#38BDF8"},
                name=f"Transect: {s['scan_name']}",
                hovertext=f"{s['scan_name']} (Elev: {s.get('gps_elevation_m') or 'N/A'} m)",
            )
        )

    gps_dets = [
        d for d in detections
        if d.get("verification_status") != "rejected"
        and d.get("gps_lat") is not None
        and d.get("gps_lon") is not None
    ]
    if gps_dets:
        fig.add_trace(
            go.Scattermap(
                lat=[float(d["gps_lat"]) for d in gps_dets],
                lon=[float(d["gps_lon"]) for d in gps_dets],
                mode="markers",
                marker={
                    "size": 11,
                    "color": [str(UTILITY_METADATA.get(d["utility_class"], {}).get("color", "#10B981")) for d in gps_dets],
                },
                name="Detected Utilities (GPS)",
                hovertext=[
                    f"{d['utility_class']} | Depth={d['estimated_depth_m']:.2f}m | Conf={d['confidence']:.2f}"
                    for d in gps_dets
                ],
            )
        )

    center_lat = sum(all_lats) / len(all_lats)
    center_lon = sum(all_lons) / len(all_lons)

    layout = _base_layout("GPS Survey Map (Genuine Survey Coordinates Only)", 480)
    layout["map"] = {
        "style": "carto-darkmatter",
        "center": {"lat": center_lat, "lon": center_lon},
        "zoom": 17,
    }
    fig.update_layout(**layout)
    return fig


def build_sim_vs_real_chart(evaluations: List[Dict[str, Any]]) -> go.Figure:
    """Feature B: Bar chart comparing Simulated vs Real GPR Precision, Recall, F1, and mAP@50."""
    fig = go.Figure()
    metrics = ["precision_score", "recall_score", "f1_score", "map50"]
    labels = ["Precision", "Recall", "F1-Score", "mAP@50"]

    sim_runs = [e for e in evaluations if e["dataset_type"] == "simulated"]
    real_runs = [e for e in evaluations if e["dataset_type"] == "real"]

    if sim_runs:
        latest_sim = sim_runs[0]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=[float(latest_sim[m]) for m in metrics],
                name=f"Simulated ({latest_sim['dataset_name']})",
                marker_color="#38BDF8",
            )
        )
    if real_runs:
        latest_real = real_runs[0]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=[float(latest_real[m]) for m in metrics],
                name=f"Real GPR ({latest_real['dataset_name']})",
                marker_color="#10B981",
            )
        )

    layout = _base_layout("Simulated vs Real GPR Model Performance Comparison", 400)
    layout["barmode"] = "group"
    layout["yaxis"] = {"title": "Score (0.0 - 1.0)", "range": [0, 1.05], "gridcolor": "#1E293B"}
    layout["xaxis"] = {"gridcolor": "#1E293B"}
    fig.update_layout(**layout)
    return fig
