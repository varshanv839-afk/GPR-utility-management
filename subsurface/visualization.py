"""Interactive Plotly visualizations for SUBSURFACE AI (2D map, 3D Digital Twin, Clearance, GPS, Sim vs Real)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import plotly.graph_objects as go

from subsurface.config import THEME, UTILITY_CLASSES, UTILITY_METADATA


def _base_layout(title: str, height: int = 500) -> Dict[str, Any]:
    return {
        "title": {
            "text": title,
            "font": {"color": THEME["text_primary"], "size": 15, "family": "Inter, Segoe UI, sans-serif"},
        },
        "paper_bgcolor": "rgba(13, 21, 36, 0.92)",
        "plot_bgcolor": THEME["bg_primary"],
        "font": {"color": THEME["text_primary"], "family": "Inter, Segoe UI, sans-serif"},
        "height": height,
        "margin": {"l": 42, "r": 24, "t": 48, "b": 42},
        "legend": {
            "bgcolor": "rgba(9, 17, 32, 0.88)",
            "bordercolor": THEME["border"],
            "borderwidth": 1,
            "font": {"size": 11},
        },
    }


def build_2d_utility_map(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Optional[Dict[str, Any]] = None,
    excavation_zone: Optional[Dict[str, Any]] = None,
    height: int = 470,
) -> go.Figure:
    """Create 2D plan-view map (X along scan vs Survey Line Y) with routes, gaps, and excavation zone."""
    fig = go.Figure()

    for s in scans:
        y_m = float(s["survey_line_y_m"])
        x_end = float(s["scan_length_m"])
        fig.add_trace(
            go.Scatter(
                x=[0.0, x_end],
                y=[y_m, y_m],
                mode="lines+text",
                line={"color": "#263856", "width": 2, "dash": "dot"},
                text=[s["scan_name"], ""],
                textposition="top right",
                textfont={"size": 10, "color": "#64748B"},
                name=f"Transect: {s['scan_name']}",
                showlegend=False,
                hoverinfo="text",
                hovertext=f"Scan: {s['scan_name']} (Y={y_m:.2f} m, Len={x_end:.2f} m)",
            )
        )

    if route_result:
        for rt in route_result.get("routes", []):
            cls_name = rt["utility_class"]
            color = str(UTILITY_METADATA.get(cls_name, {}).get("color", "#38BDF8"))
            for seg in rt.get("segments", []):
                x1, y1, _ = seg["from_pos"]
                x2, y2, _ = seg["to_pos"]
                is_uncertain = seg["status"] == "uncertain"
                fig.add_trace(
                    go.Scatter(
                        x=[x1, x2],
                        y=[y1, y2],
                        mode="lines",
                        line={
                            "color": color,
                            "width": 3.5 if not is_uncertain else 2.2,
                            "dash": "dash" if is_uncertain else "solid",
                        },
                        name=f"{rt['route_id']} ({'Uncertain' if is_uncertain else 'Connected'})",
                        hovertext=f"{rt['route_id']} [{cls_name}]<br>Status: {seg['status']}<br>{seg['reason']}",
                        hoverinfo="text",
                    )
                )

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

    layout = _base_layout("2D Underground Utility Plan Map (Circles = Calibrated · Open Diamonds = Uncalibrated)", height)
    layout["xaxis"] = {"title": "Horizontal Distance Along Scan X (m)", "gridcolor": "#152238", "zerolinecolor": "#1E3A5F"}
    layout["yaxis"] = {"title": "Survey Line Position Y (m)", "gridcolor": "#152238", "zerolinecolor": "#1E3A5F"}
    fig.update_layout(**layout)
    return fig


def build_depth_profile_chart(detections: List[Dict[str, Any]], height: int = 380) -> go.Figure:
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

    layout = _base_layout("Subsurface Depth Cross-Section (Depth Inverted Downward)", height)
    layout["xaxis"] = {"title": "Horizontal Distance X (m)", "gridcolor": "#152238"}
    layout["yaxis"] = {"title": "Estimated Depth Below Surface (m)", "autorange": "reversed", "gridcolor": "#152238"}
    fig.update_layout(**layout)
    return fig


def build_3d_underground_scene(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Optional[Dict[str, Any]] = None,
    excavation_zone: Optional[Dict[str, Any]] = None,
    show_strata: bool = True,
    show_routes: bool = True,
    show_depth_labels: bool = True,
    camera_view: str = "isometric",
    height: int = 620,
) -> go.Figure:
    """Feature D: 3D Subsurface Digital Twin with terrain strata, distinct conduits, depth labels, routes & excavation."""
    fig = go.Figure()

    max_x = max([float(s["scan_length_m"]) for s in scans] + [10.0])
    min_y = min([float(s["survey_line_y_m"]) for s in scans] + [0.0]) - 0.8
    max_y = max([float(s["survey_line_y_m"]) for s in scans] + [2.0]) + 0.8
    max_det_z = max([float(d["estimated_depth_m"]) for d in detections if d.get("verification_status") != "rejected"] + [2.2])
    exc_z = float(excavation_zone["depth_m"]) if excavation_zone else 0.0
    floor_depth = max(2.6, max_det_z + 0.6, exc_z + 0.5)

    # 1. Underground Terrain Strata Layers
    if show_strata:
        strata = [
            (0.0, "#1E3A5F", 0.28, "Surface Layer (0.0 m)"),
            (-0.8, "#162A45", 0.14, "Subgrade Horizon (-0.8 m)"),
            (-1.8, "#102036", 0.12, "Deep Utility Strata (-1.8 m)"),
            (-round(floor_depth, 2), "#0A1526", 0.22, f"Base Horizon (-{floor_depth:.1f} m)"),
        ]
        for z_lvl, col, opac, lbl in strata:
            if z_lvl < -floor_depth - 0.05:
                continue
            fig.add_trace(
                go.Mesh3d(
                    x=[0.0, max_x, max_x, 0.0],
                    y=[min_y, min_y, max_y, max_y],
                    z=[z_lvl, z_lvl, z_lvl, z_lvl],
                    i=[0, 0],
                    j=[1, 2],
                    k=[2, 3],
                    color=col,
                    opacity=opac,
                    name=lbl,
                    showlegend=True,
                    hoverinfo="name",
                )
            )

    # 2. Surface GPR Survey Transects
    for s in scans:
        y_m = float(s["survey_line_y_m"])
        fig.add_trace(
            go.Scatter3d(
                x=[0.0, float(s["scan_length_m"])],
                y=[y_m, y_m],
                z=[0.02, 0.02],
                mode="lines",
                line={"color": "#64748B", "width": 3, "dash": "dot"},
                name=f"Survey Line: {s['scan_name']}",
                showlegend=False,
                hovertext=f"Transect {s['scan_name']} ({s['dataset_type'].upper()})",
                hoverinfo="text",
            )
        )

    # 3. 3D Reconstructed Utility Routes
    if show_routes and route_result:
        for rt in route_result.get("routes", []):
            cls_name = rt["utility_class"]
            meta = UTILITY_METADATA.get(cls_name, {})
            color = str(meta.get("color", "#38BDF8"))
            for idx, seg in enumerate(rt.get("segments", [])):
                x1, y1, z1 = seg["from_pos"]
                x2, y2, z2 = seg["to_pos"]
                uncertain = seg["status"] == "uncertain"
                fig.add_trace(
                    go.Scatter3d(
                        x=[x1, x2],
                        y=[y1, y2],
                        z=[-z1, -z2],
                        mode="lines",
                        line={
                            "color": color,
                            "width": 9 if not uncertain else 5,
                            "dash": "dash" if uncertain else "solid",
                        },
                        name=f"{rt['route_id']} · {meta.get('label', cls_name)} ({'Uncertain' if uncertain else 'Connected'})",
                        showlegend=(idx == 0),
                        hovertext=f"{rt['route_id']} | {seg['status'].upper()}<br>{seg['reason']}",
                        hoverinfo="text",
                    )
                )

        gaps = route_result.get("missing_sections", [])
        if gaps:
            fig.add_trace(
                go.Scatter3d(
                    x=[g["expected_x_m"] for g in gaps],
                    y=[g["expected_y_m"] for g in gaps],
                    z=[-float(g["expected_depth_m"]) for g in gaps],
                    mode="markers",
                    marker={"size": 7, "symbol": "x", "color": THEME["warning"]},
                    name="Missing Section / Gap",
                    hovertext=[f"{g['route_id']}: {g['reason']}" for g in gaps],
                    hoverinfo="text",
                )
            )

    # 4. 3D Utility Detection Nodes (with distinct colors, depth labels & calibration/simulated tags)
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in active:
        by_cls.setdefault(d["utility_class"], []).append(d)

    for cls_name, items in by_cls.items():
        meta = UTILITY_METADATA.get(cls_name, {})
        labels = []
        for d in items:
            cal_tag = "CAL" if d.get("is_calibrated") else "EST"
            sim_tag = "·SIM" if d.get("dataset_type") == "simulated" else ""
            prefix = "" if d.get("is_calibrated") else "~"
            labels.append(f"{prefix}{d['estimated_depth_m']:.2f}m [{cal_tag}{sim_tag}]")

        fig.add_trace(
            go.Scatter3d(
                x=[d["horizontal_pos_m"] for d in items],
                y=[d.get("survey_y_m", 0.0) for d in items],
                z=[-float(d["estimated_depth_m"]) for d in items],
                mode="markers+text" if show_depth_labels else "markers",
                marker={
                    "size": 7,
                    "color": str(meta.get("color", "#38BDF8")),
                    "symbol": ["circle" if d.get("is_calibrated") else "diamond-open" for d in items],
                    "line": {"width": 1.5, "color": "#FFFFFF"},
                },
                text=labels if show_depth_labels else None,
                textposition="top center",
                textfont={"size": 10, "color": "#E2E8F0"},
                name=str(meta.get("label", cls_name)),
                hovertext=[
                    (
                        f"<b>{meta.get('label', cls_name)}</b> (#{d['id']})<br>"
                        f"Origin: {str(d.get('dataset_type', 'real')).upper()}<br>"
                        f"X={d['horizontal_pos_m']:.2f}m, Y={d.get('survey_y_m', 0.0):.2f}m<br>"
                        f"Depth={d['estimated_depth_m']:.2f}±{d.get('depth_uncertainty_m', 0):.2f}m<br>"
                        f"Status: {'CALIBRATED' if d.get('is_calibrated') else 'ESTIMATED / UNCALIBRATED'}"
                    )
                    for d in items
                ],
                hoverinfo="text",
            )
        )

    # 5. Proposed Excavation Prism (semi-transparent volume + wireframe)
    if excavation_zone:
        x0, x1 = excavation_zone["x_min_m"], excavation_zone["x_max_m"]
        y0, y1 = excavation_zone["y_min_m"], excavation_zone["y_max_m"]
        z1 = -float(excavation_zone["depth_m"])
        fig.add_trace(
            go.Mesh3d(
                x=[x0, x1, x1, x0, x0, x1, x1, x0],
                y=[y0, y0, y1, y1, y0, y0, y1, y1],
                z=[0, 0, 0, 0, z1, z1, z1, z1],
                i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
                j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                color="#EF4444",
                opacity=0.14,
                name=f"Excavation Volume ({excavation_zone['depth_m']:.2f} m)",
                hoverinfo="name",
            )
        )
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
                name="Excavation Boundary",
                showlegend=False,
            )
        )

    cam_presets = {
        "isometric": {"eye": {"x": 1.45, "y": -1.55, "z": 0.95}},
        "top": {"eye": {"x": 0.01, "y": 0.01, "z": 2.3}},
        "cross_section": {"eye": {"x": 0.0, "y": -2.2, "z": 0.15}},
    }

    layout = _base_layout("3D Subsurface Digital Twin (Negative Z = Depth Below Ground)", height)
    layout["scene"] = {
        "xaxis": {"title": "Scan Distance X (m)", "backgroundcolor": "#060F1E", "gridcolor": "#162640"},
        "yaxis": {"title": "Survey Line Y (m)", "backgroundcolor": "#060F1E", "gridcolor": "#162640"},
        "zaxis": {"title": "Depth / Elevation (m)", "backgroundcolor": "#060F1E", "gridcolor": "#162640"},
        "bgcolor": "#050C18",
        "camera": cam_presets.get(camera_view, cam_presets["isometric"]),
        "aspectmode": "manual",
        "aspectratio": {"x": 1.4, "y": 1.0, "z": 0.65},
    }
    fig.update_layout(**layout)
    return fig


def build_utility_distribution_chart(detections: List[Dict[str, Any]], height: int = 320) -> go.Figure:
    """Overview Donut Chart of detected utility types from SQLite records."""
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    counts = {cls: sum(1 for d in active if d["utility_class"] == cls) for cls in UTILITY_CLASSES}
    labels = [str(UTILITY_METADATA[c]["label"]) for c in UTILITY_CLASSES if counts[c] > 0]
    values = [counts[c] for c in UTILITY_CLASSES if counts[c] > 0]
    colors = [str(UTILITY_METADATA[c]["color"]) for c in UTILITY_CLASSES if counts[c] > 0]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker={"colors": colors, "line": {"color": THEME["bg_primary"], "width": 2}},
            textinfo="label+value",
            textfont={"size": 11, "color": THEME["text_primary"]},
        )
    )
    layout = _base_layout("Utility Type Distribution", height)
    layout["showlegend"] = False
    layout["margin"] = {"l": 16, "r": 16, "t": 44, "b": 16}
    fig.update_layout(**layout)
    return fig


def build_scan_quality_overview_chart(scans: List[Dict[str, Any]], height: int = 320) -> go.Figure:
    """Overview Bar Chart of GPR scan quality scores."""
    names = [s["scan_name"][:18] for s in scans]
    scores = [float(s.get("quality_score") or 0.0) for s in scans]
    colors = [
        THEME["success"] if sc >= 75 else (THEME["warning"] if sc >= 50 else THEME["danger"])
        for sc in scores
    ]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=scores,
            marker_color=colors,
            text=[f"{s:.0f}" for s in scores],
            textposition="outside",
        )
    )
    layout = _base_layout("Scan Quality Overview (0-100)", height)
    layout["yaxis"] = {"title": "Quality Score", "range": [0, 112], "gridcolor": "#152238"}
    layout["xaxis"] = {"gridcolor": "#152238"}
    layout["margin"] = {"l": 40, "r": 16, "t": 44, "b": 48}
    fig.update_layout(**layout)
    return fig


def build_excavation_clearance_chart(
    detections: List[Dict[str, Any]],
    risk_result: Dict[str, Any],
    height: int = 410,
) -> go.Figure:
    """Section 6: Dedicated Underground Utility Clearance Visualization (X vs Depth with Excavation + Buffer)."""
    ez = risk_result["excavation_zone"]
    x0, x1 = ez["x_min_m"], ez["x_max_m"]
    z_exc = ez["depth_m"]
    buf = ez["safety_buffer_m"]

    fig = go.Figure()

    # Safety buffer halo around excavation prism
    fig.add_shape(
        type="rect",
        x0=x0 - buf,
        y0=0.0,
        x1=x1 + buf,
        y1=z_exc + buf,
        line={"color": "#F59E0B", "width": 2, "dash": "dash"},
        fillcolor="rgba(245, 158, 11, 0.08)",
    )
    # Proposed excavation cut
    fig.add_shape(
        type="rect",
        x0=x0,
        y0=0.0,
        x1=x1,
        y1=z_exc,
        line={"color": "#EF4444", "width": 2.5},
        fillcolor="rgba(239, 68, 68, 0.22)",
    )

    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="lines",
            line={"color": "#EF4444", "width": 4}, name="Proposed Excavation Cut",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None], y=[None], mode="lines",
            line={"color": "#F59E0B", "width": 2, "dash": "dash"}, name=f"Safety Buffer (+{buf:.2f} m)",
        )
    )

    active = [d for d in detections if d.get("verification_status") != "rejected"]
    conflict_map = {c["detection_id"]: c for c in risk_result.get("conflicts", [])}

    for cls_name in UTILITY_CLASSES:
        items = [d for d in active if d["utility_class"] == cls_name]
        if not items:
            continue
        meta = UTILITY_METADATA[cls_name]
        fig.add_trace(
            go.Scatter(
                x=[d["horizontal_pos_m"] for d in items],
                y=[d["estimated_depth_m"] for d in items],
                mode="markers+text",
                marker={
                    "size": 13,
                    "color": str(meta["color"]),
                    "line": {
                        "width": 2.5,
                        "color": [
                            "#EF4444" if conflict_map.get(d["id"], {}).get("risk_level") == "HIGH"
                            else ("#F59E0B" if conflict_map.get(d["id"], {}).get("risk_level") == "MEDIUM" else "#E2E8F0")
                            for d in items
                        ],
                    },
                },
                text=[
                    f"#{d['id']} ({conflict_map[d['id']]['effective_clearance_m']:.2f}m)"
                    if d["id"] in conflict_map else f"#{d['id']}"
                    for d in items
                ],
                textposition="top center",
                name=str(meta["label"]),
            )
        )

    layout = _base_layout("Underground Utility Clearance Envelope (Cross-Section X vs Depth)", height)
    layout["xaxis"] = {"title": "Horizontal Distance X (m)", "gridcolor": "#152238"}
    layout["yaxis"] = {"title": "Depth Below Surface (m)", "autorange": "reversed", "gridcolor": "#152238"}
    fig.update_layout(**layout)
    return fig


def build_gps_survey_map(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    height: int = 480,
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
                line={"width": 3, "color": "#00E5FF"},
                marker={"size": 8, "color": "#00E5FF"},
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

    layout = _base_layout("GPS Survey Map (Genuine Survey Coordinates Only)", height)
    layout["map"] = {
        "style": "carto-darkmatter",
        "center": {"lat": center_lat, "lon": center_lon},
        "zoom": 17,
    }
    fig.update_layout(**layout)
    return fig


def build_sim_vs_real_chart(evaluations: List[Dict[str, Any]], height: int = 400) -> go.Figure:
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
                marker_color="#00E5FF",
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

    layout = _base_layout("Simulated vs Real GPR Model Performance Comparison", height)
    layout["barmode"] = "group"
    layout["yaxis"] = {"title": "Score (0.0 - 1.0)", "range": [0, 1.05], "gridcolor": "#152238"}
    layout["xaxis"] = {"gridcolor": "#152238"}
    fig.update_layout(**layout)
    return fig


def build_confusion_matrix_chart(
    cm_matrix: List[List[float]],
    cm_labels: List[str],
    height: int = 380,
) -> go.Figure:
    """Render YOLO11 confusion matrix heatmap in dark navy/cyan engineering styling."""
    z = [[round(float(v), 2) for v in row] for row in cm_matrix]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=cm_labels[: len(z[0])] if z else cm_labels,
            y=cm_labels[: len(z)],
            colorscale=[[0.0, "#050C18"], [0.4, "#13315C"], [1.0, "#00E5FF"]],
            text=[[str(int(round(v))) for v in row] for row in z],
            texttemplate="%{text}",
            textfont={"color": "#F8FAFC", "size": 12},
            showscale=True,
        )
    )
    layout = _base_layout("YOLO11 Confusion Matrix (Predicted vs Ground Truth)", height)
    layout["xaxis"] = {"title": "True Class", "gridcolor": "#152238"}
    layout["yaxis"] = {"title": "Predicted Class", "autorange": "reversed", "gridcolor": "#152238"}
    fig.update_layout(**layout)
    return fig
