"""Feature C: Smart Excavation Risk Planner using transparent, rule-based spatial conflict analysis."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from subsurface.config import UTILITY_METADATA

DECISION_SUPPORT_DISCLAIMER = (
    "DECISION SUPPORT ONLY — NOT A GUARANTEE OF EXCAVATION SAFETY. "
    "GPR accuracy depends on soil conductivity, moisture, clutter, and calibration. "
    "Always verify utility locations via official utility records, electromagnetic locators, "
    "and non-destructive hand-potholing / vacuum excavation before mechanical digging."
)


def _point_to_box_clearance(
    px: float,
    py: float,
    pz: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_exc_max: float,
) -> Dict[str, float]:
    """Compute horizontal, vertical, and 3D Euclidean clearance from point (px, py, pz) to excavation volume [x_min..x_max, y_min..y_max, 0..z_exc_max]."""
    dx = max(x_min - px, 0.0, px - x_max)
    dy = max(y_min - py, 0.0, py - y_max)
    # Excavation runs from surface z=0 down to z_exc_max
    dz = max(0.0, pz - z_exc_max) if pz >= 0.0 else abs(pz)

    horiz_clearance = math.hypot(dx, dy)
    clearance_3d = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    inside_footprint = (dx == 0.0 and dy == 0.0)
    within_depth = pz <= z_exc_max
    return {
        "dx_m": round(dx, 3),
        "dy_m": round(dy, 3),
        "dz_m": round(dz, 3),
        "horizontal_clearance_m": round(horiz_clearance, 3),
        "clearance_3d_m": round(clearance_3d, 3),
        "inside_footprint": inside_footprint,
        "within_excavation_depth": within_depth,
    }


def evaluate_excavation_risk(
    detections: List[Dict[str, Any]],
    x_min_m: float,
    x_max_m: float,
    y_min_m: float,
    y_max_m: float,
    excavation_depth_m: float,
    safety_buffer_m: float = 1.0,
    routes: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Assess excavation risk against detected utilities and reconstructed routes using transparent rules.

    Rules:
    - Effective clearance = 3D distance minus utility radius and depth uncertainty margin.
    - HIGH RISK: Utility intersects excavation envelope OR effective clearance <= 0.5 * safety_buffer_m
      (or electrical/water line within 0.6 m effective clearance).
    - MEDIUM RISK: Effective clearance <= safety_buffer_m OR uncalibrated utility inside 1.5 * safety_buffer_m.
    - LOW RISK: All utilities have effective clearance > safety_buffer_m (or none detected nearby).
    """
    x_lo, x_hi = min(x_min_m, x_max_m), max(x_min_m, x_max_m)
    y_lo, y_hi = min(y_min_m, y_max_m), max(y_min_m, y_max_m)
    z_exc = max(0.1, float(excavation_depth_m))
    buf = max(0.2, float(safety_buffer_m))

    active_dets = [d for d in detections if d.get("verification_status") != "rejected"]
    conflicts: List[Dict[str, Any]] = []

    for det in active_dets:
        cls_name = det["utility_class"]
        meta = UTILITY_METADATA.get(cls_name, {})
        radius_m = float(meta.get("default_radius_m", 0.1))
        uncert_m = float(det.get("depth_uncertainty_m", 0.15))

        geom = _point_to_box_clearance(
            px=float(det["horizontal_pos_m"]),
            py=float(det.get("survey_y_m", 0.0)),
            pz=float(det["estimated_depth_m"]),
            x_min=x_lo,
            x_max=x_hi,
            y_min=y_lo,
            y_max=y_hi,
            z_exc_max=z_exc,
        )

        # Conservative effective clearance subtracts pipe radius and depth uncertainty
        effective_clearance = max(0.0, geom["clearance_3d_m"] - radius_m - 0.5 * uncert_m)
        is_critical_asset = cls_name in ("electrical_cable", "water_pipeline")

        triggers: List[str] = []
        if geom["inside_footprint"] and geom["within_excavation_depth"]:
            risk_level = "HIGH"
            triggers.append("Direct spatial intersection with proposed excavation prism")
        elif effective_clearance <= 0.5 * buf or (is_critical_asset and effective_clearance <= 0.6):
            risk_level = "HIGH"
            triggers.append(
                f"Effective 3D clearance ({effective_clearance:.2f} m) within critical strike zone"
            )
        elif effective_clearance <= buf or (not det.get("is_calibrated") and geom["clearance_3d_m"] <= 1.5 * buf):
            risk_level = "MEDIUM"
            triggers.append(
                f"Utility within safety buffer ({buf:.2f} m); effective clearance = {effective_clearance:.2f} m"
            )
        else:
            risk_level = "LOW"
            triggers.append(f"Clearance ({effective_clearance:.2f} m) exceeds safety buffer ({buf:.2f} m)")

        if not det.get("is_calibrated"):
            triggers.append(f"Uncalibrated depth (+/- {uncert_m:.2f} m uncertainty applied)")
        if det.get("verification_status") == "pending":
            triggers.append("Detection pending engineer verification")

        # Only include utilities within 2.5x buffer or all if medium/high
        if risk_level in ("HIGH", "MEDIUM") or geom["clearance_3d_m"] <= max(2.5 * buf, 2.5):
            conflicts.append(
                {
                    "detection_id": det["id"],
                    "scan_id": det["scan_id"],
                    "utility_class": cls_name,
                    "utility_label": str(meta.get("label", cls_name)),
                    "risk_level": risk_level,
                    "pos_x_m": det["horizontal_pos_m"],
                    "pos_y_m": det.get("survey_y_m", 0.0),
                    "depth_m": det["estimated_depth_m"],
                    "is_calibrated": bool(det.get("is_calibrated", False)),
                    "verification_status": det.get("verification_status", "pending"),
                    "clearance_3d_m": geom["clearance_3d_m"],
                    "effective_clearance_m": round(effective_clearance, 3),
                    "rule_triggers": triggers,
                    "safety_note": str(meta.get("safety_note", "")),
                }
            )

    # Check interpolated route segments passing across the excavation footprint
    route_crossings: List[str] = []
    for rt in routes or []:
        for seg in rt.get("segments", []):
            x1, y1, z1 = seg["from_pos"]
            x2, y2, z2 = seg["to_pos"]
            mid_x, mid_y, mid_z = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)
            mid_geom = _point_to_box_clearance(mid_x, mid_y, mid_z, x_lo, x_hi, y_lo, y_hi, z_exc)
            if mid_geom["clearance_3d_m"] <= buf:
                route_crossings.append(
                    f"{rt['route_id']} ({rt['utility_class']}) segment passes within {mid_geom['clearance_3d_m']:.2f} m of excavation zone ({seg['status']})."
                )

    conflicts.sort(key=lambda c: ({"HIGH": 0, "MEDIUM": 1, "LOW": 2}[c["risk_level"]], c["effective_clearance_m"]))

    if any(c["risk_level"] == "HIGH" for c in conflicts):
        overall_risk = "HIGH"
    elif any(c["risk_level"] == "MEDIUM" for c in conflicts) or route_crossings:
        overall_risk = "MEDIUM"
    else:
        overall_risk = "LOW"

    recommendations = _build_recommendations(overall_risk, conflicts, route_crossings, buf)

    return {
        "overall_risk": overall_risk,
        "excavation_zone": {
            "x_min_m": x_lo,
            "x_max_m": x_hi,
            "y_min_m": y_lo,
            "y_max_m": y_hi,
            "depth_m": z_exc,
            "safety_buffer_m": buf,
        },
        "conflicts": conflicts,
        "route_crossings": route_crossings,
        "recommendations": recommendations,
        "disclaimer": DECISION_SUPPORT_DISCLAIMER,
    }


def _build_recommendations(
    overall_risk: str,
    conflicts: List[Dict[str, Any]],
    route_crossings: List[str],
    buffer_m: float,
) -> List[str]:
    recs: List[str] = []
    if overall_risk == "HIGH":
        recs.append("STOP mechanical excavation in the flagged zone until physical daylighting (potholing/vacuum excavation) confirms exact utility depth and alignment.")
    if any(c["utility_class"] == "electrical_cable" and c["risk_level"] in ("HIGH", "MEDIUM") for c in conflicts):
        recs.append("Electrical cable hazard nearby: coordinate lock-out/tag-out or de-energization with power utility operator and use insulated hand tools.")
    if any(c["utility_class"] == "water_pipeline" and c["risk_level"] in ("HIGH", "MEDIUM") for c in conflicts):
        recs.append("Pressurized water pipeline conflict: identify nearest isolation valves and maintain hand-digging within the buffer zone.")
    if any(not c["is_calibrated"] for c in conflicts):
        recs.append("One or more nearby detections are UNCALIBRATED: perform soil permittivity / known-depth velocity calibration before relying on depth estimates.")
    if any(c["verification_status"] == "pending" for c in conflicts):
        recs.append("Pending AI detections exist near the excavation zone: complete human Detection Verification prior to sign-off.")
    if route_crossings:
        recs.append("Reconstructed continuous utility route(s) traverse the proposed boundary; treat interpolated segments as active clearance zones.")
    if overall_risk == "LOW":
        recs.append(f"No utilities detected within the {buffer_m:.2f} m safety buffer, but standard utility-clearance call-before-you-dig protocols still apply.")
    return recs


def evaluate_stop_alerts(
    detections: List[Dict[str, Any]],
    stop_clearance_m: float = 0.75,
    warning_clearance_m: float = 1.50,
    proposed_cut_depth_m: float = 1.20,
    x_min_m: float | None = None,
    x_max_m: float | None = None,
    y_min_m: float | None = None,
    y_max_m: float | None = None,
) -> Dict[str, Any]:
    """Evaluate active detections for immediate STOP or WARNING excavation alerts.

    Supports both spatial prism bounds (when x_min..y_max provided) and vertical cut-depth
    clearance checks along a portable GPR sweep.
    """
    active = [d for d in detections if d.get("verification_status") != "rejected"]
    stop_thr = max(0.1, float(stop_clearance_m))
    warn_thr = max(stop_thr + 0.1, float(warning_clearance_m))
    cut_depth = max(0.1, float(proposed_cut_depth_m))

    stop_alerts: List[Dict[str, Any]] = []
    warning_alerts: List[Dict[str, Any]] = []

    use_box = None not in (x_min_m, x_max_m, y_min_m, y_max_m)
    if use_box:
        x_lo, x_hi = min(float(x_min_m), float(x_max_m)), max(float(x_min_m), float(x_max_m))
        y_lo, y_hi = min(float(y_min_m), float(y_max_m)), max(float(y_min_m), float(y_max_m))

    for det in active:
        cls_name = det["utility_class"]
        meta = UTILITY_METADATA.get(cls_name, {})
        radius_m = float(meta.get("default_radius_m", 0.1))
        uncert_m = float(det.get("depth_uncertainty_m", 0.15))
        depth_m = float(det["estimated_depth_m"])

        if use_box:
            geom = _point_to_box_clearance(
                float(det["horizontal_pos_m"]),
                float(det.get("survey_y_m", 0.0)),
                depth_m,
                x_lo, x_hi, y_lo, y_hi, cut_depth,
            )
            raw_clear = geom["clearance_3d_m"]
        else:
            raw_clear = max(0.0, depth_m - cut_depth)

        eff_clear = round(max(0.0, raw_clear - radius_m - 0.5 * uncert_m), 3)
        cal_note = "Calibrated" if det.get("is_calibrated") else f"UNCALIBRATED (+/- {uncert_m:.2f} m)"

        if eff_clear <= stop_thr:
            reason = (
                f"{meta.get('label', cls_name)} detected at depth {depth_m:.2f} m ({cal_note}) — "
                f"effective clearance {eff_clear:.2f} m <= STOP threshold {stop_thr:.2f} m."
            )
            stop_alerts.append(
                {
                    "detection_id": det["id"],
                    "scan_id": det["scan_id"],
                    "utility_class": cls_name,
                    "utility_label": str(meta.get("label", cls_name)),
                    "severity": "STOP",
                    "estimated_clearance_m": eff_clear,
                    "estimated_depth_m": depth_m,
                    "is_calibrated": bool(det.get("is_calibrated", False)),
                    "reason": reason,
                }
            )
        elif eff_clear <= warn_thr:
            reason = (
                f"{meta.get('label', cls_name)} within caution zone: effective clearance "
                f"{eff_clear:.2f} m <= warning threshold {warn_thr:.2f} m ({cal_note})."
            )
            warning_alerts.append(
                {
                    "detection_id": det["id"],
                    "scan_id": det["scan_id"],
                    "utility_class": cls_name,
                    "utility_label": str(meta.get("label", cls_name)),
                    "severity": "WARNING",
                    "estimated_clearance_m": eff_clear,
                    "estimated_depth_m": depth_m,
                    "is_calibrated": bool(det.get("is_calibrated", False)),
                    "reason": reason,
                }
            )

    stop_alerts.sort(key=lambda a: a["estimated_clearance_m"])
    warning_alerts.sort(key=lambda a: a["estimated_clearance_m"])
    state = "STOP" if stop_alerts else ("WARNING" if warning_alerts else "CLEAR")
    return {
        "state": state,
        "stop_threshold_m": stop_thr,
        "warning_threshold_m": warn_thr,
        "proposed_cut_depth_m": cut_depth,
        "stop_alerts": stop_alerts,
        "warning_alerts": warning_alerts,
        "disclaimer": DECISION_SUPPORT_DISCLAIMER,
    }


def trigger_audible_buzzer(
    enabled: bool = True,
    pulses: int = 2,
    freq_hz: int = 1850,
    duration_ms: int = 160,
) -> Dict[str, Any]:
    """Trigger an audible STOP buzzer via OS speaker (winsound on Windows) plus browser Web Audio script.

    Gracefully handles headless or audio-less environments without failing.
    """
    if not enabled:
        return {"triggered": False, "channel": "muted", "webaudio_html": ""}

    hw_ok = False
    try:
        import winsound

        for _ in range(max(1, min(3, int(pulses)))):
            winsound.Beep(int(freq_hz), int(duration_ms))
        hw_ok = True
    except Exception:
        hw_ok = False

    # Browser Web Audio tone snippet for Streamlit UI audio feedback
    webaudio_html = f"""
    <script>
    (function() {{
        try {{
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return;
            const ctx = new AudioCtx();
            const now = ctx.currentTime;
            for (let i = 0; i < {int(pulses)}; i++) {{
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'square';
                osc.frequency.setValueAtTime({int(freq_hz)}, now + i * 0.24);
                gain.gain.setValueAtTime(0.12, now + i * 0.24);
                gain.gain.exponentialRampToValueAtTime(0.001, now + i * 0.24 + {duration_ms / 1000.0:.2f});
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now + i * 0.24);
                osc.stop(now + i * 0.24 + {duration_ms / 1000.0:.2f});
            }}
        }} catch (e) {{}}
    }})();
    </script>
    """
    channel = "winsound+webaudio" if hw_ok else "webaudio_fallback"
    return {"triggered": True, "hardware_beep": hw_ok, "channel": channel, "webaudio_html": webaudio_html}
