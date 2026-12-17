"""GPR electromagnetic wave physics, depth calibration, and survey coordinate projection."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from subsurface.config import SPEED_OF_LIGHT_M_PER_NS


def velocity_from_permittivity(epsilon_r: float) -> float:
    """Compute EM wave velocity v = c / sqrt(epsilon_r) in meters/nanosecond."""
    eps = max(1.0, float(epsilon_r))
    return SPEED_OF_LIGHT_M_PER_NS / math.sqrt(eps)


def permittivity_from_velocity(velocity_m_per_ns: float) -> float:
    """Compute relative dielectric permittivity epsilon_r = (c / v)^2."""
    v = max(0.01, min(SPEED_OF_LIGHT_M_PER_NS, float(velocity_m_per_ns)))
    return (SPEED_OF_LIGHT_M_PER_NS / v) ** 2


def estimate_hyperbola_apex_y(bbox: Tuple[float, float, float, float]) -> float:
    """Estimate hyperbola apex Y pixel within a bounding box.

    In GPR B-scans, the true utility crown corresponds to the hyperbola apex near
    the top 15-22% of the reflection bounding box rather than the box centroid.
    """
    _, y1, _, y2 = bbox
    return float(y1 + 0.18 * max(1.0, y2 - y1))


def compute_detection_physics(
    bbox: Tuple[float, float, float, float],
    image_width_px: int,
    image_height_px: int,
    scan_length_m: float,
    time_window_ns: float,
    time_zero_ns: float,
    velocity_m_per_ns: float,
    is_calibrated: bool,
    survey_line_y_m: float = 0.0,
) -> Dict[str, float | bool]:
    """Convert pixel bounding box coordinates into horizontal distance, two-way travel time, and depth."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w_px = max(1.0, float(image_width_px))
    h_px = max(1.0, float(image_height_px))

    center_x_px = (x1 + x2) / 2.0
    apex_y_px = estimate_hyperbola_apex_y((x1, y1, x2, y2))

    horizontal_pos_m = (center_x_px / w_px) * max(0.1, float(scan_length_m))
    raw_time_ns = (apex_y_px / h_px) * max(1.0, float(time_window_ns))
    effective_time_ns = max(0.0, raw_time_ns - float(time_zero_ns))

    # Depth d = (v * t) / 2 (two-way travel time)
    depth_m = (float(velocity_m_per_ns) * effective_time_ns) / 2.0

    # Uncertainty estimate: calibrated scans ~ +/- 8% + 0.05m antenna picking tolerance;
    # uncalibrated scans carry much larger uncertainty (+/- 25% + 0.20m) due to unknown soil eps_r/t0.
    if is_calibrated:
        uncertainty_m = round(0.05 + 0.08 * depth_m, 3)
    else:
        uncertainty_m = round(0.20 + 0.25 * depth_m, 3)

    return {
        "center_x_px": round(center_x_px, 2),
        "apex_y_px": round(apex_y_px, 2),
        "horizontal_pos_m": round(horizontal_pos_m, 3),
        "survey_y_m": round(float(survey_line_y_m), 3),
        "travel_time_ns": round(effective_time_ns, 3),
        "estimated_depth_m": round(depth_m, 3),
        "depth_uncertainty_m": uncertainty_m,
        "is_calibrated": bool(is_calibrated),
    }


def calibrate_velocity_from_known_target(
    known_depth_m: float,
    measured_apex_y_px: float,
    image_height_px: int,
    time_window_ns: float,
    time_zero_ns: float,
) -> Dict[str, float]:
    """Back-calculate soil EM velocity and permittivity from a known ground-truth utility depth."""
    h_px = max(1.0, float(image_height_px))
    t_raw = (float(measured_apex_y_px) / h_px) * float(time_window_ns)
    t_eff = max(0.5, t_raw - float(time_zero_ns))
    v = (2.0 * float(known_depth_m)) / t_eff
    v_clamped = max(0.03, min(SPEED_OF_LIGHT_M_PER_NS, v))
    eps_r = permittivity_from_velocity(v_clamped)
    return {
        "velocity_m_per_ns": round(v_clamped, 5),
        "soil_permittivity": round(eps_r, 2),
        "effective_time_ns": round(t_eff, 3),
    }


def interpolate_gps_along_scan(
    horizontal_pos_m: float,
    scan_length_m: float,
    start_lat: Optional[float],
    start_lon: Optional[float],
    end_lat: Optional[float],
    end_lon: Optional[float],
) -> Tuple[Optional[float], Optional[float]]:
    """Linearly project detection position along user-provided scan GPS endpoints.

    Returns (None, None) whenever genuine GPS coordinates are absent.
    """
    if start_lat is None or start_lon is None:
        return None, None
    if end_lat is None or end_lon is None:
        return round(float(start_lat), 7), round(float(start_lon), 7)

    frac = max(0.0, min(1.0, float(horizontal_pos_m) / max(0.1, float(scan_length_m))))
    lat = float(start_lat) + frac * (float(end_lat) - float(start_lat))
    lon = float(start_lon) + frac * (float(end_lon) - float(start_lon))
    return round(lat, 7), round(lon, 7)
