"""Physics-inspired Simulated GPR B-Scan & YOLO11 Dataset Generator.

Explicitly tagged as SIMULATED data for academic training, benchmarking,
and Sim-vs-Real domain gap evaluation.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from subsurface.config import (
    SAMPLE_SCANS_DIR,
    SIMULATED_DATASET_DIR,
    UTILITY_CLASSES,
)
from subsurface.physics import velocity_from_permittivity


def _ricker_wavelet(dt: np.ndarray, freq_ghz: float = 0.45) -> np.ndarray:
    """Zero-phase Ricker wavelet representing a GPR antenna pulse."""
    pi2_f2_t2 = (np.pi * freq_ghz * dt) ** 2
    return (1.0 - 2.0 * pi2_f2_t2) * np.exp(-pi2_f2_t2)


def generate_simulated_bscan(
    width_px: int = 640,
    height_px: int = 480,
    scan_length_m: float = 10.0,
    time_window_ns: float = 60.0,
    time_zero_ns: float = 2.0,
    soil_permittivity: float = 10.0,
    targets: List[Dict[str, Any]] | None = None,
    noise_level: float = 0.14,
    clutter_level: float = 0.10,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Synthesize a realistic GPR B-scan image and exact YOLO bounding box annotations.

    Returns (rgb_uint8_image, target_annotations).
    """
    rng = np.random.default_rng(seed)
    v = velocity_from_permittivity(soil_permittivity)

    x_m = np.linspace(0.0, scan_length_m, width_px, dtype=np.float32)
    t_ns = np.linspace(0.0, time_window_ns, height_px, dtype=np.float32)
    X, T = np.meshgrid(x_m, t_ns)

    # Background soil response: direct air/ground wave near time_zero + subtle stratified layers
    signal = np.zeros((height_px, width_px), dtype=np.float32)
    signal += 0.75 * _ricker_wavelet(T - time_zero_ns, freq_ghz=0.40)
    signal += 0.35 * _ricker_wavelet(T - (time_zero_ns + 3.2), freq_ghz=0.35)

    # Soil horizon strata (gentle undulating background reflection)
    for _ in range(rng.integers(2, 4)):
        t_layer = rng.uniform(0.25 * time_window_ns, 0.85 * time_window_ns)
        amp = rng.uniform(0.05, 0.12)
        undulation = 1.2 * np.sin(0.6 * X + rng.uniform(0, 6.28))
        signal += amp * _ricker_wavelet(T - (t_layer + undulation), freq_ghz=0.25)

    if targets is None:
        n_targets = int(rng.integers(2, 5))
        targets = []
        xs = np.sort(rng.uniform(1.2, scan_length_m - 1.2, size=n_targets))
        for x0 in xs:
            cls_name = str(rng.choice(UTILITY_CLASSES))
            depth_m = float(rng.uniform(0.45, 2.15))
            targets.append({"utility_class": cls_name, "x_m": float(x0), "depth_m": depth_m})

    annotations: List[Dict[str, Any]] = []
    for tgt in targets:
        cls_name = tgt["utility_class"]
        x0 = float(tgt["x_m"])
        depth_m = float(tgt["depth_m"])
        t0_apex = time_zero_ns + (2.0 * depth_m) / v

        # Hyperbola two-way travel time equation: t(x) = sqrt(t0^2 + 4*(x - x0)^2 / v^2)
        t_hyp = np.sqrt(t0_apex ** 2 + (4.0 * (X - x0) ** 2) / (v ** 2))

        # Class-specific electromagnetic signature differences (polarity, ringing, amplitude, width)
        if cls_name == "water_pipeline":
            amp = 0.95 * np.exp(-0.22 * depth_m)
            freq = 0.38
            polarity = 1.0
            ringing = 0.35
        elif cls_name == "drainage_pipeline":
            amp = 0.85 * np.exp(-0.20 * depth_m)
            freq = 0.30  # wider signature for larger pipe diameter
            polarity = -1.0  # air-filled cavity phase reversal
            ringing = 0.45
        elif cls_name == "electrical_cable":
            amp = 0.90 * np.exp(-0.25 * depth_m)
            freq = 0.52  # sharper metallic reflection
            polarity = 1.0
            ringing = 0.55  # metallic multiple ringing
        else:  # communication_cable
            amp = 0.65 * np.exp(-0.28 * depth_m)
            freq = 0.55
            polarity = 0.85
            ringing = 0.25

        # Lateral attenuation along hyperbola tails
        lateral_decay = np.exp(-0.45 * ((X - x0) ** 2))
        hyp_wave = polarity * amp * lateral_decay * _ricker_wavelet(T - t_hyp, freq_ghz=freq)
        # Secondary ringing tail
        hyp_wave += ringing * polarity * amp * lateral_decay * _ricker_wavelet(T - (t_hyp + 2.4), freq_ghz=freq)
        signal += hyp_wave

        # Compute bounding box around visible hyperbola energy
        half_span_m = min(1.35, 0.45 + 0.35 * depth_m)
        x1_m = max(0.05, x0 - half_span_m)
        x2_m = min(scan_length_m - 0.05, x0 + half_span_m)
        t_tail = np.sqrt(t0_apex ** 2 + (4.0 * (half_span_m * 0.75) ** 2) / (v ** 2)) + 3.0
        t_top = max(0.5, t0_apex - 2.6)
        t_bot = min(time_window_ns - 0.5, t_tail)

        x1_px = float((x1_m / scan_length_m) * width_px)
        x2_px = float((x2_m / scan_length_m) * width_px)
        y1_px = float((t_top / time_window_ns) * height_px)
        y2_px = float((t_bot / time_window_ns) * height_px)

        if x2_px - x1_px >= 16 and y2_px - y1_px >= 16:
            annotations.append(
                {
                    "utility_class": cls_name,
                    "class_id": UTILITY_CLASSES.index(cls_name),
                    "x_m": round(x0, 3),
                    "depth_m": round(depth_m, 3),
                    "bbox": [round(x1_px, 2), round(y1_px, 2), round(x2_px, 2), round(y2_px, 2)],
                }
            )

    # Clutter (buried stones/roots) + Gaussian speckle noise
    for _ in range(int(rng.integers(3, 8))):
        cx = rng.uniform(0.3, scan_length_m - 0.3)
        ct = rng.uniform(time_zero_ns + 4.0, time_window_ns - 4.0)
        c_amp = rng.uniform(0.05, clutter_level)
        c_env = np.exp(-8.0 * (X - cx) ** 2) * _ricker_wavelet(T - ct, freq_ghz=0.65)
        signal += c_amp * c_env

    signal += rng.normal(0.0, noise_level, size=signal.shape).astype(np.float32)

    # Normalize to uint8 grayscale radargram (0..255)
    lo, hi = np.percentile(signal, [0.8, 99.2])
    norm = np.clip((signal - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    gray_u8 = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    return rgb, annotations


def create_simulated_yolo_dataset(
    output_dir: Path | str = SIMULATED_DATASET_DIR,
    num_train: int = 80,
    num_val: int = 24,
    seed: int = 42,
) -> Path:
    """Create a complete YOLO11-formatted Simulated GPR dataset (images, labels, data.yaml)."""
    root = Path(output_dir)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    splits = [("train", num_train), ("val", num_val)]
    for split, count in splits:
        for i in range(count):
            eps = float(rng.uniform(4.5, 18.0))
            scan_len = float(rng.choice([8.0, 10.0, 12.0]))
            t_win = float(rng.choice([50.0, 60.0, 75.0]))
            noise = float(rng.uniform(0.08, 0.22))
            img_rgb, anns = generate_simulated_bscan(
                width_px=640,
                height_px=480,
                scan_length_m=scan_len,
                time_window_ns=t_win,
                soil_permittivity=eps,
                noise_level=noise,
                seed=int(rng.integers(0, 1_000_000)),
            )
            stem = f"sim_gpr_{split}_{i:04d}"
            Image.fromarray(img_rgb).save(root / "images" / split / f"{stem}.png")

            lines = []
            for ann in anns:
                x1, y1, x2, y2 = ann["bbox"]
                xc = ((x1 + x2) / 2.0) / 640.0
                yc = ((y1 + y2) / 2.0) / 480.0
                bw = (x2 - x1) / 640.0
                bh = (y2 - y1) / 480.0
                lines.append(f"{ann['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    data_cfg = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(UTILITY_CLASSES),
        "names": {i: name for i, name in enumerate(UTILITY_CLASSES)},
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def create_sample_corridor_scans(output_dir: Path | str = SAMPLE_SCANS_DIR) -> Dict[str, Any]:
    """Generate 4 parallel simulated corridor GPR B-scans + matching sample GPS survey CSV.

    Clearly labeled as SIMULATED demo corridor data for testing multi-scan route reconstruction,
    depth calibration, 3D mapping, excavation risk planning, and GPS survey import.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Corridor layout: 4 parallel survey lines (y = 0, 2, 4, 6 m) crossing continuous utilities
    # Water pipeline runs ~ x = 2.4 -> 3.0 m, depth ~ 0.95 -> 1.05 m
    # Electrical cable runs ~ x = 5.5 -> 5.7 m, depth ~ 0.60 -> 0.65 m
    # Drainage pipeline runs ~ x = 7.8 -> 8.1 m, depth ~ 1.45 -> 1.50 m (missing in scan 3 to show gap!)
    scan_specs = [
        {
            "filename": "sim_corridor_line1_y0m.png",
            "survey_y_m": 0.0,
            "noise": 0.10,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.4, "depth_m": 0.95},
                {"utility_class": "electrical_cable", "x_m": 5.5, "depth_m": 0.62},
                {"utility_class": "drainage_pipeline", "x_m": 7.8, "depth_m": 1.45},
            ],
            "gps": (12.971600, 77.594600, 12.971600, 77.594710),
        },
        {
            "filename": "sim_corridor_line2_y2m.png",
            "survey_y_m": 2.0,
            "noise": 0.12,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.6, "depth_m": 0.98},
                {"utility_class": "electrical_cable", "x_m": 5.55, "depth_m": 0.60},
                {"utility_class": "drainage_pipeline", "x_m": 7.9, "depth_m": 1.48},
            ],
            "gps": (12.971618, 77.594600, 12.971618, 77.594710),
        },
        {
            "filename": "sim_corridor_line3_y4m.png",
            "survey_y_m": 4.0,
            "noise": 0.24,  # noisier scan so Quality Analyzer highlights difference!
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.8, "depth_m": 1.02},
                {"utility_class": "electrical_cable", "x_m": 5.65, "depth_m": 0.63},
                # drainage omitted intentionally to demonstrate missing section / gap detection
            ],
            "gps": (12.971636, 77.594600, 12.971636, 77.594710),
        },
        {
            "filename": "sim_corridor_line4_y6m.png",
            "survey_y_m": 6.0,
            "noise": 0.11,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 3.0, "depth_m": 1.05},
                {"utility_class": "electrical_cable", "x_m": 5.7, "depth_m": 0.65},
                {"utility_class": "drainage_pipeline", "x_m": 8.1, "depth_m": 1.50},
                {"utility_class": "communication_cable", "x_m": 4.2, "depth_m": 0.48},
            ],
            "gps": (12.971654, 77.594600, 12.971654, 77.594710),
        },
    ]

    csv_path = out / "sample_gps_survey.csv"
    manifest: List[Dict[str, Any]] = []
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scan_name",
                "survey_line_y_m",
                "scan_length_m",
                "time_window_ns",
                "time_zero_ns",
                "soil_permittivity",
                "gps_start_lat",
                "gps_start_lon",
                "gps_end_lat",
                "gps_end_lon",
                "gps_elevation_m",
            ]
        )
        for idx, spec in enumerate(scan_specs, start=1):
            img_rgb, anns = generate_simulated_bscan(
                width_px=640,
                height_px=480,
                scan_length_m=10.0,
                time_window_ns=60.0,
                time_zero_ns=2.0,
                soil_permittivity=12.0,
                targets=spec["targets"],
                noise_level=spec["noise"],
                seed=100 + idx,
            )
            img_path = out / spec["filename"]
            Image.fromarray(img_rgb).save(img_path)
            s_lat, s_lon, e_lat, e_lon = spec["gps"]
            writer.writerow(
                [
                    spec["filename"],
                    spec["survey_y_m"],
                    10.0,
                    60.0,
                    2.0,
                    12.0,
                    s_lat,
                    s_lon,
                    e_lat,
                    e_lon,
                    920.0,
                ]
            )
            manifest.append(
                {
                    "scan_name": spec["filename"],
                    "path": str(img_path),
                    "survey_line_y_m": spec["survey_y_m"],
                    "annotations": anns,
                }
            )

    return {"scans": manifest, "gps_csv": str(csv_path)}
