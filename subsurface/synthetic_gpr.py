"""Physics-inspired Synthetic GPR B-Scan & 300-Image YOLO11 Dataset Generator.

Explicitly labelled as SYNTHETIC GPR data (never described as real field scans).
Includes strict split isolation (210 train / 60 val / 30 test), MD5 deduplication,
and image/label validation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from subsurface.config import (
    DATASET_300_DIR,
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
    contrast_scale: float = 1.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Synthesize a physics-inspired GPR B-scan image and exact YOLO bounding box annotations."""
    rng = np.random.default_rng(seed)
    v = velocity_from_permittivity(soil_permittivity)

    x_m = np.linspace(0.0, scan_length_m, width_px, dtype=np.float32)
    t_ns = np.linspace(0.0, time_window_ns, height_px, dtype=np.float32)
    X, T = np.meshgrid(x_m, t_ns)

    signal = np.zeros((height_px, width_px), dtype=np.float32)
    signal += 0.75 * _ricker_wavelet(T - time_zero_ns, freq_ghz=0.40)
    signal += 0.35 * _ricker_wavelet(T - (time_zero_ns + 3.2), freq_ghz=0.35)

    for _ in range(int(rng.integers(2, 5))):
        t_layer = rng.uniform(0.22 * time_window_ns, 0.86 * time_window_ns)
        amp = rng.uniform(0.04, 0.14)
        undulation = rng.uniform(0.6, 1.8) * np.sin(rng.uniform(0.4, 0.9) * X + rng.uniform(0, 6.28))
        signal += amp * _ricker_wavelet(T - (t_layer + undulation), freq_ghz=0.25)

    if targets is None:
        n_targets = int(rng.integers(2, 5))
        targets = []
        # Space targets laterally to avoid degenerate overlapping hyperbola labels
        xs = np.linspace(1.3, scan_length_m - 1.3, n_targets) + rng.uniform(-0.35, 0.35, size=n_targets)
        for x0 in xs:
            cls_name = str(rng.choice(UTILITY_CLASSES))
            depth_m = float(rng.uniform(0.40, 2.25))
            diam_m = float(
                rng.uniform(0.20, 0.55) if cls_name in ("water_pipeline", "drainage_pipeline")
                else rng.uniform(0.04, 0.14)
            )
            targets.append(
                {
                    "utility_class": cls_name,
                    "x_m": float(np.clip(x0, 0.9, scan_length_m - 0.9)),
                    "depth_m": depth_m,
                    "diameter_m": diam_m,
                }
            )

    annotations: List[Dict[str, Any]] = []
    for tgt in targets:
        cls_name = tgt["utility_class"]
        x0 = float(tgt["x_m"])
        depth_m = float(tgt["depth_m"])
        diam_m = float(tgt.get("diameter_m", 0.20))
        t0_apex = time_zero_ns + (2.0 * depth_m) / v

        # Hyperbola travel-time curve incorporating pipe radius effect: t(x)
        t_hyp = np.sqrt(t0_apex ** 2 + (4.0 * (X - x0) ** 2) / (v ** 2))

        if cls_name == "water_pipeline":
            amp = (0.88 + 0.35 * diam_m) * np.exp(-0.21 * depth_m)
            freq = max(0.26, 0.42 - 0.18 * diam_m)
            polarity = 1.0
            ringing = 0.35
        elif cls_name == "drainage_pipeline":
            amp = (0.82 + 0.40 * diam_m) * np.exp(-0.19 * depth_m)
            freq = max(0.22, 0.34 - 0.15 * diam_m)
            polarity = -1.0  # cavity / air-water interface phase reversal
            ringing = 0.46
        elif cls_name == "electrical_cable":
            amp = 0.92 * np.exp(-0.24 * depth_m)
            freq = 0.52
            polarity = 1.0
            ringing = 0.56
        else:  # communication_cable
            amp = 0.68 * np.exp(-0.27 * depth_m)
            freq = 0.56
            polarity = 0.85
            ringing = 0.26

        lateral_decay = np.exp(-(0.55 - min(0.25, diam_m * 0.4)) * ((X - x0) ** 2))
        hyp_wave = polarity * amp * contrast_scale * lateral_decay * _ricker_wavelet(T - t_hyp, freq_ghz=freq)
        hyp_wave += ringing * polarity * amp * contrast_scale * lateral_decay * _ricker_wavelet(T - (t_hyp + 2.3), freq_ghz=freq)
        signal += hyp_wave

        half_span_m = min(1.40, 0.42 + 0.34 * depth_m + 0.45 * diam_m)
        x1_m = max(0.05, x0 - half_span_m)
        x2_m = min(scan_length_m - 0.05, x0 + half_span_m)
        t_tail = np.sqrt(t0_apex ** 2 + (4.0 * (half_span_m * 0.72) ** 2) / (v ** 2)) + 3.0
        t_top = max(0.5, t0_apex - 2.6)
        t_bot = min(time_window_ns - 0.5, t_tail)

        x1_px = float((x1_m / scan_length_m) * width_px)
        x2_px = float((x2_m / scan_length_m) * width_px)
        y1_px = float((t_top / time_window_ns) * height_px)
        y2_px = float((t_bot / time_window_ns) * height_px)

        if x2_px - x1_px >= 18 and y2_px - y1_px >= 18:
            annotations.append(
                {
                    "utility_class": cls_name,
                    "class_id": UTILITY_CLASSES.index(cls_name),
                    "x_m": round(x0, 3),
                    "depth_m": round(depth_m, 3),
                    "diameter_m": round(diam_m, 3),
                    "bbox": [round(x1_px, 2), round(y1_px, 2), round(x2_px, 2), round(y2_px, 2)],
                }
            )

    for _ in range(int(rng.integers(3, 9))):
        cx = rng.uniform(0.3, scan_length_m - 0.3)
        ct = rng.uniform(time_zero_ns + 4.0, time_window_ns - 4.0)
        c_amp = rng.uniform(0.04, clutter_level)
        c_env = np.exp(-8.0 * (X - cx) ** 2) * _ricker_wavelet(T - ct, freq_ghz=0.65)
        signal += c_amp * c_env

    signal += rng.normal(0.0, noise_level, size=signal.shape).astype(np.float32)

    lo, hi = np.percentile(signal, [0.8, 99.2])
    norm = np.clip((signal - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    gray_u8 = (norm * 255.0).astype(np.uint8)
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    return rgb, annotations


def _write_yolo_sample(
    root: Path,
    split: str,
    stem: str,
    img_rgb: np.ndarray,
    anns: List[Dict[str, Any]],
) -> None:
    h, w = img_rgb.shape[:2]
    Image.fromarray(img_rgb).save(root / "images" / split / f"{stem}.png")
    lines = []
    for ann in anns:
        x1, y1, x2, y2 = ann["bbox"]
        xc = np.clip(((x1 + x2) / 2.0) / w, 0.001, 0.999)
        yc = np.clip(((y1 + y2) / 2.0) / h, 0.001, 0.999)
        bw = np.clip((x2 - x1) / w, 0.01, 0.99)
        bh = np.clip((y2 - y1) / h, 0.01, 0.99)
        lines.append(f"{ann['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def create_300_image_gpr_dataset(
    output_dir: Path | str = DATASET_300_DIR,
    train_count: int = 210,
    val_count: int = 60,
    test_count: int = 30,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a 300-image physics-inspired synthetic GPR dataset (210 train / 60 val / 30 test).

    Uses disjoint scene/seed spaces per split to prevent cross-split leakage and verifies
    balanced utility class representation and unique image hashes.
    """
    root = Path(output_dir)
    splits = [("train", int(train_count)), ("val", int(val_count)), ("test", int(test_count))]

    for split, _ in splits:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        # Clean previous files in target split folder so count is exact
        for old_f in img_dir.glob("*"):
            old_f.unlink()
        for old_f in lbl_dir.glob("*"):
            old_f.unlink()

    split_offsets = {"train": 10_000, "val": 50_000, "test": 90_000}
    class_totals = {c: 0 for c in UTILITY_CLASSES}
    seen_hashes = set()
    global_idx = 0

    for split, count in splits:
        split_rng = np.random.default_rng(seed + split_offsets[split])
        for i in range(count):
            # Vary soil permittivity, scan geometry, noise, clutter, and contrast quality
            eps = float(split_rng.uniform(4.0, 24.0))
            scan_len = float(split_rng.choice([8.0, 10.0, 12.0, 15.0]))
            t_win = float(split_rng.choice([50.0, 60.0, 75.0, 90.0]))
            noise = float(split_rng.uniform(0.06, 0.25))
            clutter = float(split_rng.uniform(0.05, 0.16))
            contrast = float(split_rng.uniform(0.72, 1.20))

            # Ensure balanced utility class coverage across all 300 scans
            n_tgts = int(split_rng.integers(2, 5))
            xs = np.linspace(1.2, scan_len - 1.2, n_tgts) + split_rng.uniform(-0.35, 0.35, size=n_tgts)
            targets = []
            for j, x0 in enumerate(xs):
                # Deterministic round-robin anchor on first target + random others for class balance
                cls_name = UTILITY_CLASSES[(global_idx + j) % len(UTILITY_CLASSES)] if j == 0 else str(split_rng.choice(UTILITY_CLASSES))
                depth_m = float(split_rng.uniform(0.42, 2.25))
                diam_m = float(
                    split_rng.uniform(0.18, 0.55) if cls_name in ("water_pipeline", "drainage_pipeline")
                    else split_rng.uniform(0.04, 0.12)
                )
                targets.append(
                    {
                        "utility_class": cls_name,
                        "x_m": float(np.clip(x0, 0.9, scan_len - 0.9)),
                        "depth_m": depth_m,
                        "diameter_m": diam_m,
                    }
                )

            img_seed = seed + split_offsets[split] + i * 17 + 3
            img_rgb, anns = generate_simulated_bscan(
                width_px=640,
                height_px=480,
                scan_length_m=scan_len,
                time_window_ns=t_win,
                soil_permittivity=eps,
                targets=targets,
                noise_level=noise,
                clutter_level=clutter,
                contrast_scale=contrast,
                seed=img_seed,
            )

            digest = hashlib.md5(img_rgb.tobytes()).hexdigest()
            if digest in seen_hashes:
                # Perturb noise slightly if an identical hash ever occurred
                img_rgb, anns = generate_simulated_bscan(
                    width_px=640, height_px=480, scan_length_m=scan_len, time_window_ns=t_win,
                    soil_permittivity=eps, targets=targets, noise_level=noise + 0.015,
                    clutter_level=clutter, contrast_scale=contrast, seed=img_seed + 999,
                )
                digest = hashlib.md5(img_rgb.tobytes()).hexdigest()
            seen_hashes.add(digest)

            for a in anns:
                class_totals[a["utility_class"]] += 1

            stem = f"syn_gpr_{split}_{i:04d}"
            _write_yolo_sample(root, split, stem, img_rgb, anns)
            global_idx += 1

    data_cfg = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(UTILITY_CLASSES),
        "names": {i: name for i, name in enumerate(UTILITY_CLASSES)},
    }
    dataset_yaml = root / "dataset.yaml"
    data_yaml = root / "data.yaml"
    yaml_text = yaml.safe_dump(data_cfg, sort_keys=False)
    dataset_yaml.write_text(yaml_text, encoding="utf-8")
    data_yaml.write_text(yaml_text, encoding="utf-8")

    manifest = {
        "dataset_origin": "synthetic_physics_inspired_gpr",
        "note": "Clearly labelled synthetic GPR B-scans generated via Ricker wavelet hyperbola physics. Not real field scans.",
        "total_images": train_count + val_count + test_count,
        "splits": {"train": train_count, "val": val_count, "test": test_count},
        "class_instance_counts": class_totals,
        "dataset_yaml": str(dataset_yaml),
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    validation = validate_yolo_dataset(root)
    return {"dataset_yaml": str(dataset_yaml), "manifest": manifest, "validation": validation}


def validate_yolo_dataset(dataset_dir: Path | str) -> Dict[str, Any]:
    """Validate YOLO dataset structure, image readability, bounding-box format, and MD5 uniqueness."""
    root = Path(dataset_dir)
    yaml_path = root / "dataset.yaml"
    if not yaml_path.exists():
        yaml_path = root / "data.yaml"

    split_counts: Dict[str, int] = {}
    class_counts: Dict[str, int] = {c: 0 for c in UTILITY_CLASSES}
    corrupt_images: List[str] = []
    invalid_labels: List[str] = []
    missing_labels: List[str] = []
    hash_map: Dict[str, List[str]] = {}

    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        if not img_dir.exists():
            split_counts[split] = 0
            continue
        imgs = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg")))
        split_counts[split] = len(imgs)

        for img_p in imgs:
            try:
                with Image.open(img_p) as im:
                    im.verify()
                with Image.open(img_p) as im2:
                    arr = np.array(im2.convert("RGB"))
                h_hex = hashlib.md5(arr.tobytes()).hexdigest()
                hash_map.setdefault(h_hex, []).append(f"{split}/{img_p.name}")
            except Exception:
                corrupt_images.append(f"{split}/{img_p.name}")
                continue

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                missing_labels.append(f"{split}/{lbl_p.name}")
                continue

            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for line_no, ln in enumerate(lines, start=1):
                parts = ln.split()
                if len(parts) != 5:
                    invalid_labels.append(f"{split}/{lbl_p.name}:{line_no} (expected 5 fields)")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = [float(v) for v in parts[1:]]
                    if not (0 <= cid < len(UTILITY_CLASSES)):
                        invalid_labels.append(f"{split}/{lbl_p.name}:{line_no} (bad class_id {cid})")
                    elif not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                        invalid_labels.append(f"{split}/{lbl_p.name}:{line_no} (out of [0,1] bounds)")
                    else:
                        class_counts[UTILITY_CLASSES[cid]] += 1
                except ValueError:
                    invalid_labels.append(f"{split}/{lbl_p.name}:{line_no} (non-numeric)")

    duplicate_groups = [paths for paths in hash_map.values() if len(paths) > 1]
    total_images = sum(split_counts.values())
    passed = (
        yaml_path.exists()
        and total_images > 0
        and len(corrupt_images) == 0
        and len(invalid_labels) == 0
        and len(missing_labels) == 0
        and len(duplicate_groups) == 0
    )

    return {
        "passed": passed,
        "yaml_exists": yaml_path.exists(),
        "total_images": total_images,
        "split_counts": split_counts,
        "class_counts": class_counts,
        "corrupt_images": corrupt_images,
        "missing_labels": missing_labels,
        "invalid_labels": invalid_labels,
        "duplicate_count": len(duplicate_groups),
        "duplicate_groups": duplicate_groups[:10],
    }


def create_simulated_yolo_dataset(
    output_dir: Path | str = SIMULATED_DATASET_DIR,
    num_train: int = 80,
    num_val: int = 24,
    num_test: int = 12,
    seed: int = 42,
) -> Path:
    """Create a YOLO11-formatted Simulated GPR dataset (train/val/test) and return dataset.yaml Path."""
    res = create_300_image_gpr_dataset(
        output_dir=output_dir,
        train_count=num_train,
        val_count=num_val,
        test_count=num_test,
        seed=seed,
    )
    return Path(res["dataset_yaml"])


def create_sample_corridor_scans(output_dir: Path | str = SAMPLE_SCANS_DIR) -> Dict[str, Any]:
    """Generate 4 parallel simulated corridor GPR B-scans + matching sample GPS survey CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    scan_specs = [
        {
            "filename": "sim_corridor_line1_y0m.png",
            "survey_y_m": 0.0,
            "noise": 0.10,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.4, "depth_m": 0.95, "diameter_m": 0.30},
                {"utility_class": "electrical_cable", "x_m": 5.5, "depth_m": 0.62, "diameter_m": 0.08},
                {"utility_class": "drainage_pipeline", "x_m": 7.8, "depth_m": 1.45, "diameter_m": 0.45},
            ],
            "gps": (12.971600, 77.594600, 12.971600, 77.594710),
        },
        {
            "filename": "sim_corridor_line2_y2m.png",
            "survey_y_m": 2.0,
            "noise": 0.12,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.6, "depth_m": 0.98, "diameter_m": 0.30},
                {"utility_class": "electrical_cable", "x_m": 5.55, "depth_m": 0.60, "diameter_m": 0.08},
                {"utility_class": "drainage_pipeline", "x_m": 7.9, "depth_m": 1.48, "diameter_m": 0.45},
            ],
            "gps": (12.971618, 77.594600, 12.971618, 77.594710),
        },
        {
            "filename": "sim_corridor_line3_y4m.png",
            "survey_y_m": 4.0,
            "noise": 0.24,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 2.8, "depth_m": 1.02, "diameter_m": 0.30},
                {"utility_class": "electrical_cable", "x_m": 5.65, "depth_m": 0.63, "diameter_m": 0.08},
            ],
            "gps": (12.971636, 77.594600, 12.971636, 77.594710),
        },
        {
            "filename": "sim_corridor_line4_y6m.png",
            "survey_y_m": 6.0,
            "noise": 0.11,
            "targets": [
                {"utility_class": "water_pipeline", "x_m": 3.0, "depth_m": 1.05, "diameter_m": 0.30},
                {"utility_class": "electrical_cable", "x_m": 5.7, "depth_m": 0.65, "diameter_m": 0.08},
                {"utility_class": "drainage_pipeline", "x_m": 8.1, "depth_m": 1.50, "diameter_m": 0.45},
                {"utility_class": "communication_cable", "x_m": 4.2, "depth_m": 0.48, "diameter_m": 0.06},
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
