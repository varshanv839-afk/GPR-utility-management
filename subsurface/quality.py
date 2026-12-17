"""GPR Scan Quality Analyzer (Feature E): explainable SNR, contrast, clarity, and banding metrics."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def analyze_scan_quality(img_rgb: np.ndarray) -> Dict[str, Any]:
    """Evaluate GPR B-scan image quality and return an explainable 0-100 score and suggestions."""
    if cv2 is not None:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        gray = np.dot(img_rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)

    # 1. Noise & SNR estimate via local median residual
    if cv2 is not None:
        smooth = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
    else:
        smooth = np.pad(gray, 1, mode="edge")
        smooth = (
            smooth[:-2, :-2] + smooth[:-2, 1:-1] + smooth[:-2, 2:]
            + smooth[1:-1, :-2] + smooth[1:-1, 1:-1] + smooth[1:-1, 2:]
            + smooth[2:, :-2] + smooth[2:, 1:-1] + smooth[2:, 2:]
        ) / 9.0

    noise_residual = gray - smooth
    signal_power = float(np.var(smooth)) + 1e-6
    noise_power = float(np.var(noise_residual)) + 1e-6
    snr_db = 10.0 * float(np.log10(signal_power / noise_power))
    snr_score = float(np.clip((snr_db - 2.0) / 18.0 * 100.0, 0.0, 100.0))

    # 2. Contrast (RMS contrast & percentile spread)
    p5, p95 = np.percentile(gray, [5.0, 95.0])
    dynamic_range = float(p95 - p5)
    rms_contrast = float(np.std(gray))
    contrast_score = float(np.clip((dynamic_range / 180.0) * 60.0 + (rms_contrast / 55.0) * 40.0, 0.0, 100.0))

    # 3. Clarity / Edge sharpness (gradient & Laplacian energy, penalized if excessive speckle noise)
    gy, gx = np.gradient(smooth)
    edge_energy = float(np.mean(np.hypot(gx, gy)))
    clarity_score = float(np.clip((edge_energy / 14.0) * 100.0, 0.0, 100.0))

    # 4. Horizontal banding / direct-wave clutter index
    row_means = np.mean(gray, axis=1)
    row_variation = float(np.std(row_means))
    total_std = float(np.std(gray)) + 1e-6
    banding_ratio = row_variation / total_std
    # Ideal GPR after background removal has low horizontal banding ratio (< 0.35)
    banding_score = float(np.clip((1.0 - max(0.0, banding_ratio - 0.15) / 0.75) * 100.0, 0.0, 100.0))

    # 5. Saturation / clipping check
    clipped_frac = float(np.mean((gray <= 2.0) | (gray >= 253.0)))
    exposure_score = float(np.clip((1.0 - clipped_frac * 3.0) * 100.0, 0.0, 100.0))

    overall_score = round(
        0.30 * snr_score
        + 0.25 * contrast_score
        + 0.20 * clarity_score
        + 0.15 * banding_score
        + 0.10 * exposure_score,
        1,
    )

    if overall_score >= 75.0:
        grade = "Good"
    elif overall_score >= 50.0:
        grade = "Fair"
    else:
        grade = "Poor"

    suggestions: List[str] = []
    if snr_score < 60.0:
        suggestions.append(
            f"High speckle/noise detected (SNR {snr_db:.1f} dB). Enable Bilateral or Median denoising in Preprocessing."
        )
    if contrast_score < 60.0:
        suggestions.append(
            f"Low reflection contrast (5th-95th span {dynamic_range:.0f}/255). Enable CLAHE contrast enhancement and Normalization."
        )
    if banding_score < 60.0:
        suggestions.append(
            f"Strong horizontal banding/air-wave clutter (ratio {banding_ratio:.2f}). Apply Mean-Trace or Median-Trace Background Removal."
        )
    if clarity_score < 50.0:
        suggestions.append(
            "Weak hyperbolic edge definition. Apply Depth Time-Gain compensation or re-acquire at slower antenna towing speed."
        )
    if exposure_score < 70.0:
        suggestions.append(
            f"{clipped_frac * 100:.1f}% saturated/clipped pixels detected. Reduce receiver gain during field acquisition."
        )
    if not suggestions:
        suggestions.append("Scan exhibits clear hyperbolic contrast and low background clutter; suitable for AI inspection.")

    return {
        "overall_score": overall_score,
        "grade": grade,
        "snr_db": round(snr_db, 2),
        "dynamic_range": round(dynamic_range, 1),
        "rms_contrast": round(rms_contrast, 2),
        "edge_energy": round(edge_energy, 2),
        "banding_ratio": round(banding_ratio, 3),
        "clipped_percent": round(clipped_frac * 100.0, 2),
        "subscores": {
            "SNR / Noise": round(snr_score, 1),
            "Contrast": round(contrast_score, 1),
            "Clarity": round(clarity_score, 1),
            "Low Banding": round(banding_score, 1),
            "Dynamic Exposure": round(exposure_score, 1),
        },
        "suggestions": suggestions,
    }
