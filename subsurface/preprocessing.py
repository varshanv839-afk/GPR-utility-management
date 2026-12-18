"""OpenCV GPR B-scan preprocessing pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - handled gracefully when OpenCV is not yet installed
    cv2 = None


@dataclass
class PreprocessConfig:
    """Configurable GPR B-scan enhancement parameters."""

    background_removal: bool = True
    background_method: str = "mean_trace"  # "mean_trace" | "median_trace"
    denoise_method: str = "bilateral"      # "none" | "gaussian" | "median" | "bilateral"
    denoise_strength: int = 5              # kernel/diameter parameter
    apply_time_gain: bool = True
    time_gain_factor: float = 1.6          # linear-to-exponential depth gain multiplier
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.5
    normalize_output: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def pil_image_to_rgb_array(
    img: Image.Image,
    max_dimension: int = 2560,
) -> Tuple[np.ndarray, bool]:
    """Convert any PIL Image (8-bit, 16-bit grayscale, RGBA, palette, CMYK) into contiguous uint8 RGB."""
    transposed = ImageOps.exif_transpose(img)
    was_resized = False

    if max_dimension > 0 and max(transposed.size) > max_dimension:
        scale = max_dimension / float(max(transposed.size))
        new_w = max(16, int(round(transposed.width * scale)))
        new_h = max(16, int(round(transposed.height * scale)))
        transposed = transposed.resize((new_w, new_h), Image.Resampling.LANCZOS)
        was_resized = True

    if transposed.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr_f = np.asarray(transposed, dtype=np.float32)
        lo, hi = float(np.min(arr_f)), float(np.max(arr_f))
        if hi - lo > 1e-6:
            u8 = np.clip((arr_f - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            u8 = np.zeros_like(arr_f, dtype=np.uint8)
        rgb = np.stack([u8, u8, u8], axis=-1)
    elif transposed.mode in ("RGBA", "LA", "PA"):
        rgba = transposed.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        rgb_img = Image.alpha_composite(bg, rgba).convert("RGB")
        rgb = np.asarray(rgb_img, dtype=np.uint8)
    else:
        rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)

    return np.ascontiguousarray(rgb, dtype=np.uint8), was_resized


def load_image_rgb(path: Path | str) -> np.ndarray:
    """Load PNG/JPG/JPEG image as uint8 RGB numpy array."""
    with Image.open(path) as img:
        arr, _ = pil_image_to_rgb_array(img, max_dimension=0)
        return arr


def save_image_rgb(img_rgb: np.ndarray, path: Path | str) -> None:
    """Save uint8 RGB array to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_rgb.astype(np.uint8)).save(str(path))


def _to_grayscale_float(img_rgb: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = np.dot(img_rgb[..., :3], [0.299, 0.587, 0.114])
    return gray.astype(np.float32)


def _background_subtraction(gray: np.ndarray, method: str) -> np.ndarray:
    """Remove horizontal air-wave/ground-wave banding by subtracting average A-scan trace."""
    if method == "median_trace":
        bg = np.median(gray, axis=1, keepdims=True)
    else:
        bg = np.mean(gray, axis=1, keepdims=True)
    # Preserve relative zero-centered radar energy and shift back into [0, 255]
    residual = gray - bg
    # Robust min-max rescale using 1st/99th percentile to avoid outlier clipping
    lo, hi = np.percentile(residual, [1.0, 99.0])
    if hi - lo < 1e-5:
        return np.clip(gray, 0, 255)
    scaled = (residual - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0.0, 255.0)


def _apply_depth_gain(gray: np.ndarray, gain_factor: float) -> np.ndarray:
    """Compensate geometric spreading and soil attenuation with depth-dependent gain."""
    h = gray.shape[0]
    depth_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Apply gain around mid-gray (128) so bipolar radar oscillations amplify cleanly
    centered = gray - np.mean(gray)
    gain_curve = 1.0 + (max(1.0, gain_factor) - 1.0) * (depth_norm ** 1.2)
    amplified = centered * gain_curve + 128.0
    return np.clip(amplified, 0.0, 255.0)


def preprocess_gpr_image(
    img_rgb: np.ndarray,
    config: PreprocessConfig | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run GPR preprocessing pipeline and return RGB uint8 processed image + step statistics."""
    cfg = config or PreprocessConfig()
    gray = _to_grayscale_float(img_rgb)
    stats: Dict[str, Any] = {
        "input_mean": round(float(np.mean(gray)), 2),
        "input_std": round(float(np.std(gray)), 2),
        "opencv_active": cv2 is not None,
    }

    if cfg.background_removal:
        gray = _background_subtraction(gray, cfg.background_method)

    if cfg.apply_time_gain:
        gray = _apply_depth_gain(gray, cfg.time_gain_factor)

    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)

    # Denoising via OpenCV
    k = max(3, int(cfg.denoise_strength) | 1)  # ensure odd >= 3
    if cv2 is not None and cfg.denoise_method != "none":
        if cfg.denoise_method == "gaussian":
            gray_u8 = cv2.GaussianBlur(gray_u8, (k, k), 0)
        elif cfg.denoise_method == "median":
            gray_u8 = cv2.medianBlur(gray_u8, k)
        elif cfg.denoise_method == "bilateral":
            gray_u8 = cv2.bilateralFilter(gray_u8, d=k, sigmaColor=40, sigmaSpace=40)

    # Contrast enhancement (CLAHE)
    if cv2 is not None and cfg.apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=float(cfg.clahe_clip_limit), tileGridSize=(8, 8))
        gray_u8 = clahe.apply(gray_u8)

    # Normalization
    if cfg.normalize_output:
        if cv2 is not None:
            gray_u8 = cv2.normalize(gray_u8, None, 0, 255, cv2.NORM_MINMAX)
        else:
            lo, hi = float(gray_u8.min()), float(gray_u8.max())
            if hi > lo:
                gray_u8 = ((gray_u8 - lo) / (hi - lo) * 255.0).astype(np.uint8)

    stats["output_mean"] = round(float(np.mean(gray_u8)), 2)
    stats["output_std"] = round(float(np.std(gray_u8)), 2)

    # Convert back to 3-channel RGB so YOLO11 and Streamlit render uniformly
    if cv2 is not None:
        out_rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    else:
        out_rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1)
    return out_rgb, stats
