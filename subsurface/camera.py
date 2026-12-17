"""OpenCV surface monitoring camera integration (strictly separated from GPR radar B-scans)."""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from subsurface.config import CAMERA_DIR

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

CAMERA_SCOPE_NOTICE = (
    "SURFACE MONITORING ONLY: Standard optical webcams cannot penetrate soil or detect "
    "underground utilities. Captured frames are stored strictly as surface site documentation; "
    "subsurface detection requires GPR B-scan data."
)


def _create_capture(camera_index: int) -> Any:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is not installed.")
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(int(camera_index))
        return cap
    return cv2.VideoCapture(int(camera_index))


def probe_camera_devices(max_index: int = 3) -> Dict[str, Any]:
    """Probe local OpenCV VideoCapture indices and return availability + diagnostic status."""
    if cv2 is None:
        return {
            "opencv_available": False,
            "available_indices": [],
            "details": [],
            "status_text": "OpenCV unavailable",
        }

    available: List[int] = []
    details: List[Dict[str, Any]] = []
    for idx in range(max_index + 1):
        cap = None
        try:
            cap = _create_capture(idx)
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    available.append(idx)
                    details.append({"index": idx, "status": "connected", "resolution": f"{w}x{h}"})
                else:
                    details.append({"index": idx, "status": "opened_no_frame (check camera permissions)"})
            else:
                details.append({"index": idx, "status": "unavailable"})
        except Exception as exc:
            details.append({"index": idx, "status": f"error: {exc}"})
        finally:
            if cap is not None:
                cap.release()

    status_text = (
        f"{len(available)} camera device(s) detected: {available}"
        if available
        else "No active optical camera detected (or OS camera permission denied)."
    )
    return {
        "opencv_available": True,
        "available_indices": available,
        "details": details,
        "status_text": status_text,
    }


def open_camera_stream(camera_index: int = 0) -> Tuple[Optional[Any], str]:
    """Open cv2.VideoCapture safely and return (capture_handle_or_None, status_message)."""
    if cv2 is None:
        return None, "OpenCV (cv2) is not installed."
    try:
        cap = _create_capture(camera_index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return (
                None,
                f"Unable to open camera index {camera_index}. Verify USB connection, close other camera apps, and check OS privacy permissions.",
            )
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return (
                None,
                f"Camera index {camera_index} opened but returned empty frames (permission or driver issue).",
            )
        return cap, f"Camera {camera_index} streaming ({frame.shape[1]}x{frame.shape[0]})."
    except Exception as exc:
        return None, f"Camera initialization error on index {camera_index}: {exc}"


def read_camera_frame_rgb(cap: Any) -> Tuple[bool, Optional[np.ndarray], str]:
    """Read a single frame from an active cv2.VideoCapture handle and convert BGR->RGB."""
    if cap is None or cv2 is None:
        return False, None, "Camera stream is inactive."
    try:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None or frame_bgr.size == 0:
            return False, None, "Failed to read frame from camera (device disconnected or busy)."
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return True, frame_rgb, "OK"
    except Exception as exc:
        return False, None, f"Frame read error: {exc}"


def release_camera_stream(cap: Any) -> None:
    """Safely release an open cv2.VideoCapture handle."""
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def save_camera_capture(
    frame_rgb: np.ndarray,
    camera_index: int = 0,
    output_dir: Path | str = CAMERA_DIR,
) -> Dict[str, Any]:
    """Persist a captured optical surface frame with UTC timestamp."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    file_path = out / f"surface_cam{camera_index}_{ts}.png"
    Image.fromarray(frame_rgb.astype(np.uint8)).save(file_path)
    h, w = frame_rgb.shape[:2]
    return {
        "image_path": str(file_path),
        "width_px": int(w),
        "height_px": int(h),
        "timestamp": ts,
    }
