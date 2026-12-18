"""GPR Scan Acquisition, Upload Validation & Hardware Interface Discovery."""

from __future__ import annotations

import hashlib
import io
import platform
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from PIL import Image, UnidentifiedImageError

from subsurface.config import UPLOADS_DIR
from subsurface.database import DatabaseManager
from subsurface.preprocessing import cv2, pil_image_to_rgb_array, save_image_rgb
from subsurface.quality import analyze_scan_quality

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG"}
MAX_UPLOAD_FILE_BYTES = 50 * 1024 * 1024  # 50 MB per B-scan file
MIN_IMAGE_DIM_PX = 16


def sanitize_scan_stem(filename: str) -> str:
    """Create a filesystem-safe ASCII stem from an uploaded filename."""
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (cleaned[:60] or "gpr_scan")


def read_uploaded_bytes(uploaded_file: Any) -> bytes:
    """Deterministically read raw bytes from a Streamlit UploadedFile or file-like object."""
    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    data = uploaded_file.read()
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    return bytes(data) if data is not None else b""


def validate_and_decode_uploaded_image(
    uploaded_file: Any,
    max_bytes: int = MAX_UPLOAD_FILE_BYTES,
) -> Dict[str, Any]:
    """Validate an uploaded PNG/JPG/JPEG image and decode to uint8 RGB for PIL & OpenCV."""
    filename = str(getattr(uploaded_file, "name", "uploaded_scan.png"))
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Unsupported file extension '{ext or 'none'}'. Only PNG, JPG, and JPEG images are accepted.",
        }

    try:
        raw_bytes = read_uploaded_bytes(uploaded_file)
    except Exception as exc:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Failed to read uploaded bytes for '{filename}': {exc}",
        }

    if not raw_bytes:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Uploaded file '{filename}' is empty (0 bytes).",
        }

    size_bytes = len(raw_bytes)
    if size_bytes > max_bytes:
        mb = size_bytes / (1024 * 1024)
        max_mb = max_bytes / (1024 * 1024)
        return {
            "valid": False,
            "filename": filename,
            "error": f"File '{filename}' is too large ({mb:.1f} MB). Maximum allowed size per scan is {max_mb:.0f} MB.",
        }

    # 1. Verify image container integrity and true format via PIL
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            img_format = (probe_img.format or "").upper()
            probe_img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Corrupted or invalid image file '{filename}': {exc}",
        }
    except Exception as exc:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Image verification failed for '{filename}': {exc}",
        }

    if img_format not in ALLOWED_PIL_FORMATS:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Unsupported internal image format '{img_format or 'unknown'}' in '{filename}'. Expected PNG or JPEG.",
        }

    # 2. Decode into uint8 RGB array (handles 16-bit grayscale, RGBA, CMYK, EXIF rotation & large dimensions)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_arr, was_resized = pil_image_to_rgb_array(img, max_dimension=2560)
    except Exception as exc:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Could not decode pixel data for '{filename}': {exc}",
        }

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Decoded image '{filename}' has unexpected shape {rgb_arr.shape}.",
        }

    h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    if w < MIN_IMAGE_DIM_PX or h < MIN_IMAGE_DIM_PX:
        return {
            "valid": False,
            "filename": filename,
            "error": f"Image '{filename}' is too small ({w}x{h} px). Minimum required size is {MIN_IMAGE_DIM_PX}x{MIN_IMAGE_DIM_PX} px.",
        }

    # 3. Cross-validate OpenCV buffer compatibility when cv2 is installed
    if cv2 is not None:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        cv_decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if cv_decoded is None or cv_decoded.size == 0:
            return {
                "valid": False,
                "filename": filename,
                "error": f"OpenCV could not decode '{filename}'. The file stream may be truncated or malformed.",
            }

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "valid": True,
        "filename": filename,
        "format": img_format,
        "size_bytes": size_bytes,
        "width_px": w,
        "height_px": h,
        "was_resized": was_resized,
        "file_hash": file_hash,
        "rgb": rgb_arr,
        "error": "",
    }


def probe_gpr_hardware_interfaces() -> Dict[str, Any]:
    """Inspect host OS serial/USB COM interfaces for a genuine attached GPR controller.

    Never simulates live radar hardware or claims a sensor is connected when none is found.
    """
    ports: List[Dict[str, str]] = []
    probe_method = "none"

    try:
        import serial.tools.list_ports as list_ports  # type: ignore

        probe_method = "pyserial"
        for p in list_ports.comports():
            ports.append(
                {
                    "port": str(p.device),
                    "description": str(p.description or "Serial Device"),
                    "hwid": str(p.hwid or ""),
                }
            )
    except Exception:
        if platform.system() == "Windows":
            probe_method = "windows_registry"
            try:
                import winreg

                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
                    idx = 0
                    while True:
                        try:
                            name, val, _ = winreg.EnumValue(key, idx)
                            ports.append(
                                {
                                    "port": str(val),
                                    "description": str(name),
                                    "hwid": "Windows SERIALCOMM",
                                }
                            )
                            idx += 1
                        except OSError:
                            break
            except OSError:
                pass

    gpr_keywords = ("gpr", "mala", "gssi", "ids", "sensors", "georadar", "radar")
    matched_gpr = [
        p for p in ports if any(kw in p["description"].lower() or kw in p["hwid"].lower() for kw in gpr_keywords)
    ]

    return {
        "hardware_connected": len(matched_gpr) > 0,
        "probe_method": probe_method,
        "serial_ports": ports,
        "matched_gpr_ports": matched_gpr,
        "status_message": (
            f"GPR interface detected on {matched_gpr[0]['port']} ({matched_gpr[0]['description']})."
            if matched_gpr
            else (
                f"No supported live GPR radar unit connected ({len(ports)} generic serial/COM port(s) seen). "
                "Use B-Scan File Import / Acquisition below."
            )
        ),
    }


def ingest_gpr_scan_files_detailed(
    db: DatabaseManager,
    project_id: int,
    uploaded_files: Iterable[Any],
    dataset_type: str = "real",
    starting_line_y_m: float = 0.0,
    line_spacing_m: float = 2.0,
    scan_length_m: float = 10.0,
    time_window_ns: float = 60.0,
    notes: str = "",
) -> Dict[str, List[Dict[str, Any]]]:
    """Validate, deduplicate, and ingest uploaded GPR B-scan files into disk + SQLite."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    existing_scans = db.list_scans(project_id)
    base_order = len(existing_scans)

    saved: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    batch_hashes = set()

    saved_offset = 0
    for uf in uploaded_files:
        decoded = validate_and_decode_uploaded_image(uf)
        if not decoded["valid"]:
            errors.append({"filename": decoded["filename"], "error": decoded["error"]})
            continue

        f_hash = decoded["file_hash"]
        filename = decoded["filename"]

        if f_hash in batch_hashes:
            duplicates.append({"filename": filename, "reason": "Duplicate file within the same upload selection."})
            continue

        existing_dup = db.find_duplicate_scan(project_id, f_hash)
        if existing_dup is not None:
            duplicates.append(
                {
                    "filename": filename,
                    "reason": f"Already exists in this project as '{existing_dup['scan_name']}' (Scan #{existing_dup['id']}).",
                }
            )
            continue

        batch_hashes.add(f_hash)
        arr = decoded["rgb"]
        q_res = analyze_scan_quality(arr)

        safe_stem = sanitize_scan_stem(filename)
        save_path = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{safe_stem}.png"
        save_image_rgb(arr, save_path)

        scan_note = notes
        if decoded["was_resized"]:
            resize_msg = f"Auto-downscaled large upload to {decoded['width_px']}x{decoded['height_px']} px."
            scan_note = f"{notes} | {resize_msg}".strip(" |")

        scan_id = db.add_scan(
            project_id=project_id,
            scan_name=filename,
            original_path=str(save_path),
            width_px=decoded["width_px"],
            height_px=decoded["height_px"],
            dataset_type=dataset_type,
            scan_order=base_order + saved_offset + 1,
            survey_line_y_m=float(starting_line_y_m) + saved_offset * float(line_spacing_m),
            scan_length_m=float(scan_length_m),
            time_window_ns=float(time_window_ns),
            is_calibrated=False,
            quality_score=q_res["overall_score"],
            quality_grade=q_res["grade"],
            quality_details=q_res,
            notes=scan_note,
            file_hash=f_hash,
        )
        saved_offset += 1
        saved.append(
            {
                "scan_id": scan_id,
                "scan_name": filename,
                "original_path": str(save_path),
                "width_px": decoded["width_px"],
                "height_px": decoded["height_px"],
                "was_resized": decoded["was_resized"],
                "quality": q_res,
            }
        )

    return {"saved": saved, "duplicates": duplicates, "errors": errors}


def ingest_gpr_scan_files(
    db: DatabaseManager,
    project_id: int,
    uploaded_files: Iterable[Any],
    dataset_type: str = "real",
    starting_line_y_m: float = 0.0,
    line_spacing_m: float = 2.0,
    scan_length_m: float = 10.0,
    time_window_ns: float = 60.0,
    notes: str = "",
) -> List[Dict[str, Any]]:
    """Save valid uploaded GPR B-scan files and return the list of saved scan metadata."""
    res = ingest_gpr_scan_files_detailed(
        db=db,
        project_id=project_id,
        uploaded_files=uploaded_files,
        dataset_type=dataset_type,
        starting_line_y_m=starting_line_y_m,
        line_spacing_m=line_spacing_m,
        scan_length_m=scan_length_m,
        time_window_ns=time_window_ns,
        notes=notes,
    )
    return res["saved"]
