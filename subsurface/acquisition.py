"""GPR Scan Acquisition & Hardware Interface Discovery (no fabricated live sensors)."""

from __future__ import annotations

import platform
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from PIL import Image

from subsurface.config import UPLOADS_DIR
from subsurface.database import DatabaseManager
from subsurface.quality import analyze_scan_quality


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

    # Check if any serial device explicitly identifies a known GPR controller bridge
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
    """Save one or more uploaded GPR B-scan files to disk and SQLite with quality metrics."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    existing_scans = db.list_scans(project_id)
    base_order = len(existing_scans)
    ingested: List[Dict[str, Any]] = []

    for idx, uf in enumerate(uploaded_files):
        filename = getattr(uf, "name", f"scan_{idx + 1}.png")
        img = Image.open(uf).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
        q_res = analyze_scan_quality(arr)

        save_path = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{Path(filename).stem}.png"
        img.save(save_path)

        scan_id = db.add_scan(
            project_id=project_id,
            scan_name=filename,
            original_path=str(save_path),
            width_px=int(arr.shape[1]),
            height_px=int(arr.shape[0]),
            dataset_type=dataset_type,
            scan_order=base_order + idx + 1,
            survey_line_y_m=float(starting_line_y_m) + idx * float(line_spacing_m),
            scan_length_m=float(scan_length_m),
            time_window_ns=float(time_window_ns),
            is_calibrated=False,
            quality_score=q_res["overall_score"],
            quality_grade=q_res["grade"],
            quality_details=q_res,
            notes=notes,
        )
        ingested.append({"scan_id": scan_id, "scan_name": filename, "quality": q_res})

    return ingested
