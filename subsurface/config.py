"""Configuration, domain constants, utility classes, and soil permittivity presets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CAMERA_DIR = DATA_DIR / "camera_captures"
SAMPLE_SCANS_DIR = DATA_DIR / "sample_scans"
SIMULATED_DATASET_DIR = DATA_DIR / "simulated_gpr"
DATASET_300_DIR = DATA_DIR / "gpr_dataset_300"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = DATA_DIR / "reports"
DB_PATH = DATA_DIR / "subsurface.db"

DEFAULT_STOP_CLEARANCE_M = 0.75
DEFAULT_WARNING_CLEARANCE_M = 1.50

SPEED_OF_LIGHT_M_PER_NS = 0.299792458

UTILITY_CLASSES: List[str] = [
    "water_pipeline",
    "drainage_pipeline",
    "electrical_cable",
    "communication_cable",
]

UTILITY_METADATA: Dict[str, Dict[str, str | float | int]] = {
    "water_pipeline": {
        "label": "Water Pipeline",
        "short": "WATER",
        "color": "#38BDF8",      # Cyan-blue
        "bgr": (248, 189, 56),
        "severity_weight": 1.35,
        "default_radius_m": 0.15,
        "safety_note": "Pressurized potable/supply line; rupture causes flooding and service outage.",
    },
    "drainage_pipeline": {
        "label": "Drainage Pipeline",
        "short": "DRAIN",
        "color": "#10B981",      # Emerald green
        "bgr": (129, 185, 16),
        "severity_weight": 1.10,
        "default_radius_m": 0.25,
        "safety_note": "Stormwater/sewer conduit; structural collapse or contamination risk.",
    },
    "electrical_cable": {
        "label": "Electrical Cable",
        "short": "ELEC",
        "color": "#EF4444",      # High-alert red
        "bgr": (68, 68, 239),
        "severity_weight": 1.60,
        "default_radius_m": 0.06,
        "safety_note": "High-voltage electrocution and arc-flash hazard; de-energize/pothole before digging.",
    },
    "communication_cable": {
        "label": "Communication Cable",
        "short": "COMM",
        "color": "#F59E0B",      # Amber/orange
        "bgr": (11, 158, 245),
        "severity_weight": 1.00,
        "default_radius_m": 0.05,
        "safety_note": "Fiber/telecom conduit; high economic disruption if severed.",
    },
}


@dataclass(frozen=True)
class SoilPreset:
    """Typical relative dielectric permittivity (epsilon_r) for subsurface media."""

    name: str
    epsilon_r: float
    attenuation_note: str


SOIL_PRESETS: Dict[str, SoilPreset] = {
    "Dry Sand (eps_r = 4.0)": SoilPreset("Dry Sand", 4.0, "Low attenuation; sharp hyperbolas."),
    "Dry Clay / Silt (eps_r = 6.0)": SoilPreset("Dry Clay / Silt", 6.0, "Moderate attenuation."),
    "Asphalt / Dry Concrete (eps_r = 7.5)": SoilPreset("Asphalt / Dry Concrete", 7.5, "Surface pavement layer."),
    "Moist Loam Soil (eps_r = 12.0)": SoilPreset("Moist Loam Soil", 12.0, "Higher dispersion & slower velocity."),
    "Wet Sand (eps_r = 15.0)": SoilPreset("Wet Sand", 15.0, "Strong dielectric contrast; slower wave."),
    "Wet Clay (eps_r = 25.0)": SoilPreset("Wet Clay", 25.0, "High conductive loss; shallow penetration."),
    "Custom Permittivity": SoilPreset("Custom", 9.0, "User-defined relative permittivity."),
}

# Deep Midnight Navy & Dark Graphite SaaS palette tokens
THEME = {
    "bg_primary": "#050C18",
    "bg_secondary": "#0D1524",
    "bg_card": "#111C2E",
    "border": "#1B2A44",
    "text_primary": "#E2E8F0",
    "text_muted": "#94A3B8",
    "accent": "#00E5FF",
    "accent_blue": "#3B82F6",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}


def ensure_directories() -> None:
    """Create application data and model directories if they do not exist."""
    for folder in (
        DATA_DIR,
        UPLOADS_DIR,
        PROCESSED_DIR,
        CAMERA_DIR,
        SAMPLE_SCANS_DIR,
        SIMULATED_DATASET_DIR,
        DATASET_300_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
