"""Train and validate a YOLO11 model on a GPR utility dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subsurface.config import SIMULATED_DATASET_DIR
from subsurface.detector import train_yolo11_gpr
from subsurface.synthetic_gpr import create_simulated_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 on a GPR B-scan dataset.")
    parser.add_argument("--data", type=str, default="", help="Path to YOLO data.yaml (generates simulated dataset if omitted).")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--base", type=str, default="yolo11n.pt", help="Base YOLO11 weights or YAML.")
    parser.add_argument("--output", type=str, default="subsurface_yolo11_gpr.pt", help="Output checkpoint name in models/.")
    parser.add_argument("--origin", type=str, default="simulated_gpr", choices=["simulated_gpr", "real_gpr", "custom_gpr"])
    args = parser.parse_args()

    data_yaml = Path(args.data) if args.data else (SIMULATED_DATASET_DIR / "data.yaml")
    if not data_yaml.exists():
        print("Dataset YAML not found; generating simulated GPR dataset...")
        data_yaml = create_simulated_yolo_dataset()

    result = train_yolo11_gpr(
        data_yaml=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        base_architecture=args.base,
        output_filename=args.output,
        model_origin=args.origin,
    )
    print(f"Saved trained GPR YOLO11 model to: {result['model_path']}")
    print("Validation Metrics:", result["metrics"])


if __name__ == "__main__":
    main()
