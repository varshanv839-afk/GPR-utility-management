"""Generate a YOLO11-formatted Simulated GPR B-Scan dataset and sample corridor scans."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subsurface.synthetic_gpr import create_sample_corridor_scans, create_simulated_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Simulated GPR Dataset for YOLO11.")
    parser.add_argument("--train", type=int, default=80, help="Number of simulated training B-scans.")
    parser.add_argument("--val", type=int, default=24, help="Number of simulated validation B-scans.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    yaml_path = create_simulated_yolo_dataset(num_train=args.train, num_val=args.val, seed=args.seed)
    sample_info = create_sample_corridor_scans()
    print(f"Simulated YOLO11 dataset ready: {yaml_path}")
    print(f"Sample corridor scans ({len(sample_info['scans'])}) & GPS CSV ready: {sample_info['gps_csv']}")


if __name__ == "__main__":
    main()
