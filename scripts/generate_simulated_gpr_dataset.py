"""Generate a 300-image YOLO11-formatted Synthetic GPR B-Scan dataset and sample corridor scans."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subsurface.config import DATASET_300_DIR
from subsurface.synthetic_gpr import create_300_image_gpr_dataset, create_sample_corridor_scans


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Synthetic GPR Dataset for YOLO11 (default 210/60/30 = 300 images).")
    parser.add_argument("--train", type=int, default=210, help="Number of training B-scans.")
    parser.add_argument("--val", type=int, default=60, help="Number of validation B-scans.")
    parser.add_argument("--test", type=int, default=30, help="Number of testing B-scans.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    args = parser.parse_args()

    res = create_300_image_gpr_dataset(
        output_dir=DATASET_300_DIR,
        train_count=args.train,
        val_count=args.val,
        test_count=args.test,
        seed=args.seed,
    )
    sample_info = create_sample_corridor_scans()
    print(f"Dataset YAML: {res['dataset_yaml']}")
    print("Manifest:", res["manifest"])
    print("Validation:", res["validation"])
    print(f"Sample corridor scans ({len(sample_info['scans'])}) & GPS CSV ready: {sample_info['gps_csv']}")


if __name__ == "__main__":
    main()
