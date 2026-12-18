
from pathlib import Path
import json
import shutil

import yaml
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "P-GPR-Dataset-main"
    / "pgpr_local.yaml"
)

MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = MODELS_DIR / "runs"

RUN_NAME = "pgpr_real"

OUTPUT_MODEL = MODELS_DIR / "subsurface_yolo11_pgpr_real.pt"
OUTPUT_META = MODELS_DIR / "subsurface_yolo11_pgpr_real.meta.json"


# --------------------------------------------------
# DATASET VALIDATION
# --------------------------------------------------

def check_dataset():

    print("\nChecking P-GPR dataset...")

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}"
        )

    config = yaml.safe_load(
        DATA_YAML.read_text(encoding="utf-8")
    )

    dataset_root = Path(config["path"])

    expected_names = {
        0: "steel",
        1: "pipe"
    }

    if config.get("names") != expected_names:
        raise ValueError(
            f"Unexpected classes: {config.get('names')}"
        )

    if config.get("nc") != 2:
        raise ValueError("Expected exactly 2 classes.")

    for split in ("train", "val", "test"):

        folder = dataset_root / config[split]

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing {split} folder: {folder}"
            )

        print(f"{split}: OK")

    print("Dataset configuration verified.")

    return config


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

def train_model(config):

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_dir = RUNS_DIR / RUN_NAME

    if run_dir.exists():
        raise FileExistsError(
            f"Training folder already exists: {run_dir}\n"
            "Rename the run or move the old folder before training."
        )

    if OUTPUT_MODEL.exists() or OUTPUT_META.exists():
        raise FileExistsError(
            "A real P-GPR model or metadata file already exists. "
            "Rename or back up the existing files before retraining."
        )

    print("\nLoading YOLO11n pretrained model...")

    model = YOLO("yolo11n.pt")

    print("\nStarting real P-GPR training...")
    print("Epochs: 30")
    print("Image size: 640")
    print("Batch size: 4")
    print("Classes: steel, pipe")

    results = model.train(
        data=str(DATA_YAML),
        epochs=30,
        imgsz=640,
        batch=4,
        patience=8,
        workers=0,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        exist_ok=False,
        verbose=True
    )

    # Separate training output directory
    save_dir = run_dir

    best_model = save_dir / "weights" / "best.pt"

    if not best_model.exists():
        last_model = save_dir / "weights" / "last.pt"

        if not last_model.exists():
            raise FileNotFoundError(
                "Training completed but no model weights were found."
            )

        best_model = last_model

    shutil.copy2(best_model, OUTPUT_MODEL)

    print("\nReal P-GPR model saved:")
    print(OUTPUT_MODEL)

    return config


# --------------------------------------------------
# VALIDATION AND TEST EVALUATION
# --------------------------------------------------

def evaluate_model(config):

    print("\nLoading trained real P-GPR model...")

    model = YOLO(str(OUTPUT_MODEL))

    print("\nEvaluating validation dataset...")

    val_results = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=4
    )

    print("\nEvaluating independent test dataset...")

    test_results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=4
    )

    val_metrics = {
        "precision": float(val_results.box.mp),
        "recall": float(val_results.box.mr),
        "map50": float(val_results.box.map50),
        "map50_95": float(val_results.box.map)
    }

    test_metrics = {
        "precision": float(test_results.box.mp),
        "recall": float(test_results.box.mr),
        "map50": float(test_results.box.map50),
        "map50_95": float(test_results.box.map)
    }

    metadata = {
        "model_name": OUTPUT_MODEL.name,
        "model_origin": "real_pgpr",
        "dataset": "P-GPR real-world dataset",
        "classes": config["names"],
        "epochs_requested": 30,
        "image_size": 640,
        "batch_size": 4,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    OUTPUT_META.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("\nVALIDATION RESULTS")
    print(json.dumps(val_metrics, indent=4))

    print("\nTEST RESULTS")
    print(json.dumps(test_metrics, indent=4))

    print("\nREAL P-GPR TRAINING AND EVALUATION COMPLETED")
    print("Model:", OUTPUT_MODEL)
    print("Metadata:", OUTPUT_META)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    config = check_dataset()

    train_model(config)

    evaluate_model(config)


if __name__ == "__main__":
    main()
