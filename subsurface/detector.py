"""YOLO11 underground utility detector, training/validation wrapper, and Explainable AI (XAI)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from subsurface.config import MODELS_DIR, UTILITY_CLASSES, UTILITY_METADATA

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def is_ultralytics_available() -> Tuple[bool, str]:
    """Check whether ultralytics and torch are installed and importable."""
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401

        return True, f"ultralytics {ultralytics.__version__} / torch {torch.__version__}"
    except Exception as exc:
        return False, str(exc)


def _meta_path_for(model_path: Path) -> Path:
    return model_path.with_suffix(".meta.json")


def read_model_metadata(model_path: Path | str) -> Dict[str, Any]:
    p = Path(model_path)
    meta_p = _meta_path_for(p)
    if meta_p.exists():
        try:
            return json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"model_name": p.name, "model_origin": "custom_gpr"}


def validate_gpr_checkpoint(model_path: Path | str) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify that a .pt checkpoint is a GPR-trained model with our utility classes (not generic COCO)."""
    p = Path(model_path)
    if not p.exists():
        return False, f"Model file not found: {p}", {}

    ok, err = is_ultralytics_available()
    if not ok:
        return False, f"YOLO11 runtime unavailable ({err}). Install requirements.txt first.", {}

    from ultralytics import YOLO

    try:
        model = YOLO(str(p))
        names_dict = getattr(model, "names", {}) or {}
        class_names = [str(v) for v in names_dict.values()]
    except Exception as exc:
        return False, f"Failed to load checkpoint: {exc}", {}

    # Reject generic 80-class COCO pretrained weights explicitly
    if "person" in class_names or "bicycle" in class_names or len(class_names) == 80:
        return (
            False,
            "Rejected generic COCO pretrained weights. Generic YOLO11 cannot detect underground utilities; please train or load a GPR-trained checkpoint.",
            {"classes": class_names},
        )

    matched = [c for c in class_names if c in UTILITY_CLASSES]
    if not matched:
        return (
            False,
            f"Checkpoint classes {class_names} do not match GPR utility classes {UTILITY_CLASSES}.",
            {"classes": class_names},
        )

    meta = read_model_metadata(p)
    meta["classes"] = class_names
    return True, f"Valid GPR YOLO11 model ({len(matched)}/{len(UTILITY_CLASSES)} utility classes).", meta


def discover_trained_models() -> List[Dict[str, Any]]:
    """List .pt checkpoints inside models/ along with metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: List[Dict[str, Any]] = []
    for pt_file in sorted(MODELS_DIR.glob("*.pt")):
        # Never treat generic base weights as trained GPR models
        if pt_file.name.lower().startswith("yolo11") and not _meta_path_for(pt_file).exists():
            continue
        meta = read_model_metadata(pt_file)
        found.append(
            {
                "name": pt_file.name,
                "path": str(pt_file),
                "size_mb": round(pt_file.stat().st_size / (1024 * 1024), 2),
                "model_origin": meta.get("model_origin", "custom_gpr"),
                "meta": meta,
            }
        )
    return found


def train_yolo11_gpr(
    data_yaml: Path | str,
    epochs: int = 20,
    imgsz: int = 640,
    batch: int = 8,
    base_architecture: str = "yolo11n.pt",
    output_filename: str = "subsurface_yolo11_gpr.pt",
    model_origin: str = "simulated_gpr",
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Train YOLO11 on a GPR dataset (YAML) and save checkpoint + val/test metrics + confusion matrix."""
    ok, err = is_ultralytics_available()
    if not ok:
        raise RuntimeError(f"Cannot train YOLO11: {err}")

    import yaml
    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    runs_dir = MODELS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    try:
        model = YOLO(base_architecture)
    except Exception:
        # Fallback to architecture YAML if pretrained base download is unavailable offline
        model = YOLO("yolo11n.yaml")

    if progress_callback is not None:
        def _on_fit_epoch_end(trainer: Any) -> None:
            try:
                cur_ep = int(getattr(trainer, "epoch", 0)) + 1
                tot_ep = int(getattr(trainer, "epochs", epochs))
                metrics_dict = dict(getattr(trainer, "metrics", {}) or {})
                progress_callback(cur_ep, tot_ep, metrics_dict)
            except Exception:
                pass

        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    results = model.train(
        data=str(data_yaml),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        project=str(runs_dir),
        name="gpr_train",
        exist_ok=True,
        verbose=False,
    )

    save_dir = Path(getattr(results, "save_dir", runs_dir / "gpr_train"))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        raise FileNotFoundError("YOLO11 training completed but no weights file was produced.")

    target_pt = MODELS_DIR / output_filename
    shutil.copy2(best_pt, target_pt)

    # Run validation on val split
    val_metrics = validate_yolo11_gpr(target_pt, data_yaml, split="val")

    # Run test split evaluation if defined in dataset YAML
    test_metrics = None
    try:
        cfg_data = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8")) or {}
        if cfg_data.get("test"):
            test_metrics = validate_yolo11_gpr(target_pt, data_yaml, split="test")
    except Exception:
        test_metrics = None

    meta = {
        "model_name": output_filename,
        "model_origin": model_origin,
        "base_architecture": base_architecture,
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "data_yaml": str(data_yaml),
        "metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    _meta_path_for(target_pt).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "model_path": str(target_pt),
        "meta": meta,
        "metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def validate_yolo11_gpr(
    model_path: Path | str,
    data_yaml: Path | str,
    split: str = "val",
) -> Dict[str, Any]:
    """Validate a trained GPR YOLO11 model on val/test split and extract P/R/F1/mAP + confusion matrix."""
    ok, msg, _ = validate_gpr_checkpoint(model_path)
    if not ok:
        raise RuntimeError(msg)

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    val_res = model.val(data=str(data_yaml), split=split, verbose=False)
    box = val_res.box

    precision = float(getattr(box, "mp", 0.0))
    recall = float(getattr(box, "mr", 0.0))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 1e-9 else 0.0
    map50 = float(getattr(box, "map50", 0.0))
    map50_95 = float(getattr(box, "map", 0.0))

    per_class: Dict[str, Dict[str, float]] = {}
    names = getattr(model, "names", {}) or {}
    ap50_arr = getattr(box, "ap50", None)
    p_arr = getattr(box, "p", None)
    r_arr = getattr(box, "r", None)

    ap_cls = getattr(box, "ap_class_index", None)
    if ap_cls is None:
        ap_cls = []
    for idx, cls_idx in enumerate(ap_cls):
        cls_name = str(names.get(int(cls_idx), f"class_{cls_idx}"))
        p_val = float(p_arr[idx]) if p_arr is not None and idx < len(p_arr) else precision
        r_val = float(r_arr[idx]) if r_arr is not None and idx < len(r_arr) else recall
        f1_val = (2 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 1e-9 else 0.0
        ap50_val = float(ap50_arr[idx]) if ap50_arr is not None and idx < len(ap50_arr) else map50
        per_class[cls_name] = {
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "f1": round(f1_val, 4),
            "ap50": round(ap50_val, 4),
        }

    cm_matrix: Optional[List[List[float]]] = None
    cm_labels: List[str] = [str(names.get(i, UTILITY_CLASSES[i])) for i in range(len(UTILITY_CLASSES))] + ["background"]
    cm_obj = getattr(val_res, "confusion_matrix", None)
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        cm_matrix = np.asarray(cm_obj.matrix).tolist()

    return {
        "split": split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "per_class": per_class,
        "confusion_matrix": cm_matrix,
        "confusion_labels": cm_labels,
    }


def _compute_hyperbola_support(img_rgb: np.ndarray, bbox: Tuple[float, float, float, float]) -> float:
    """Explainable GPR domain heuristic: measure local energy symmetry along upper hyperbola limbs."""
    gray = np.dot(img_rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.float32)
    h, w = gray.shape
    x1, y1, x2, y2 = [int(np.clip(v, 0, m)) for v, m in zip(bbox, (w - 1, h - 1, w, h))]
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return 0.0
    patch = gray[y1:y2, x1:x2]
    # Compare high-frequency reflection energy in patch vs image background
    patch_energy = float(np.std(patch))
    bg_energy = float(np.std(gray)) + 1e-5
    ratio = patch_energy / bg_energy
    # Check left-right symmetry around box center (hyperbolas are roughly symmetric)
    mid = patch.shape[1] // 2
    if mid >= 2:
        left = patch[:, :mid]
        right = np.fliplr(patch[:, -mid:])
        corr = float(np.corrcoef(left.ravel(), right.ravel())[0, 1]) if np.std(left) > 1e-4 and np.std(right) > 1e-4 else 0.0
        sym = max(0.0, corr)
    else:
        sym = 0.5
    score = float(np.clip(0.55 * min(1.5, ratio) / 1.5 + 0.45 * sym, 0.0, 1.0))
    return round(score, 3)


def _extract_yolo_activation_map(model: Any, img_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Capture deep feature map activation energy from YOLO11 backbone/neck via forward hook (XAI)."""
    try:
        import torch

        activations: List[torch.Tensor] = []
        nn_layers = list(model.model.model)
        # Hook the last backbone / SPPF or neck layer before the Detect head
        target_idx = max(0, len(nn_layers) - 3)
        handle = nn_layers[target_idx].register_forward_hook(
            lambda _mod, _inp, out: activations.append(out[0] if isinstance(out, (tuple, list)) else out)
        )
        try:
            _ = model.predict(img_rgb, verbose=False, conf=0.05)
        finally:
            handle.remove()

        if not activations:
            return None
        feat = activations[0].detach().float().cpu()
        if feat.ndim == 4:
            feat = feat[0]
        # Spatial L2 activation energy across channels (Eigen-energy saliency)
        energy = torch.sqrt(torch.mean(feat ** 2, dim=0)).numpy()
        lo, hi = float(energy.min()), float(energy.max())
        if hi - lo > 1e-6:
            energy = (energy - lo) / (hi - lo)
        else:
            energy = np.zeros_like(energy)

        h, w = img_rgb.shape[:2]
        if cv2 is not None:
            cam = cv2.resize(energy.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            cam_img = Image.fromarray((energy * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
            cam = np.array(cam_img, dtype=np.float32) / 255.0
        return np.clip(cam, 0.0, 1.0)
    except Exception:
        return None


def predict_with_xai(
    model_path: Path | str,
    img_rgb: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    review_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Run YOLO11 inference on a GPR B-scan image and generate XAI heatmap + uncertainty flags."""
    ok, msg, meta = validate_gpr_checkpoint(model_path)
    if not ok:
        raise RuntimeError(msg)

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    results = model.predict(
        img_rgb,
        conf=float(conf_threshold),
        iou=float(iou_threshold),
        verbose=False,
    )

    detections: List[Dict[str, Any]] = []
    if results:
        r0 = results[0]
        names = getattr(r0, "names", getattr(model, "names", {}))
        boxes = r0.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                cls_name = str(names.get(int(cls_id), UTILITY_CLASSES[0]))
                if cls_name not in UTILITY_CLASSES:
                    continue
                x1, y1, x2, y2 = [round(float(v), 2) for v in box]
                hyperbola_score = _compute_hyperbola_support(img_rgb, (x1, y1, x2, y2))
                uncertain = float(conf) < float(review_threshold) or hyperbola_score < 0.35
                detections.append(
                    {
                        "utility_class": cls_name,
                        "confidence": round(float(conf), 4),
                        "bbox": [x1, y1, x2, y2],
                        "hyperbola_support": hyperbola_score,
                        "needs_review": uncertain,
                        "review_reason": (
                            f"Low confidence ({conf:.2f} < {review_threshold:.2f})"
                            if float(conf) < float(review_threshold)
                            else ("Weak hyperbola symmetry" if hyperbola_score < 0.35 else "High-confidence reflection")
                        ),
                    }
                )

    cam = _extract_yolo_activation_map(model, img_rgb)
    return {
        "detections": detections,
        "xai_heatmap": cam,
        "model_meta": meta,
    }


def render_detections_overlay(
    img_rgb: np.ndarray,
    detections: List[Dict[str, Any]],
    xai_heatmap: Optional[np.ndarray] = None,
    heatmap_alpha: float = 0.42,
) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, and optional XAI activation overlay."""
    canvas = img_rgb.copy()

    if xai_heatmap is not None and cv2 is not None:
        hm_u8 = np.clip(xai_heatmap * 255.0, 0, 255).astype(np.uint8)
        colored_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        canvas = cv2.addWeighted(canvas, 1.0 - heatmap_alpha, colored_rgb, heatmap_alpha, 0)

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)

    for det in detections:
        if det.get("verification_status") == "rejected":
            continue
        cls_name = det["utility_class"]
        meta = UTILITY_METADATA.get(cls_name, {})
        color = str(meta.get("color", "#38BDF8"))
        short = str(meta.get("short", cls_name.upper()))
        conf = float(det.get("confidence", 1.0))

        if "bbox" in det:
            x1, y1, x2, y2 = det["bbox"]
        else:
            x1, y1, x2, y2 = det["bbox_x1"], det["bbox_y1"], det["bbox_x2"], det["bbox_y2"]

        status = det.get("verification_status", "pending")
        tag = f"{short} {conf:.2f}"
        if status in ("confirmed", "corrected"):
            tag += f" [{status.upper()}]"
        elif det.get("needs_review"):
            tag += " [REVIEW]"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text_y = max(2, int(y1) - 16)
        draw.rectangle([int(x1), text_y, int(x1) + len(tag) * 7 + 8, text_y + 15], fill="#071120")
        draw.text((int(x1) + 4, text_y + 2), tag, fill=color)

        # Mark estimated hyperbola apex
        apex_x = (x1 + x2) / 2.0
        apex_y = y1 + 0.18 * max(1.0, y2 - y1)
        draw.ellipse([apex_x - 4, apex_y - 4, apex_x + 4, apex_y + 4], fill="#FFFFFF", outline=color, width=2)

    return np.array(pil_img, dtype=np.uint8)
