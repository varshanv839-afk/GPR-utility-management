"""Automated verification tests for SUBSURFACE AI upgraded modules."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subsurface.acquisition import (
    ingest_gpr_scan_files,
    ingest_gpr_scan_files_detailed,
    probe_gpr_hardware_interfaces,
    validate_and_decode_uploaded_image,
)
from subsurface.assistant import answer_project_question
from subsurface.camera import open_camera_stream, probe_camera_devices, release_camera_stream, save_camera_capture
from subsurface.database import DatabaseManager
from subsurface.detector import is_ultralytics_available, validate_gpr_checkpoint
from subsurface.evaluation import evaluate_predictions_against_ground_truth, explain_sim_vs_real_gap
from subsurface.pdf_report import generate_engineering_pdf_report
from subsurface.physics import (
    calibrate_velocity_from_known_target,
    compute_detection_physics,
    interpolate_gps_along_scan,
    velocity_from_permittivity,
)
from subsurface.preprocessing import PreprocessConfig, load_image_rgb, preprocess_gpr_image
from subsurface.quality import analyze_scan_quality
from subsurface.risk_planner import evaluate_excavation_risk, evaluate_stop_alerts, trigger_audible_buzzer
from subsurface.route_reconstruction import reconstruct_utility_routes
from subsurface.synthetic_gpr import (
    create_300_image_gpr_dataset,
    create_sample_corridor_scans,
    generate_simulated_bscan,
    validate_yolo_dataset,
)


class _DummyUpload:
    def __init__(self, name: str, arr: np.ndarray) -> None:
        self.name = name
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        buf.seek(0)
        self._buf = buf

    def read(self, *args: int) -> bytes:
        return self._buf.read(*args)

    def seek(self, pos: int) -> int:
        return self._buf.seek(pos)

    def tell(self) -> int:
        return self._buf.tell()


class SubsurfaceCoreTests(unittest.TestCase):
    def test_physics_and_calibration(self) -> None:
        v = velocity_from_permittivity(9.0)
        self.assertAlmostEqual(v, 0.299792458 / 3.0, places=5)

        phys = compute_detection_physics(
            bbox=(300.0, 100.0, 340.0, 180.0),
            image_width_px=640,
            image_height_px=480,
            scan_length_m=10.0,
            time_window_ns=60.0,
            time_zero_ns=2.0,
            velocity_m_per_ns=v,
            is_calibrated=True,
            survey_line_y_m=2.0,
        )
        self.assertTrue(phys["is_calibrated"])
        self.assertAlmostEqual(phys["horizontal_pos_m"], 5.0, places=2)
        self.assertGreater(phys["estimated_depth_m"], 0.4)

        back = calibrate_velocity_from_known_target(
            known_depth_m=phys["estimated_depth_m"],
            measured_apex_y_px=phys["apex_y_px"],
            image_height_px=480,
            time_window_ns=60.0,
            time_zero_ns=2.0,
        )
        self.assertAlmostEqual(back["soil_permittivity"], 9.0, delta=0.2)
        self.assertEqual(interpolate_gps_along_scan(3.0, 10.0, None, None, None, None), (None, None))

    def test_camera_and_acquisition_safety(self) -> None:
        probe = probe_camera_devices(max_index=1)
        self.assertTrue(probe["opencv_available"])
        cap, msg = open_camera_stream(99)  # non-existent device must fail gracefully
        self.assertIsNone(cap)
        self.assertIn("Unable to open", msg)
        release_camera_stream(cap)

        hw = probe_gpr_hardware_interfaces()
        self.assertIn("hardware_connected", hw)
        self.assertIn("status_message", hw)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = DatabaseManager(tmp_path / "cam_test.db")
            pid = db.list_projects()[0]["id"]

            dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
            saved = save_camera_capture(dummy_frame, camera_index=0, output_dir=tmp_path / "cam")
            self.assertTrue(Path(saved["image_path"]).exists())
            db.add_camera_capture(pid, saved["image_path"], saved["width_px"], saved["height_px"])
            self.assertEqual(len(db.list_camera_captures(pid)), 1)

            bscan, _ = generate_simulated_bscan(seed=12)
            ing = ingest_gpr_scan_files(db, pid, [_DummyUpload("test_scan.png", bscan)], dataset_type="simulated")
            self.assertEqual(len(ing), 1)
            self.assertEqual(len(db.list_scans(pid)), 1)

    def test_gpr_upload_png_jpg_invalid_and_duplicates(self) -> None:
        class _RawUpload:
            def __init__(self, name: str, raw: bytes) -> None:
                self.name = name
                self._raw = raw

            def getvalue(self) -> bytes:
                return self._raw

        bscan_png, _ = generate_simulated_bscan(seed=31)
        bscan_jpg, _ = generate_simulated_bscan(seed=32)

        buf_png = io.BytesIO()
        Image.fromarray(bscan_png).convert("RGBA").save(buf_png, format="PNG")
        png_bytes = buf_png.getvalue()

        buf_jpg = io.BytesIO()
        Image.fromarray(bscan_jpg).save(buf_jpg, format="JPEG", quality=92)
        jpg_bytes = buf_jpg.getvalue()

        corrupt_png_bytes = b"this is not a real png image"
        bad_ext_bytes = png_bytes

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = DatabaseManager(tmp_path / "upload_test.db")
            pid = db.list_projects()[0]["id"]

            # Pre-check validator on valid PNG, valid JPG, invalid corrupt PNG, and invalid .txt
            v_png = validate_and_decode_uploaded_image(_RawUpload("Line 01 (RGBA).png", png_bytes))
            v_jpg = validate_and_decode_uploaded_image(_RawUpload("Line_02.JPG", jpg_bytes))
            v_bad = validate_and_decode_uploaded_image(_RawUpload("corrupt_scan.png", corrupt_png_bytes))
            v_ext = validate_and_decode_uploaded_image(_RawUpload("notes.txt", bad_ext_bytes))

            self.assertTrue(v_png["valid"])
            self.assertEqual(v_png["format"], "PNG")
            self.assertTrue(v_jpg["valid"])
            self.assertEqual(v_jpg["format"], "JPEG")
            self.assertFalse(v_bad["valid"])
            self.assertIn("Corrupted or invalid", v_bad["error"])
            self.assertFalse(v_ext["valid"])
            self.assertIn("Unsupported file extension", v_ext["error"])

            # Ingest valid PNG + valid JPG + invalid file + duplicate PNG in one batch
            res = ingest_gpr_scan_files_detailed(
                db=db,
                project_id=pid,
                uploaded_files=[
                    _RawUpload("Line 01 (RGBA).png", png_bytes),
                    _RawUpload("Line_02.JPG", jpg_bytes),
                    _RawUpload("corrupt_scan.png", corrupt_png_bytes),
                    _RawUpload("Line 01 duplicate.png", png_bytes),
                ],
                dataset_type="real",
            )
            self.assertEqual(len(res["saved"]), 2)
            self.assertEqual(len(res["errors"]), 1)
            self.assertEqual(len(res["duplicates"]), 1)

            # Re-uploading same JPG must be caught by SQLite duplicate check
            res_dup = ingest_gpr_scan_files_detailed(
                db=db,
                project_id=pid,
                uploaded_files=[_RawUpload("Line_02_again.jpg", jpg_bytes)],
                dataset_type="real",
            )
            self.assertEqual(len(res_dup["saved"]), 0)
            self.assertEqual(len(res_dup["duplicates"]), 1)

            # Verify saved images load into PIL & OpenCV preprocessing cleanly
            for sc in db.list_scans(pid):
                loaded = load_image_rgb(sc["original_path"])
                proc, stats = preprocess_gpr_image(loaded, PreprocessConfig())
                self.assertEqual(proc.shape, loaded.shape)
                self.assertTrue(stats["opencv_active"])

    def test_300_image_dataset_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "ds300"
            res = create_300_image_gpr_dataset(ds_dir, train_count=210, val_count=60, test_count=30, seed=2026)
            val = res["validation"]
            self.assertTrue(val["passed"])
            self.assertEqual(val["total_images"], 300)
            self.assertEqual(val["split_counts"], {"train": 210, "val": 60, "test": 30})
            self.assertEqual(val["duplicate_count"], 0)
            self.assertEqual(len(val["corrupt_images"]), 0)
            self.assertEqual(len(val["invalid_labels"]), 0)
            self.assertEqual(validate_yolo_dataset(ds_dir)["total_images"], 300)

    def test_database_routes_stop_buzzer_eval_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = DatabaseManager(tmp_path / "test.db")
            projects = db.list_projects()
            pid = projects[0]["id"]

            sample_info = create_sample_corridor_scans(tmp_path / "samples")
            self.assertEqual(len(sample_info["scans"]), 4)

            for idx, sc in enumerate(sample_info["scans"], start=1):
                sid = db.add_scan(
                    project_id=pid,
                    scan_name=sc["scan_name"],
                    original_path=sc["path"],
                    width_px=640,
                    height_px=480,
                    dataset_type="simulated",
                    scan_order=idx,
                    survey_line_y_m=sc["survey_line_y_m"],
                    soil_permittivity=12.0,
                    velocity_m_per_ns=velocity_from_permittivity(12.0),
                    is_calibrated=True,
                )
                for ann in sc["annotations"]:
                    x1, y1, x2, y2 = ann["bbox"]
                    phys = compute_detection_physics(
                        (x1, y1, x2, y2), 640, 480, 10.0, 60.0, 2.0, velocity_from_permittivity(12.0), True, sc["survey_line_y_m"]
                    )
                    db.add_detection(
                        {
                            "scan_id": sid,
                            "utility_class": ann["utility_class"],
                            "confidence": 0.85,
                            "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                            **phys,
                            "source": "yolo11",
                            "verification_status": "pending",
                        }
                    )

            scans = db.list_scans(pid)
            dets = db.list_detections_for_project(pid)
            self.assertEqual(len(scans), 4)
            self.assertGreaterEqual(len(dets), 9)

            db.verify_detection(dets[0]["id"], "confirm", reviewer="Tester", notes="Clear apex")
            self.assertEqual(len(db.list_verification_history(pid)), 1)

            routes = reconstruct_utility_routes(scans, dets)
            self.assertGreaterEqual(routes["summary"]["total_routes"], 3)
            self.assertGreaterEqual(routes["summary"]["missing_sections"], 1)

            risk = evaluate_excavation_risk(
                detections=dets, x_min_m=4.8, x_max_m=6.2, y_min_m=0.0, y_max_m=4.0,
                excavation_depth_m=1.0, safety_buffer_m=1.0, routes=routes["routes"],
            )
            self.assertEqual(risk["overall_risk"], "HIGH")

            stop_res = evaluate_stop_alerts(
                detections=dets, stop_clearance_m=0.75, warning_clearance_m=1.50,
                proposed_cut_depth_m=1.0, x_min_m=4.8, x_max_m=6.2, y_min_m=0.0, y_max_m=4.0,
            )
            self.assertEqual(stop_res["state"], "STOP")
            self.assertGreater(len(stop_res["stop_alerts"]), 0)

            buz = trigger_audible_buzzer(enabled=False)
            self.assertFalse(buz["triggered"])
            buz_on = trigger_audible_buzzer(enabled=True, pulses=1, duration_ms=40)
            self.assertTrue(buz_on["triggered"])

            al0 = stop_res["stop_alerts"][0]
            nm_id = db.add_near_miss_event(
                project_id=pid, scan_id=al0["scan_id"], detection_id=al0["detection_id"],
                utility_class=al0["utility_class"], estimated_clearance_m=al0["estimated_clearance_m"],
                stop_threshold_m=0.75, estimated_depth_m=al0["estimated_depth_m"],
                is_calibrated=al0["is_calibrated"], reason=al0["reason"],
                buzzer_triggered=buz_on["triggered"], buzzer_channel=buz_on["channel"],
            )
            nm_list = db.list_near_miss_events(pid)
            self.assertEqual(len(nm_list), 1)
            db.acknowledge_near_miss_event(nm_id)
            self.assertTrue(db.list_near_miss_events(pid)[0]["acknowledged"])

            # PDF Generation Test
            pdf_out = generate_engineering_pdf_report(
                project=projects[0], scans=scans, detections=dets, route_result=routes,
                risk_result=risk, evaluations=[], near_miss_events=nm_list,
                output_filename="test_report.pdf",
            )
            self.assertTrue(pdf_out.exists())
            self.assertGreater(pdf_out.stat().st_size, 1000)
            pdf_out.unlink(missing_ok=True)

            # Evaluation & Assistant
            eval_res = evaluate_predictions_against_ground_truth(
                predictions=[{"scan_id": 1, "utility_class": "water_pipeline", "confidence": 0.9, "bbox": [10, 10, 50, 50]}],
                ground_truth=[{"scan_id": 1, "utility_class": "water_pipeline", "bbox": [12, 12, 52, 52]}],
            )
            self.assertEqual(eval_res["f1"], 1.0)
            self.assertTrue(len(explain_sim_vs_real_gap([], [])) >= 4)
            ans = answer_project_question("What are the excavation risks?", projects[0], scans, dets, routes, risk, [])
            self.assertIn("HIGH", ans)

            # YOLO11 runtime check + COCO rejection guard
            ok_yolo, _ = is_ultralytics_available()
            self.assertTrue(ok_yolo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
