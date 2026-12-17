"""Automated verification tests for SUBSURFACE AI core modules."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subsurface.assistant import answer_project_question
from subsurface.database import DatabaseManager
from subsurface.evaluation import evaluate_predictions_against_ground_truth, explain_sim_vs_real_gap
from subsurface.physics import (
    calibrate_velocity_from_known_target,
    compute_detection_physics,
    interpolate_gps_along_scan,
    velocity_from_permittivity,
)
from subsurface.preprocessing import PreprocessConfig, preprocess_gpr_image
from subsurface.quality import analyze_scan_quality
from subsurface.risk_planner import evaluate_excavation_risk
from subsurface.route_reconstruction import reconstruct_utility_routes
from subsurface.synthetic_gpr import create_sample_corridor_scans, generate_simulated_bscan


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

        # Never fabricate GPS coordinates when missing
        self.assertEqual(interpolate_gps_along_scan(3.0, 10.0, None, None, None, None), (None, None))

    def test_synthetic_preprocessing_and_quality(self) -> None:
        img, anns = generate_simulated_bscan(
            targets=[
                {"utility_class": "water_pipeline", "x_m": 3.0, "depth_m": 1.0},
                {"utility_class": "electrical_cable", "x_m": 6.5, "depth_m": 0.7},
            ],
            seed=7,
        )
        self.assertEqual(img.shape, (480, 640, 3))
        self.assertEqual(len(anns), 2)

        q_raw = analyze_scan_quality(img)
        self.assertIn(q_raw["grade"], ("Good", "Fair", "Poor"))
        self.assertTrue(0.0 <= q_raw["overall_score"] <= 100.0)

        proc, stats = preprocess_gpr_image(img, PreprocessConfig())
        self.assertEqual(proc.shape, img.shape)
        self.assertIn("output_std", stats)

    def test_database_routes_risk_eval_and_assistant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = DatabaseManager(tmp_path / "test.db")
            projects = db.list_projects()
            pid = projects[0]["id"]

            sample_info = create_sample_corridor_scans(tmp_path / "samples")
            self.assertEqual(len(sample_info["scans"]), 4)

            scan_ids = []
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
                scan_ids.append(sid)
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
                            "bbox_x1": x1,
                            "bbox_y1": y1,
                            "bbox_x2": x2,
                            "bbox_y2": y2,
                            **phys,
                            "source": "yolo11",
                            "verification_status": "pending",
                        }
                    )

            scans = db.list_scans(pid)
            dets = db.list_detections_for_project(pid)
            self.assertEqual(len(scans), 4)
            self.assertGreaterEqual(len(dets), 9)

            # Verify detection + audit trail
            first_id = dets[0]["id"]
            db.verify_detection(first_id, "confirm", reviewer="Tester", notes="Clear apex")
            history = db.list_verification_history(pid)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["new_status"], "confirmed")

            # Route reconstruction: should reconstruct water, electrical, and drainage (with gap on line 3!)
            routes = reconstruct_utility_routes(scans, dets)
            self.assertGreaterEqual(routes["summary"]["total_routes"], 3)
            self.assertGreaterEqual(routes["summary"]["missing_sections"], 1)

            # Excavation risk overlapping electrical cable at X~5.5m, depth~0.6m
            risk = evaluate_excavation_risk(
                detections=dets,
                x_min_m=4.8,
                x_max_m=6.2,
                y_min_m=0.0,
                y_max_m=4.0,
                excavation_depth_m=1.0,
                safety_buffer_m=1.0,
                routes=routes["routes"],
            )
            self.assertEqual(risk["overall_risk"], "HIGH")
            self.assertGreater(len(risk["conflicts"]), 0)

            # Evaluation IoU test
            eval_res = evaluate_predictions_against_ground_truth(
                predictions=[{"scan_id": 1, "utility_class": "water_pipeline", "confidence": 0.9, "bbox": [10, 10, 50, 50]}],
                ground_truth=[{"scan_id": 1, "utility_class": "water_pipeline", "bbox": [12, 12, 52, 52]}],
            )
            self.assertEqual(eval_res["f1"], 1.0)
            self.assertTrue(len(explain_sim_vs_real_gap([], [])) >= 4)

            # Grounded Assistant
            ans = answer_project_question("What are the excavation risks?", projects[0], scans, dets, routes, risk, [])
            self.assertIn("HIGH", ans)


if __name__ == "__main__":
    unittest.main(verbosity=2)
