"""Feature A: Continuous Utility Route Reconstruction across multiple GPR B-scans."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def reconstruct_utility_routes(
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    max_lateral_jump_m: float = 1.5,
    max_depth_jump_m: float = 0.40,
    min_confidence_for_certain: float = 0.50,
) -> Dict[str, Any]:
    """Associate detections across ordered scans into continuous routes, uncertain links, and gaps.

    Never connects detections of different utility classes or detections whose lateral/depth
    separation exceeds physical continuity thresholds.
    """
    active_dets = [d for d in detections if d.get("verification_status") != "rejected"]
    if not scans or not active_dets:
        return {
            "routes": [],
            "isolated_detections": active_dets,
            "missing_sections": [],
            "summary": {
                "total_routes": 0,
                "certain_segments": 0,
                "uncertain_segments": 0,
                "missing_sections": 0,
                "isolated_count": len(active_dets),
            },
        }

    scan_by_id = {s["id"]: s for s in scans}
    ordered_scans = sorted(scans, key=lambda s: (s["survey_line_y_m"], s["scan_order"], s["id"]))
    scan_index_map = {s["id"]: idx for idx, s in enumerate(ordered_scans)}

    # Group detections by utility_class so disparate utilities are NEVER bridged
    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for det in active_dets:
        by_class.setdefault(det["utility_class"], []).append(det)

    routes: List[Dict[str, Any]] = []
    isolated: List[Dict[str, Any]] = []
    missing_sections: List[Dict[str, Any]] = []
    route_counter = 1

    for cls_name, cls_dets in by_class.items():
        # Sort by survey line Y (and scan order), then horizontal position X
        sorted_dets = sorted(
            cls_dets,
            key=lambda d: (
                scan_index_map.get(d["scan_id"], 0),
                d.get("survey_y_m", 0.0),
                d["horizontal_pos_m"],
            ),
        )

        # Active tracks: each track holds nodes & segment metadata
        tracks: List[Dict[str, Any]] = []

        for det in sorted_dets:
            s_idx = scan_index_map.get(det["scan_id"], 0)
            best_track = None
            best_cost = float("inf")
            best_meta: Dict[str, Any] = {}

            for trk in tracks:
                last_node = trk["nodes"][-1]
                last_s_idx = scan_index_map.get(last_node["scan_id"], 0)
                scan_gap = s_idx - last_s_idx
                # Cannot connect two detections on the exact same scan line
                if scan_gap <= 0:
                    continue

                dx = abs(float(det["horizontal_pos_m"]) - float(last_node["horizontal_pos_m"]))
                dz = abs(float(det["estimated_depth_m"]) - float(last_node["estimated_depth_m"]))
                dy = abs(float(det.get("survey_y_m", 0.0)) - float(last_node.get("survey_y_m", 0.0)))

                # Allow slightly wider lateral tolerance when 1 intermediate scan was skipped,
                # but strictly forbid connecting across > 2 missing scans or large jumps.
                if scan_gap > 2:
                    continue
                allowed_dx = max_lateral_jump_m * (1.25 if scan_gap == 2 else 1.0)
                allowed_dz = max_depth_jump_m * (1.25 if scan_gap == 2 else 1.0)

                if dx <= allowed_dx and dz <= allowed_dz:
                    cost = math.hypot(dx, dz * 2.0) + 0.5 * (scan_gap - 1)
                    if cost < best_cost:
                        best_cost = cost
                        best_track = trk
                        best_meta = {
                            "dx_m": round(dx, 3),
                            "dy_m": round(dy, 3),
                            "dz_m": round(dz, 3),
                            "scan_gap": scan_gap,
                        }

            if best_track is not None:
                prev_node = best_track["nodes"][-1]
                seg_status, reason = _classify_segment_evidence(
                    prev_node, det, best_meta, max_lateral_jump_m, max_depth_jump_m, min_confidence_for_certain
                )
                best_track["segments"].append(
                    {
                        "from_detection_id": prev_node["id"],
                        "to_detection_id": det["id"],
                        "from_pos": (
                            prev_node["horizontal_pos_m"],
                            prev_node.get("survey_y_m", 0.0),
                            prev_node["estimated_depth_m"],
                        ),
                        "to_pos": (
                            det["horizontal_pos_m"],
                            det.get("survey_y_m", 0.0),
                            det["estimated_depth_m"],
                        ),
                        "status": seg_status,
                        "reason": reason,
                        **best_meta,
                    }
                )
                if best_meta["scan_gap"] > 1:
                    # Record explicit missing intermediate scan section(s)
                    prev_idx = scan_index_map.get(prev_node["scan_id"], 0)
                    curr_idx = scan_index_map.get(det["scan_id"], 0)
                    for mid_idx in range(prev_idx + 1, curr_idx):
                        mid_scan = ordered_scans[mid_idx]
                        missing_sections.append(
                            {
                                "route_id": best_track["route_id"],
                                "utility_class": cls_name,
                                "missing_scan_name": mid_scan["scan_name"],
                                "expected_x_m": round(
                                    0.5 * (prev_node["horizontal_pos_m"] + det["horizontal_pos_m"]), 2
                                ),
                                "expected_y_m": mid_scan["survey_line_y_m"],
                                "expected_depth_m": round(
                                    0.5 * (prev_node["estimated_depth_m"] + det["estimated_depth_m"]), 2
                                ),
                                "reason": f"Expected {cls_name} continuation absent in {mid_scan['scan_name']} (possible attenuation, clutter, or termination).",
                            }
                        )
                best_track["nodes"].append(det)
            else:
                tracks.append(
                    {
                        "route_id": f"ROUTE-{route_counter:02d}",
                        "utility_class": cls_name,
                        "nodes": [det],
                        "segments": [],
                    }
                )
                route_counter += 1

        for trk in tracks:
            if len(trk["nodes"]) >= 2:
                all_cal = all(bool(n.get("is_calibrated", False)) for n in trk["nodes"])
                avg_depth = sum(n["estimated_depth_m"] for n in trk["nodes"]) / len(trk["nodes"])
                trk["all_calibrated"] = all_cal
                trk["mean_depth_m"] = round(avg_depth, 3)
                trk["scan_names"] = [
                    scan_by_id[n["scan_id"]]["scan_name"] for n in trk["nodes"] if n["scan_id"] in scan_by_id
                ]
                routes.append(trk)
            else:
                isolated.extend(trk["nodes"])

    certain_segs = sum(
        1 for r in routes for s in r["segments"] if s["status"] == "connected"
    )
    uncertain_segs = sum(
        1 for r in routes for s in r["segments"] if s["status"] == "uncertain"
    )

    return {
        "routes": routes,
        "isolated_detections": isolated,
        "missing_sections": missing_sections,
        "summary": {
            "total_routes": len(routes),
            "certain_segments": certain_segs,
            "uncertain_segments": uncertain_segs,
            "missing_sections": len(missing_sections),
            "isolated_count": len(isolated),
        },
    }


def _classify_segment_evidence(
    prev_node: Dict[str, Any],
    curr_node: Dict[str, Any],
    meta: Dict[str, Any],
    max_dx: float,
    max_dz: float,
    min_conf: float,
) -> Tuple[str, str]:
    """Classify a link as 'connected' or 'uncertain' with an explicit engineering reason."""
    reasons: List[str] = []
    if meta["scan_gap"] > 1:
        reasons.append(f"Skipped {meta['scan_gap'] - 1} intermediate scan(s)")
    if meta["dx_m"] > 0.65 * max_dx:
        reasons.append(f"Large lateral shift ({meta['dx_m']:.2f} m)")
    if meta["dz_m"] > 0.65 * max_dz:
        reasons.append(f"Depth variation ({meta['dz_m']:.2f} m)")
    if float(prev_node.get("confidence", 1.0)) < min_conf or float(curr_node.get("confidence", 1.0)) < min_conf:
        reasons.append("Low AI confidence on endpoint(s)")
    if not (prev_node.get("is_calibrated") and curr_node.get("is_calibrated")):
        reasons.append("Uncalibrated depth on endpoint(s)")

    if reasons:
        return "uncertain", "; ".join(reasons)
    return "connected", f"Consistent spatial continuity (dx={meta['dx_m']:.2f} m, dz={meta['dz_m']:.2f} m)"
