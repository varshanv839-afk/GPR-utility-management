"""Feature H: Grounded AI Project Assistant (uses actual SQLite project data, never invents results)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from subsurface.config import UTILITY_METADATA


def answer_project_question(
    question: str,
    project: Dict[str, Any],
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Dict[str, Any],
    risk_result: Optional[Dict[str, Any]],
    evaluations: List[Dict[str, Any]],
) -> str:
    """Answer user questions strictly grounded in live project database records."""
    q = question.strip().lower()
    active_dets = [d for d in detections if d.get("verification_status") != "rejected"]

    if not scans and not active_dets:
        return (
            f"Workspace **{project.get('name')}** currently has **0 uploaded GPR scans** and **0 detections**. "
            "Upload GPR B-scan images (or load the labeled Simulated Corridor sample scans) in **Module 1** to begin analysis."
        )

    # 1. Excavation risk & safety questions
    if any(k in q for k in ("risk", "excavat", "dig", "safe", "conflict", "hazard", "buffer")):
        if not risk_result:
            return (
                "No excavation zone has been evaluated yet for this project. "
                "Open **Excavation Risk Planner**, enter the proposed X/Y bounds and excavation depth, "
                "and run the assessment. Remember: results are decision support only, not a guarantee of safety."
            )
        ez = risk_result["excavation_zone"]
        lines = [
            f"**Excavation Risk Assessment (`{risk_result['overall_risk']}` RISK)** for zone "
            f"`X=[{ez['x_min_m']:.2f}, {ez['x_max_m']:.2f}] m`, `Y=[{ez['y_min_m']:.2f}, {ez['y_max_m']:.2f}] m`, "
            f"depth `{ez['depth_m']:.2f} m` (buffer `{ez['safety_buffer_m']:.2f} m`):",
        ]
        if risk_result["conflicts"]:
            for c in risk_result["conflicts"]:
                cal_tag = "Calibrated" if c["is_calibrated"] else "UNCALIBRATED"
                lines.append(
                    f"- **{c['risk_level']}** | {c['utility_label']} (#{c['detection_id']}) at "
                    f"`X={c['pos_x_m']:.2f} m, Y={c['pos_y_m']:.2f} m, Depth={c['depth_m']:.2f} m` ({cal_tag}) — "
                    f"Effective clearance `{c['effective_clearance_m']:.2f} m` ({'; '.join(c['rule_triggers'])})"
                )
        else:
            lines.append("- No detected utilities fall within the flagged conflict distance.")
        lines.append("\n**Recommended Actions:**")
        for r in risk_result["recommendations"]:
            lines.append(f"- {r}")
        lines.append(f"\n> {risk_result['disclaimer']}")
        return "\n".join(lines)

    # 2. Depth & calibration questions
    if any(k in q for k in ("depth", "calibrat", "soil", "permittivity", "velocity", "deep")):
        cal_scans = [s for s in scans if s.get("is_calibrated")]
        uncal_scans = [s for s in scans if not s.get("is_calibrated")]
        lines = [
            f"**Depth & Calibration Status:** `{len(cal_scans)}/{len(scans)}` scans are calibrated "
            f"(`{len(uncal_scans)}` uncalibrated)."
        ]
        if uncal_scans:
            lines.append(
                "- **Warning:** Uncalibrated scans ("
                + ", ".join(s["scan_name"] for s in uncal_scans)
                + ") use default permittivity assumptions and must be treated as indicative only."
            )
        for d in active_dets[:15]:
            cal_lbl = "Calibrated" if d.get("is_calibrated") else "UNCALIBRATED"
            label = UTILITY_METADATA.get(d["utility_class"], {}).get("label", d["utility_class"])
            lines.append(
                f"- #{d['id']} **{label}** ({d.get('scan_name', d['scan_id'])}): "
                f"`{d['estimated_depth_m']:.2f} ± {d.get('depth_uncertainty_m', 0):.2f} m` "
                f"at `X={d['horizontal_pos_m']:.2f} m` (t={d['travel_time_ns']:.2f} ns, **{cal_lbl}**)"
            )
        return "\n".join(lines)

    # 3. Route reconstruction & gaps
    if any(k in q for k in ("route", "continuous", "connect", "gap", "missing")):
        sm = route_result["summary"]
        lines = [
            f"**Continuous Utility Route Summary:** `{sm['total_routes']}` routes reconstructed "
            f"(`{sm['certain_segments']}` high-confidence segments, `{sm['uncertain_segments']}` uncertain links, "
            f"`{sm['missing_sections']}` missing sections, `{sm['isolated_count']}` isolated detections)."
        ]
        for rt in route_result["routes"]:
            lines.append(
                f"- **{rt['route_id']}** ({rt['utility_class']}): {len(rt['nodes'])} nodes across "
                f"{', '.join(rt.get('scan_names', []))} | Mean depth `{rt['mean_depth_m']:.2f} m` | "
                f"{'Calibrated' if rt.get('all_calibrated') else 'Includes uncalibrated nodes'}"
            )
        for gap in route_result["missing_sections"]:
            lines.append(f"- **Gap Alert ({gap['route_id']}):** {gap['reason']}")
        return "\n".join(lines)

    # 4. Scan quality & preprocessing
    if any(k in q for k in ("quality", "noise", "snr", "contrast", "poor", "scan")):
        lines = [f"**GPR Scan Summary ({len(scans)} scans):**"]
        for s in scans:
            q_score = s.get("quality_score")
            q_grade = s.get("quality_grade") or "Not analyzed"
            score_txt = f"{q_score:.1f}/100 ({q_grade})" if q_score is not None else "Not analyzed"
            lines.append(
                f"- **{s['scan_name']}** [{s['dataset_type'].upper()}]: Quality `{score_txt}`, "
                f"Length `{s['scan_length_m']} m`, Time Window `{s['time_window_ns']} ns`, "
                f"GPS={'Yes' if s.get('gps_start_lat') is not None else 'None'}"
            )
            sugs = s.get("quality_details", {}).get("suggestions", [])
            if sugs and q_grade in ("Poor", "Fair"):
                lines.append(f"  - Suggestion: {sugs[0]}")
        return "\n".join(lines)

    # 5. Model performance / Simulated vs Real / Limitations
    if any(k in q for k in ("model", "yolo", "sim", "real", "accuracy", "map", "f1", "limit")):
        lines = ["**Model Evaluation & Project Limitations:**"]
        if evaluations:
            for ev in evaluations[:6]:
                lines.append(
                    f"- **{ev['model_name']}** [{ev['dataset_type'].upper()} - {ev['dataset_name']}]: "
                    f"Precision `{ev['precision_score']:.3f}`, Recall `{ev['recall_score']:.3f}`, "
                    f"F1 `{ev['f1_score']:.3f}`, mAP@50 `{ev['map50']:.3f}`"
                )
        else:
            lines.append("- No model validation evaluations have been logged in the database yet.")
        lines.extend(
            [
                "\n**Key Technical Limitations:**",
                "- GPR penetration depth and reflection clarity degrade sharply in high-conductivity wet clay or saline soils.",
                "- Depth accuracy requires calibrated soil relative permittivity (`eps_r`) and accurate time-zero (`t0`) offset.",
                "- Models trained solely on simulated hyperbolas experience a domain gap on cluttered real field B-scans.",
                "- Non-metallic/small-diameter conduits or utilities parallel to the scan line may produce weak or absent hyperbolas.",
            ]
        )
        return "\n".join(lines)

    # 6. General / Detections overview fallback
    counts: Dict[str, int] = {}
    for d in active_dets:
        counts[d["utility_class"]] = counts.get(d["utility_class"], 0) + 1
    breakdown = ", ".join(f"{UTILITY_METADATA.get(k, {}).get('label', k)}: {v}" for k, v in counts.items()) or "None"
    confs = [float(d["confidence"]) for d in active_dets]
    avg_conf = f"{sum(confs) / len(confs):.2f}" if confs else "N/A"
    return (
        f"**Project `{project.get('name')}` Overview (from live SQLite records):**\n"
        f"- **Scans:** `{len(scans)}` loaded ({sum(1 for s in scans if s.get('is_calibrated'))} calibrated)\n"
        f"- **Active Detections:** `{len(active_dets)}` ({breakdown}) | Mean Confidence: `{avg_conf}`\n"
        f"- **Reconstructed Routes:** `{route_result['summary']['total_routes']}` "
        f"(`{route_result['summary']['missing_sections']}` gaps flagged)\n"
        f"- **Excavation Risk:** `{risk_result['overall_risk'] if risk_result else 'Not yet evaluated'}`\n\n"
        "Ask me specifically about **detected utilities**, **depth & calibration**, **scan quality**, "
        "**continuous routes & gaps**, **excavation risk**, or **simulated vs real model limitations**."
    )
