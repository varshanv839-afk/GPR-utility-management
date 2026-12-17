"""Feature G: Downloadable Engineering PDF Report Generator using fpdf2 + Matplotlib."""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from subsurface.config import REPORTS_DIR, UTILITY_METADATA
from subsurface.detector import render_detections_overlay
from subsurface.preprocessing import load_image_rgb
from subsurface.risk_planner import DECISION_SUPPORT_DISCLAIMER


def _safe_text(text: str) -> str:
    """Sanitize text for standard PDF Latin-1 core fonts."""
    return (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("±", "+/-")
        .replace("ε", "eps")
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def _save_2d_map_figure(
    out_path: Path,
    detections: List[Dict[str, Any]],
    route_result: Optional[Dict[str, Any]],
    risk_result: Optional[Dict[str, Any]],
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    fig.patch.set_facecolor("#0B172A")
    ax.set_facecolor("#071120")

    if route_result:
        for rt in route_result.get("routes", []):
            c = str(UTILITY_METADATA.get(rt["utility_class"], {}).get("color", "#38BDF8"))
            for seg in rt.get("segments", []):
                x1, y1, _ = seg["from_pos"]
                x2, y2, _ = seg["to_pos"]
                ls = "--" if seg["status"] == "uncertain" else "-"
                ax.plot([x1, x2], [y1, y2], linestyle=ls, color=c, linewidth=2.0)

    for cls_name, meta in UTILITY_METADATA.items():
        pts = [d for d in detections if d["utility_class"] == cls_name and d.get("verification_status") != "rejected"]
        if pts:
            ax.scatter(
                [d["horizontal_pos_m"] for d in pts],
                [d.get("survey_y_m", 0.0) for d in pts],
                color=str(meta["color"]),
                label=str(meta["label"]),
                s=45,
                edgecolors="white",
                linewidths=0.7,
            )

    if risk_result:
        ez = risk_result["excavation_zone"]
        rect_x = [ez["x_min_m"], ez["x_max_m"], ez["x_max_m"], ez["x_min_m"], ez["x_min_m"]]
        rect_y = [ez["y_min_m"], ez["y_min_m"], ez["y_max_m"], ez["y_max_m"], ez["y_min_m"]]
        ax.plot(rect_x, rect_y, color="#EF4444", linewidth=2.0, label="Excavation Zone")

    ax.set_title("2D Underground Utility Plan Map", color="#E2E8F0", fontsize=11)
    ax.set_xlabel("Horizontal Distance X (m)", color="#94A3B8", fontsize=9)
    ax.set_ylabel("Survey Line Y (m)", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#94A3B8")
    ax.grid(color="#1E3A5F", linestyle=":", linewidth=0.6)
    ax.legend(facecolor="#0F1E36", edgecolor="#1E3A5F", labelcolor="#E2E8F0", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_eval_figure(out_path: Path, evaluations: List[Dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.0), dpi=150)
    fig.patch.set_facecolor("#0B172A")
    ax.set_facecolor("#071120")

    labels = ["Precision", "Recall", "F1-Score", "mAP@50"]
    keys = ["precision_score", "recall_score", "f1_score", "map50"]
    x = np.arange(len(labels))
    width = 0.34

    sim = next((e for e in evaluations if e["dataset_type"] == "simulated"), None)
    real = next((e for e in evaluations if e["dataset_type"] == "real"), None)

    if sim:
        ax.bar(x - width / 2, [float(sim[k]) for k in keys], width, label="Simulated GPR", color="#38BDF8")
    if real:
        ax.bar(x + width / 2, [float(real[k]) for k in keys], width, label="Real GPR", color="#10B981")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E2E8F0")
    ax.set_ylim(0, 1.08)
    ax.set_title("Simulated vs Real GPR Evaluation Metrics", color="#E2E8F0", fontsize=11)
    ax.tick_params(colors="#94A3B8")
    ax.grid(axis="y", color="#1E3A5F", linestyle=":", linewidth=0.6)
    ax.legend(facecolor="#0F1E36", edgecolor="#1E3A5F", labelcolor="#E2E8F0", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_engineering_pdf_report(
    project: Dict[str, Any],
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Dict[str, Any],
    risk_result: Optional[Dict[str, Any]],
    evaluations: List[Dict[str, Any]],
    near_miss_events: Optional[List[Dict[str, Any]]] = None,
    output_filename: Optional[str] = None,
) -> Path:
    """Build and save a multi-section PDF engineering report (fpdf2 primary, Matplotlib PdfPages fallback)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = REPORTS_DIR / (output_filename or f"subsurface_report_{ts}.pdf")

    try:
        from fpdf import FPDF
    except ImportError:
        return _generate_matplotlib_pdf_fallback(
            out_path=out_path,
            ts=ts,
            project=project,
            scans=scans,
            detections=detections,
            route_result=route_result,
            risk_result=risk_result,
            evaluations=evaluations,
            near_miss_events=near_miss_events or [],
        )

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)

    # Cover / Executive Summary Page
    pdf.add_page()
    pdf.set_fill_color(11, 23, 42)
    pdf.rect(0, 0, 210, 38, style="F")
    pdf.set_text_color(56, 189, 248)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(12, 10)
    pdf.cell(0, 8, "SUBSURFACE AI - ENGINEERING INSPECTION REPORT")
    pdf.set_text_color(226, 232, 240)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(12, 20)
    pdf.cell(0, 6, _safe_text(f"Project: {project.get('name', 'Subsurface Survey')} | Generated: {ts} UTC"))

    pdf.set_xy(12, 46)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Executive Survey Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    active_dets = [d for d in detections if d.get("verification_status") != "rejected"]
    calibrated_count = sum(1 for d in active_dets if d.get("is_calibrated"))
    summary_lines = [
        f"Total GPR Scans Analyzed: {len(scans)}",
        f"Active Utility Detections: {len(active_dets)} ({calibrated_count} calibrated, {len(active_dets) - calibrated_count} uncalibrated)",
        f"Reconstructed Utility Routes: {route_result['summary']['total_routes']} | Missing Gaps Flagged: {route_result['summary']['missing_sections']}",
        f"Latest Excavation Risk Status: {risk_result['overall_risk'] if risk_result else 'Not yet assessed'}",
    ]
    for line in summary_lines:
        pdf.cell(0, 6, _safe_text(f"  - {line}"), new_x="LMARGIN", new_y="NEXT")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 2D Map Figure
        map_img = tmp / "map_2d.png"
        _save_2d_map_figure(map_img, active_dets, route_result, risk_result)
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "2. Underground Utility Map & Route Reconstruction", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(map_img), w=182)

        # Detections & Depth Table
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "3. Utility Detections & Calibrated Depth Estimates", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "B", 8)
        headers = ["ID", "Scan", "Utility Type", "Conf", "X (m)", "Depth (m)", "Calibrated", "Status"]
        widths = [10, 42, 34, 14, 18, 24, 22, 22]
        for h, w in zip(headers, widths):
            pdf.cell(w, 6, h, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for d in active_dets[:30]:
            row = [
                str(d["id"]),
                str(d.get("scan_name", d["scan_id"]))[:22],
                str(d["utility_class"])[:18],
                f"{d['confidence']:.2f}",
                f"{d['horizontal_pos_m']:.2f}",
                f"{d['estimated_depth_m']:.2f}+/-{d.get('depth_uncertainty_m', 0):.2f}",
                "Yes" if d.get("is_calibrated") else "NO (Uncal)",
                str(d.get("verification_status", "pending")),
            ]
            for val, w in zip(row, widths):
                pdf.cell(w, 6, _safe_text(val), border=1)
            pdf.ln()

        # Per-Scan Original vs Processed + Detection Overlay
        if scans:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(0, 8, "4. GPR Scan Imagery (Original, Preprocessed & Detections)", new_x="LMARGIN", new_y="NEXT")
            for idx, sc in enumerate(scans[:4]):
                orig_p = Path(sc["original_path"])
                if not orig_p.exists():
                    continue
                orig_rgb = load_image_rgb(orig_p)
                proc_p = Path(sc["processed_path"]) if sc.get("processed_path") else None
                proc_rgb = load_image_rgb(proc_p) if (proc_p and proc_p.exists()) else orig_rgb
                sc_dets = [d for d in active_dets if d["scan_id"] == sc["id"]]
                det_rgb = render_detections_overlay(proc_rgb, sc_dets)

                orig_save = tmp / f"orig_{idx}.png"
                det_save = tmp / f"det_{idx}.png"
                Image.fromarray(orig_rgb).save(orig_save)
                Image.fromarray(det_rgb).save(det_save)

                pdf.set_font("Helvetica", "B", 10)
                q_str = f"Quality: {sc.get('quality_score', 'N/A')} ({sc.get('quality_grade', 'N/A')})"
                cal_str = "Calibrated" if sc.get("is_calibrated") else "UNCALIBRATED"
                pdf.cell(0, 6, _safe_text(f"Scan: {sc['scan_name']} | {q_str} | {cal_str}"), new_x="LMARGIN", new_y="NEXT")
                y_cur = pdf.get_y()
                pdf.image(str(orig_save), x=12, y=y_cur, w=88)
                pdf.image(str(det_save), x=106, y=y_cur, w=88)
                pdf.set_y(y_cur + 68)
                if pdf.get_y() > 235 and idx < min(len(scans), 4) - 1:
                    pdf.add_page()

        # Excavation Risk Assessment
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "5. Smart Excavation Risk Assessment", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        if risk_result:
            ez = risk_result["excavation_zone"]
            pdf.cell(
                0,
                6,
                _safe_text(
                    f"Proposed Zone: X=[{ez['x_min_m']:.2f}, {ez['x_max_m']:.2f}] m, "
                    f"Y=[{ez['y_min_m']:.2f}, {ez['y_max_m']:.2f}] m, Depth={ez['depth_m']:.2f} m | "
                    f"OVERALL RISK: {risk_result['overall_risk']}"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(2)
            for c in risk_result["conflicts"][:12]:
                pdf.multi_cell(
                    0,
                    5,
                    _safe_text(
                        f"- [{c['risk_level']}] {c['utility_label']} (#{c['detection_id']}) at "
                        f"X={c['pos_x_m']:.2f}m, Depth={c['depth_m']:.2f}m | Clear={c['effective_clearance_m']:.2f}m | "
                        f"{'; '.join(c['rule_triggers'])}"
                    ),
                )
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, "Safety Recommendations:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9)
            for rec in risk_result["recommendations"]:
                pdf.multi_cell(0, 5, _safe_text(f"  * {rec}"))
        else:
            pdf.cell(0, 6, "No excavation zone has been evaluated for this project yet.", new_x="LMARGIN", new_y="NEXT")

        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(185, 28, 28)
        pdf.multi_cell(0, 4.5, _safe_text(f"IMPORTANT DISCLAIMER: {DECISION_SUPPORT_DISCLAIMER}"))
        pdf.set_text_color(15, 23, 42)

        # Model Evaluation Results
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "6. Simulated vs Real GPR Model Evaluation", new_x="LMARGIN", new_y="NEXT")
        if evaluations:
            eval_img = tmp / "eval.png"
            _save_eval_figure(eval_img, evaluations)
            pdf.image(str(eval_img), w=170)
            pdf.set_font("Helvetica", "", 8.5)
            for ev in evaluations[:6]:
                pdf.multi_cell(
                    0,
                    5,
                    _safe_text(
                        f"- {ev['model_name']} ({ev['dataset_type'].upper()}: {ev['dataset_name']}) -> "
                        f"P={ev['precision_score']:.3f}, R={ev['recall_score']:.3f}, "
                        f"F1={ev['f1_score']:.3f}, mAP50={ev['map50']:.3f}"
                    ),
                )
        else:
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(0, 6, "No model validation runs recorded yet.", new_x="LMARGIN", new_y="NEXT")

        # Near-Miss & STOP Events
        if near_miss_events:
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 13)
            pdf.cell(0, 8, "7. STOP Alert & Near-Miss Event Log", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 8.5)
            for nm in near_miss_events[:12]:
                pdf.multi_cell(
                    0,
                    5,
                    _safe_text(
                        f"- [{nm['severity']}] {nm['utility_class']} | Clear={nm['estimated_clearance_m']:.2f}m "
                        f"(Thr={nm['stop_threshold_m']:.2f}m) | Buzzer={nm['buzzer_channel']} | {nm['created_at']}"
                    ),
                )

    pdf.output(str(out_path))
    return out_path


def _generate_matplotlib_pdf_fallback(
    out_path: Path,
    ts: str,
    project: Dict[str, Any],
    scans: List[Dict[str, Any]],
    detections: List[Dict[str, Any]],
    route_result: Dict[str, Any],
    risk_result: Optional[Dict[str, Any]],
    evaluations: List[Dict[str, Any]],
    near_miss_events: List[Dict[str, Any]],
) -> Path:
    """Zero-dependency Matplotlib PdfPages engineering report fallback when fpdf2 is absent."""
    from matplotlib.backends.backend_pdf import PdfPages

    active_dets = [d for d in detections if d.get("verification_status") != "rejected"]
    calibrated_count = sum(1 for d in active_dets if d.get("is_calibrated"))

    with PdfPages(out_path) as pdf:
        # Page 1: Executive Summary + 2D Map
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")
        ax_txt = fig.add_axes([0.07, 0.54, 0.86, 0.40])
        ax_txt.axis("off")

        lines = [
            f"Project: {project.get('name', 'Subsurface Survey')} | Generated: {ts} UTC",
            f"Total GPR Scans: {len(scans)} | Active Utilities: {len(active_dets)} ({calibrated_count} calibrated)",
            f"Reconstructed Routes: {route_result['summary']['total_routes']} | Missing Gaps: {route_result['summary']['missing_sections']}",
            f"Latest Excavation Risk: {risk_result['overall_risk'] if risk_result else 'Not yet assessed'}",
            f"Logged STOP / Near-Miss Events: {len(near_miss_events)}",
            "",
            "Active Detections & Depth Summary:",
        ]
        for d in active_dets[:12]:
            cal_s = "Calibrated" if d.get("is_calibrated") else "UNCALIBRATED"
            lines.append(
                f"  #{d['id']} {d['utility_class']} | X={d['horizontal_pos_m']:.2f}m | "
                f"Depth={d['estimated_depth_m']:.2f}+/-{d.get('depth_uncertainty_m', 0):.2f}m ({cal_s}) | Conf={d['confidence']:.2f}"
            )
        lines.append("")
        lines.append(f"DISCLAIMER: {DECISION_SUPPORT_DISCLAIMER}")

        ax_txt.text(0.0, 0.98, "SUBSURFACE AI - ENGINEERING INSPECTION REPORT", fontsize=14, fontweight="bold", color="#0B172A", va="top")
        ax_txt.text(0.0, 0.89, "\n".join(lines), fontsize=8.5, color="#1E293B", va="top", family="monospace")

        ax_map = fig.add_axes([0.10, 0.08, 0.82, 0.40])
        ax_map.set_facecolor("#071120")
        for cls_name, meta in UTILITY_METADATA.items():
            pts = [d for d in active_dets if d["utility_class"] == cls_name]
            if pts:
                ax_map.scatter(
                    [d["horizontal_pos_m"] for d in pts],
                    [d.get("survey_y_m", 0.0) for d in pts],
                    color=str(meta["color"]),
                    label=str(meta["label"]),
                    s=45,
                )
        ax_map.set_title("2D Underground Utility Plan Map", fontsize=10, color="#0B172A")
        ax_map.set_xlabel("Horizontal Distance X (m)")
        ax_map.set_ylabel("Survey Line Y (m)")
        ax_map.grid(color="#334155", linestyle=":", linewidth=0.5)
        if active_dets:
            ax_map.legend(fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Scan Imagery & Risk / Evaluations
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig2.patch.set_facecolor("#FFFFFF")
        if scans and Path(scans[0]["original_path"]).exists():
            sc = scans[0]
            orig_rgb = load_image_rgb(sc["original_path"])
            sc_dets = [d for d in active_dets if d["scan_id"] == sc["id"]]
            det_rgb = render_detections_overlay(orig_rgb, sc_dets)
            ax1 = fig2.add_axes([0.07, 0.56, 0.41, 0.34])
            ax1.imshow(orig_rgb)
            ax1.set_title(f"Original: {sc['scan_name']}", fontsize=9)
            ax1.axis("off")
            ax2 = fig2.add_axes([0.52, 0.56, 0.41, 0.34])
            ax2.imshow(det_rgb)
            ax2.set_title("Detection Overlay", fontsize=9)
            ax2.axis("off")

        ax_bot = fig2.add_axes([0.07, 0.08, 0.86, 0.42])
        ax_bot.axis("off")
        bot_lines = ["Model Evaluation & Near-Miss Log:"]
        for ev in evaluations[:6]:
            bot_lines.append(
                f"  - {ev['model_name']} ({ev['dataset_type'].upper()}): P={ev['precision_score']:.3f}, R={ev['recall_score']:.3f}, F1={ev['f1_score']:.3f}, mAP50={ev['map50']:.3f}"
            )
        for nm in near_miss_events[:8]:
            bot_lines.append(
                f"  - [{nm['severity']}] {nm['utility_class']} | Clear={nm['estimated_clearance_m']:.2f}m | {nm['created_at']}"
            )
        ax_bot.text(0.0, 0.96, "\n".join(bot_lines), fontsize=8.5, color="#1E293B", va="top", family="monospace")
        pdf.savefig(fig2)
        plt.close(fig2)

    return out_path
