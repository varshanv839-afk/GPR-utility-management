"""Premium engineering SaaS UI shell, CSS theme, KPI cards, and top header components."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st


def inject_saas_theme() -> None:
    """Inject deep midnight navy + dark graphite SaaS styling and hide generic Streamlit chrome."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap');

            :root {
                --bg-midnight: #050C18;
                --bg-graphite: #0D1524;
                --bg-panel: #111C2E;
                --border-subtle: rgba(56, 189, 248, 0.16);
                --border-muted: #1B2A44;
                --cyan-electric: #00E5FF;
                --blue-electric: #3B82F6;
                --text-main: #E2E8F0;
                --text-dim: #94A3B8;
            }

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            }

            .stApp {
                background:
                    radial-gradient(900px 420px at 88% -8%, rgba(0, 229, 255, 0.09), transparent 60%),
                    radial-gradient(700px 380px at 12% 15%, rgba(59, 130, 246, 0.08), transparent 60%),
                    linear-gradient(180deg, #060E1C 0%, #040914 100%);
                color: var(--text-main);
            }

            /* Hide generic Streamlit header chrome while keeping sidebar toggle */
            #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
                display: none !important;
            }
            header[data-testid="stHeader"] {
                background: transparent !important;
                height: 2.2rem !important;
            }
            .block-container {
                padding-top: 1.15rem !important;
                padding-bottom: 2.5rem !important;
                max-width: 1460px !important;
            }

            /* Sidebar Shell */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #070F1E 0%, #050B16 100%);
                border-right: 1px solid var(--border-muted);
                box-shadow: 4px 0 24px rgba(0, 0, 0, 0.35);
            }
            section[data-testid="stSidebar"] .block-container {
                padding-top: 1rem !important;
            }

            /* Sidebar Navigation Buttons */
            section[data-testid="stSidebar"] div.stButton > button {
                justify-content: flex-start !important;
                text-align: left !important;
                border-radius: 8px !important;
                padding: 0.48rem 0.78rem !important;
                font-size: 0.86rem !important;
                font-weight: 500 !important;
                transition: all 0.18s ease !important;
                margin-bottom: 0.12rem !important;
            }
            section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
                background: transparent !important;
                border: 1px solid transparent !important;
                color: #94A3B8 !important;
            }
            section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
                background: rgba(17, 28, 46, 0.85) !important;
                border-color: rgba(56, 189, 248, 0.22) !important;
                color: #E2E8F0 !important;
                transform: translateX(2px);
            }
            section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
                background: linear-gradient(90deg, rgba(0, 229, 255, 0.16) 0%, rgba(59, 130, 246, 0.14) 100%) !important;
                border: 1px solid rgba(0, 229, 255, 0.45) !important;
                border-left: 3px solid #00E5FF !important;
                color: #F8FAFC !important;
                font-weight: 600 !important;
                box-shadow: 0 0 18px rgba(0, 229, 255, 0.10) !important;
            }

            /* Graphite Containers & Cards */
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background: linear-gradient(160deg, rgba(17, 28, 46, 0.88) 0%, rgba(11, 19, 34, 0.94) 100%);
                border: 1px solid var(--border-muted) !important;
                border-radius: 12px !important;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
            }

            /* Top Application Header */
            .saas-top-header {
                background: linear-gradient(135deg, rgba(13, 21, 36, 0.95) 0%, rgba(17, 28, 46, 0.92) 100%);
                border: 1px solid var(--border-muted);
                border-bottom: 1px solid rgba(0, 229, 255, 0.22);
                border-radius: 12px;
                padding: 0.9rem 1.25rem;
                margin-bottom: 1rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30);
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.8rem;
            }
            .saas-page-title {
                font-family: 'Space Grotesk', 'Inter', sans-serif;
                font-size: 1.32rem;
                font-weight: 700;
                color: #F8FAFC;
                letter-spacing: -0.01em;
                margin: 0;
            }
            .saas-page-desc {
                font-size: 0.84rem;
                color: #94A3B8;
                margin-top: 0.12rem;
            }
            .saas-status-cluster {
                display: flex;
                align-items: center;
                gap: 0.55rem;
                flex-wrap: wrap;
            }

            /* Status Pills & Badges */
            .pill {
                display: inline-flex;
                align-items: center;
                gap: 0.38rem;
                padding: 0.28rem 0.68rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                border: 1px solid transparent;
                white-space: nowrap;
            }
            .pill-dot {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                display: inline-block;
            }
            .pill-ok { background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(16, 185, 129, 0.45); }
            .pill-ok .pill-dot { background: #10B981; box-shadow: 0 0 8px #10B981; }
            .pill-cyan { background: rgba(0, 229, 255, 0.12); color: #38BDF8; border-color: rgba(0, 229, 255, 0.40); }
            .pill-cyan .pill-dot { background: #00E5FF; box-shadow: 0 0 8px #00E5FF; }
            .pill-warn { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border-color: rgba(245, 158, 11, 0.45); }
            .pill-warn .pill-dot { background: #F59E0B; box-shadow: 0 0 8px #F59E0B; }
            .pill-danger { background: rgba(239, 68, 68, 0.16); color: #F87171; border-color: rgba(239, 68, 68, 0.48); }
            .pill-danger .pill-dot { background: #EF4444; box-shadow: 0 0 8px #EF4444; }

            .user-chip {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                background: rgba(15, 23, 42, 0.9);
                border: 1px solid #1E3A5F;
                border-radius: 999px;
                padding: 0.24rem 0.7rem 0.24rem 0.3rem;
                font-size: 0.76rem;
                color: #E2E8F0;
            }
            .user-avatar {
                width: 24px;
                height: 24px;
                border-radius: 50%;
                background: linear-gradient(135deg, #00E5FF 0%, #3B82F6 100%);
                color: #050C18;
                font-weight: 700;
                font-size: 0.72rem;
                display: inline-flex;
                align-items: center;
                justify-content: center;
            }

            /* Overview Hero Banner */
            .hero-command {
                background:
                    radial-gradient(600px 220px at 95% 15%, rgba(0, 229, 255, 0.14), transparent 70%),
                    linear-gradient(135deg, #0C182B 0%, #102038 100%);
                border: 1px solid rgba(56, 189, 248, 0.24);
                border-radius: 14px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1rem;
                box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34);
            }
            .hero-kicker {
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.72rem;
                color: #00E5FF;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                margin-bottom: 0.28rem;
            }
            .hero-title {
                font-family: 'Space Grotesk', 'Inter', sans-serif;
                font-size: 1.78rem;
                font-weight: 700;
                color: #F8FAFC;
                margin: 0;
                line-height: 1.18;
            }
            .hero-subtitle {
                font-size: 0.92rem;
                color: #94A3B8;
                margin-top: 0.35rem;
                margin-bottom: 0;
            }

            /* KPI Cards */
            .kpi-card {
                background: linear-gradient(165deg, #111C2E 0%, #0B1424 100%);
                border: 1px solid #1B2A44;
                border-radius: 12px;
                padding: 0.95rem 1.05rem;
                position: relative;
                overflow: hidden;
                transition: transform 0.18s ease, border-color 0.18s ease;
                box-shadow: 0 8px 20px rgba(0, 0, 0, 0.24);
            }
            .kpi-card:hover {
                transform: translateY(-2px);
                border-color: rgba(0, 229, 255, 0.36);
            }
            .kpi-accent-bar {
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 2.5px;
            }
            .kpi-label {
                font-size: 0.75rem;
                color: #94A3B8;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                font-weight: 600;
            }
            .kpi-value {
                font-family: 'Space Grotesk', 'Inter', sans-serif;
                font-size: 1.55rem;
                font-weight: 700;
                color: #F8FAFC;
                margin: 0.25rem 0 0.15rem 0;
            }
            .kpi-sub {
                font-size: 0.76rem;
                color: #64748B;
                font-family: 'JetBrains Mono', monospace;
            }

            /* Empty State */
            .empty-state {
                background: rgba(13, 21, 36, 0.75);
                border: 1px dashed #243B5E;
                border-radius: 12px;
                padding: 2rem 1.25rem;
                text-align: center;
                color: #94A3B8;
            }
            .empty-state-title {
                font-family: 'Space Grotesk', sans-serif;
                font-size: 1.05rem;
                color: #E2E8F0;
                font-weight: 600;
                margin-bottom: 0.35rem;
            }

            /* Tabs & Tables */
            button[data-baseweb="tab"] {
                font-weight: 600 !important;
                font-size: 0.86rem !important;
            }
            div[data-testid="stDataFrame"] {
                border: 1px solid #1B2A44;
                border-radius: 10px;
                overflow: hidden;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_branding() -> None:
    """Render futuristic SUBSURFACE AI SVG emblem and branding in the sidebar."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:0.72rem; padding:0.25rem 0.2rem 0.85rem 0.2rem; border-bottom:1px solid #1B2A44; margin-bottom:0.75rem;">
            <svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect x="1.5" y="1.5" width="37" height="37" rx="9" fill="#0D192E" stroke="#00E5FF" stroke-opacity="0.55" stroke-width="1.5"/>
                <path d="M8 14C13 9 27 9 32 14" stroke="#3B82F6" stroke-width="2" stroke-linecap="round"/>
                <path d="M11 20C15 15.5 25 15.5 29 20" stroke="#00E5FF" stroke-width="2.2" stroke-linecap="round"/>
                <path d="M14.5 26C17.5 22.5 22.5 22.5 25.5 26" stroke="#10B981" stroke-width="2" stroke-linecap="round"/>
                <circle cx="20" cy="29.5" r="2.2" fill="#00E5FF"/>
            </svg>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.05rem; color:#F8FAFC; letter-spacing:0.03em; line-height:1.1;">
                    SUBSURFACE <span style="color:#00E5FF;">AI</span>
                </div>
                <div style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#64748B; letter-spacing:0.06em;">
                    GPR UTILITY TWIN v1.0
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_header(
    page_title: str,
    page_desc: str,
    project_name: str,
    model_ready: bool,
    model_label: str,
    cv_active: bool,
    notifications: List[Dict[str, str]],
) -> None:
    """Render top application header with page title, system/model pills, notification popover, and profile."""
    sys_pill = (
        '<span class="pill pill-ok"><span class="pill-dot"></span>SYSTEM OPERATIONAL</span>'
        if cv_active
        else '<span class="pill pill-warn"><span class="pill-dot"></span>CORE MODE (OPENCV PENDING)</span>'
    )
    mod_pill = (
        f'<span class="pill pill-cyan"><span class="pill-dot"></span>YOLO11: {model_label[:20]}</span>'
        if model_ready
        else '<span class="pill pill-warn"><span class="pill-dot"></span>MODEL SETUP REQUIRED</span>'
    )

    col_hdr, col_notif = st.columns([5.2, 1.0])
    with col_hdr:
        st.markdown(
            f"""
            <div class="saas-top-header">
                <div>
                    <h1 class="saas-page-title">{page_title}</h1>
                    <div class="saas-page-desc">{page_desc}</div>
                </div>
                <div class="saas-status-cluster">
                    {sys_pill}
                    {mod_pill}
                    <span class="user-chip">
                        <span class="user-avatar">SE</span>
                        <span>Subsurface Eng · {project_name[:18]}</span>
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_notif:
        n_cnt = len(notifications)
        btn_lbl = f"🔔 Alerts ({n_cnt})" if n_cnt else "🔔 Clear"
        with st.popover(btn_lbl, use_container_width=True):
            st.markdown("**Live System Alerts**")
            if not notifications:
                st.caption("All checks clear for the active survey.")
            else:
                for item in notifications:
                    lvl = item.get("level", "info")
                    if lvl == "danger":
                        st.error(item["text"])
                    elif lvl == "warn":
                        st.warning(item["text"])
                    else:
                        st.info(item["text"])


def render_kpi_card(label: str, value: str | int, subtext: str, accent_hex: str = "#00E5FF") -> None:
    """Render a dark-graphite KPI card with a subtle top accent bar."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background:linear-gradient(90deg, {accent_hex}, transparent);"></div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, icon: str = "📡") -> None:
    """Render an engineering empty state without fabricating data."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div style="font-size:1.75rem; margin-bottom:0.35rem;">{icon}</div>
            <div class="empty-state-title">{title}</div>
            <div style="font-size:0.86rem; max-width:520px; margin:0 auto;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_panel_heading(title: str, subtitle: Optional[str] = None) -> None:
    """Render a crisp panel heading inside graphite containers."""
    sub_html = f'<div style="font-size:0.80rem; color:#94A3B8; margin-top:0.12rem;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div style="margin-bottom:0.65rem;">
            <div style="font-family:'Space Grotesk',sans-serif; font-size:1.02rem; font-weight:600; color:#F8FAFC;">
                {title}
            </div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
