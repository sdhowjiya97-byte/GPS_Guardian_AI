"""
Cybersecurity SOC UI styling and HTML card components for GPS Guardian AI.

Implements a dark navy (#070B19), dark blue card (#0F172A), neon cyan (#00D4FF),
electric blue (#3B82F6), normal green (#22C55E), threat red (#EF4444), and
AI highlight purple (#A855F7) visual language for Streamlit.
"""

from __future__ import annotations

import html
import streamlit as st

THEME_COLORS = {
    "bg_primary": "#070B19",
    "bg_card": "#0F172A",
    "bg_card_elevated": "#131C31",
    "bg_sidebar": "#0A1022",
    "border": "#1E293B",
    "accent_cyan": "#00D4FF",
    "accent_blue": "#3B82F6",
    "status_normal": "#22C55E",
    "status_warning": "#F59E0B",
    "status_threat": "#EF4444",
    "ai_purple": "#A855F7",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
}


def inject_soc_css() -> None:
    """Inject responsive Security Operations Center (SOC) dark navy CSS."""
    st.html(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 18% 0%, rgba(0, 212, 255, 0.08) 0%, rgba(7, 11, 25, 1) 42%),
                        linear-gradient(180deg, #070B19 0%, #050814 100%);
            color: #F8FAFC;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0A1022 0%, #070B19 100%);
            border-right: 1px solid #1E293B;
        }

        .soc-header {
            background: linear-gradient(135deg, #0F172A 0%, #111C36 60%, #0D1B2A 100%);
            border: 1px solid rgba(0, 212, 255, 0.35);
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 0 24px rgba(0, 212, 255, 0.08);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }

        .soc-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            color: #F8FAFC;
            margin: 0;
        }

        .soc-title span {
            color: #00D4FF;
        }

        .soc-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.25rem 0 0 0;
        }

        .soc-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }

        .soc-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            border: 1px solid transparent;
        }

        .badge-cyan {
            background: rgba(0, 212, 255, 0.12);
            color: #00D4FF;
            border-color: rgba(0, 212, 255, 0.35);
        }

        .badge-blue {
            background: rgba(59, 130, 246, 0.14);
            color: #60A5FA;
            border-color: rgba(59, 130, 246, 0.35);
        }

        .badge-normal {
            background: rgba(34, 197, 94, 0.14);
            color: #4ADE80;
            border-color: rgba(34, 197, 94, 0.38);
        }

        .badge-warning {
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border-color: rgba(245, 158, 11, 0.40);
        }

        .badge-threat {
            background: rgba(239, 68, 68, 0.16);
            color: #F87171;
            border-color: rgba(239, 68, 68, 0.42);
        }

        .badge-ai {
            background: rgba(168, 85, 247, 0.16);
            color: #C084FC;
            border-color: rgba(168, 85, 247, 0.42);
        }

        .soc-kpi-card {
            background: #0F172A;
            border: 1px solid #1E293B;
            border-top: 3px solid #00D4FF;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            box-shadow: 0 6px 18px rgba(2, 6, 23, 0.45);
        }

        .soc-kpi-card.accent-blue { border-top-color: #3B82F6; }
        .soc-kpi-card.accent-green { border-top-color: #22C55E; }
        .soc-kpi-card.accent-red { border-top-color: #EF4444; }
        .soc-kpi-card.accent-purple { border-top-color: #A855F7; }

        .soc-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }

        .soc-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }

        .soc-kpi-caption {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 0.35rem;
        }

        .soc-section-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #F8FAFC;
            letter-spacing: 0.02em;
            margin-bottom: 0.15rem;
        }

        .soc-alert-item {
            background: #131C31;
            border-left: 3px solid #EF4444;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.5rem;
        }

        .soc-alert-item.medium {
            border-left-color: #F59E0B;
        }

        .soc-alert-item.info {
            border-left-color: #00D4FF;
        }

        .soc-alert-meta {
            font-size: 0.76rem;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }

        .soc-alert-body {
            font-size: 0.84rem;
            color: #E2E8F0;
        }

        .soc-placeholder {
            background: rgba(15, 23, 42, 0.75);
            border: 1px dashed rgba(0, 212, 255, 0.40);
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            color: #CBD5E1;
        }

        .soc-placeholder h4 {
            color: #00D4FF;
            margin: 0 0 0.4rem 0;
            font-size: 0.98rem;
        }

        .soc-placeholder p {
            margin: 0;
            font-size: 0.86rem;
            color: #94A3B8;
            line-height: 1.5;
        }

        .soc-sidebar-brand {
            padding: 0.5rem 0.2rem 0.75rem 0.2rem;
            border-bottom: 1px solid #1E293B;
            margin-bottom: 0.75rem;
        }

        .soc-sidebar-brand h3 {
            margin: 0;
            font-size: 1.1rem;
            color: #F8FAFC;
        }

        .soc-sidebar-brand h3 span {
            color: #00D4FF;
        }

        .soc-sidebar-brand p {
            margin: 0.2rem 0 0 0;
            font-size: 0.76rem;
            color: #94A3B8;
        }
        </style>
        """
    )


def badge_html(label: str, variant: str = "cyan") -> str:
    """Return an escaped HTML status badge span."""
    allowed = {"cyan", "blue", "normal", "warning", "threat", "ai"}
    style = variant if variant in allowed else "cyan"
    return f'<span class="soc-badge badge-{style}">{html.escape(label)}</span>'


def render_soc_header(
    title_prefix: str,
    title_accent: str,
    subtitle: str,
    badges: list[tuple[str, str]],
) -> None:
    """Render the top SOC dashboard header banner with branding and status badges."""
    badges_markup = "".join(badge_html(text, variant) for text, variant in badges)
    st.html(
        f"""
        <div class="soc-header">
            <div>
                <h1 class="soc-title">{html.escape(title_prefix)} <span>{html.escape(title_accent)}</span></h1>
                <p class="soc-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div class="soc-badge-row">{badges_markup}</div>
        </div>
        """
    )


def render_kpi_card(
    label: str,
    value: str,
    caption: str,
    accent: str = "cyan",
) -> None:
    """Render a dark-navy SOC KPI metric card with a colored top accent bar."""
    accent_class = f"accent-{accent}" if accent in {"blue", "green", "red", "purple"} else ""
    st.html(
        f"""
        <div class="soc-kpi-card {accent_class}">
            <div class="soc-kpi-label">{html.escape(label)}</div>
            <div class="soc-kpi-value">{html.escape(value)}</div>
            <div class="soc-kpi-caption">{html.escape(caption)}</div>
        </div>
        """
    )


def render_alert_item(meta: str, message: str, severity: str = "high") -> None:
    """Render a compact alert log card inside the SOC alert feed."""
    sev_class = "medium" if severity == "medium" else ("info" if severity == "info" else "")
    st.html(
        f"""
        <div class="soc-alert-item {sev_class}">
            <div class="soc-alert-meta">{html.escape(meta)}</div>
            <div class="soc-alert-body">{html.escape(message)}</div>
        </div>
        """
    )


def render_placeholder_card(heading: str, description: str) -> None:
    """Render a clearly marked placeholder panel for upcoming phase integrations."""
    st.html(
        f"""
        <div class="soc-placeholder">
            <h4>{html.escape(heading)}</h4>
            <p>{html.escape(description)}</p>
        </div>
        """
    )
