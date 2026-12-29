"""
Reusable dark-navy Plotly chart builders for GPS Guardian AI.

All charts share a cohesive SOC dark theme (#0F172A card surface, #1E293B grid,
neon cyan #00D4FF, electric blue #3B82F6, AI purple #A855F7, normal green
#22C55E, and threat red #EF4444).
"""

from __future__ import annotations

import html

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.ui_styles import THEME_COLORS

RISK_COLOR_MAP = {
    "LOW": THEME_COLORS["status_normal"],
    "MEDIUM": THEME_COLORS["status_warning"],
    "HIGH": THEME_COLORS["status_threat"],
    "UNSCORED": THEME_COLORS["text_secondary"],
}


def _apply_soc_layout(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    """Apply consistent dark navy cybersecurity styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=THEME_COLORS["text_primary"], size=14)),
        paper_bgcolor=THEME_COLORS["bg_card"],
        plot_bgcolor=THEME_COLORS["bg_primary"],
        font=dict(color=THEME_COLORS["text_secondary"], size=12),
        height=height,
        margin=dict(l=48, r=20, t=44, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=THEME_COLORS["text_primary"], size=11),
        ),
        xaxis=dict(
            gridcolor=THEME_COLORS["border"],
            zerolinecolor=THEME_COLORS["border"],
        ),
        yaxis=dict(
            gridcolor=THEME_COLORS["border"],
            zerolinecolor=THEME_COLORS["border"],
        ),
        hovermode="x unified",
    )
    return fig


def create_trajectory_preview_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create a 2D GPS coordinate preview plot colored by combined risk level.

    Serves as a lightweight spatial overview chart alongside the Folium map
    placeholder until the full interactive Folium map is added.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["longitude"],
            y=df["latitude"],
            mode="lines",
            name="Path",
            line=dict(color=THEME_COLORS["accent_blue"], width=1.5),
            hoverinfo="skip",
        )
    )

    for level in ("LOW", "MEDIUM", "HIGH", "UNSCORED"):
        subset = df[df["risk_level"] == level] if "risk_level" in df.columns else pd.DataFrame()
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["longitude"],
                y=subset["latitude"],
                mode="markers",
                name=level,
                marker=dict(
                    color=RISK_COLOR_MAP[level],
                    size=8 if level == "HIGH" else 6,
                    line=dict(width=1, color=THEME_COLORS["bg_primary"]),
                ),
                customdata=subset["timestamp"] if "timestamp" in subset.columns else None,
                hovertemplate="Lon: %{x:.5f}<br>Lat: %{y:.5f}<extra>" + level + "</extra>",
            )
        )

    _apply_soc_layout(fig, "GPS Coordinate Trajectory Preview (Simulated)", height=310)
    fig.update_layout(
        hovermode="closest",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
    )
    return fig


def create_speed_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Compare reported GPS speed against calculated Haversine speed over time."""
    x_axis = df["timestamp"] if "timestamp" in df.columns else df.index
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["speed"],
            mode="lines",
            name="Reported Speed (m/s)",
            line=dict(color=THEME_COLORS["accent_blue"], width=2),
        )
    )

    if "calculated_speed_mps" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["calculated_speed_mps"],
                mode="lines",
                name="Calculated Speed (m/s)",
                line=dict(color=THEME_COLORS["accent_cyan"], width=2, dash="dot"),
            )
        )

    if "risk_level" in df.columns:
        flagged = df[df["risk_level"].isin(["MEDIUM", "HIGH"])]
        if not flagged.empty:
            fig.add_trace(
                go.Scatter(
                    x=flagged["timestamp"] if "timestamp" in flagged.columns else flagged.index,
                    y=flagged["calculated_speed_mps"]
                    if "calculated_speed_mps" in flagged.columns
                    else flagged["speed"],
                    mode="markers",
                    name="Flagged Point",
                    marker=dict(color=THEME_COLORS["status_threat"], size=7, symbol="x"),
                )
            )

    _apply_soc_layout(fig, "GPS Movement: Reported vs. Calculated Speed", height=320)
    fig.update_layout(yaxis_title="Speed (m/s)")
    return fig


def create_detection_scores_chart(df: pd.DataFrame) -> go.Figure:
    """
    Plot Rule-Based Risk Score vs. Isolation Forest Anomaly Score over time.

    Scores are 0–100 anomaly/severity indicators, not detection accuracy.
    """
    x_axis = df["timestamp"] if "timestamp" in df.columns else df.index
    fig = go.Figure()

    if "rule_risk_score" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["rule_risk_score"],
                mode="lines",
                name="Rule Risk Score (0–100)",
                line=dict(color=THEME_COLORS["accent_cyan"], width=2),
            )
        )

    if "ml_anomaly_score" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["ml_anomaly_score"],
                mode="lines",
                name="Isolation Forest Anomaly Score (0–100)",
                line=dict(color=THEME_COLORS["ai_purple"], width=2),
            )
        )

    fig.add_hline(
        y=50.0,
        line_dash="dash",
        line_color=THEME_COLORS["status_warning"],
        annotation_text="ML Anomaly Boundary (50)",
        annotation_font_color=THEME_COLORS["status_warning"],
    )

    _apply_soc_layout(
        fig,
        "Detection Signals: Rule Risk vs. Isolation Forest Anomaly Score",
        height=320,
    )
    fig.update_layout(yaxis_title="Severity / Anomaly Score (0–100)", yaxis_range=[-2, 105])
    return fig


def create_sensor_analytics_chart(df: pd.DataFrame) -> go.Figure:
    """Plot GPS-vs-IMU sensor mismatch signals (yaw rate & accelerations)."""
    x_axis = df["timestamp"] if "timestamp" in df.columns else df.index
    fig = go.Figure()

    if "yaw_rate_mismatch_dps" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["yaw_rate_mismatch_dps"],
                mode="lines",
                name="Yaw Rate Mismatch (deg/s)",
                line=dict(color=THEME_COLORS["ai_purple"], width=2),
            )
        )

    if "lateral_accel_mismatch_mps2" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["lateral_accel_mismatch_mps2"],
                mode="lines",
                name="Lateral Accel Mismatch (m/s²)",
                line=dict(color=THEME_COLORS["accent_cyan"], width=2),
            )
        )

    if "accel_x_mismatch_mps2" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=df["accel_x_mismatch_mps2"],
                mode="lines",
                name="Longitudinal Accel Mismatch (m/s²)",
                line=dict(color=THEME_COLORS["accent_blue"], width=1.8),
            )
        )

    _apply_soc_layout(fig, "Inertial Sensor (IMU) vs. GPS Consistency", height=320)
    fig.update_layout(yaxis_title="Discrepancy Magnitude")
    return fig


def create_risk_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Create a dark SOC donut chart showing counts per combined risk level."""
    order = ["LOW", "MEDIUM", "HIGH", "UNSCORED"]
    counts = (
        df["risk_level"].value_counts().reindex(order, fill_value=0)
        if "risk_level" in df.columns
        else pd.Series([0, 0, 0, 0], index=order)
    )
    labels = [lvl for lvl, cnt in counts.items() if cnt > 0]
    values = [int(counts[lvl]) for lvl in labels]
    colors = [RISK_COLOR_MAP[lvl] for lvl in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color=THEME_COLORS["bg_primary"], width=2)),
                textinfo="label+percent",
                textfont=dict(color=THEME_COLORS["text_primary"]),
            )
        ]
    )
    _apply_soc_layout(fig, "Risk Level Breakdown (Alert Severity)", height=320)
    fig.update_layout(hovermode="closest")
    return fig


def create_baseline_vs_attack_trajectory_chart(
    baseline_df: pd.DataFrame,
    attack_df: pd.DataFrame,
    scenario_label: str,
) -> go.Figure:
    """
    Compare a normal baseline trajectory against a simulated attack trajectory.

    Plots the normal baseline path (dashed green) alongside the simulated
    scenario path (electric blue line + risk-colored markers).
    """
    fig = go.Figure()

    if baseline_df is not None and not baseline_df.empty:
        fig.add_trace(
            go.Scatter(
                x=baseline_df["longitude"],
                y=baseline_df["latitude"],
                mode="lines",
                name="Normal Baseline (Same Seed)",
                line=dict(color=THEME_COLORS["status_normal"], width=2.5, dash="dash"),
                hovertemplate="Baseline Lon: %{x:.5f}<br>Baseline Lat: %{y:.5f}<extra>Baseline</extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=attack_df["longitude"],
            y=attack_df["latitude"],
            mode="lines",
            name=f"{scenario_label} Path",
            line=dict(color=THEME_COLORS["accent_blue"], width=1.8),
            hoverinfo="skip",
        )
    )

    for level in ("LOW", "MEDIUM", "HIGH", "UNSCORED"):
        subset = (
            attack_df[attack_df["risk_level"] == level]
            if "risk_level" in attack_df.columns
            else pd.DataFrame()
        )
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["longitude"],
                y=subset["latitude"],
                mode="markers",
                name=f"Risk: {level}",
                marker=dict(
                    color=RISK_COLOR_MAP[level],
                    size=8 if level == "HIGH" else 6,
                    line=dict(width=1, color=THEME_COLORS["bg_primary"]),
                ),
                hovertemplate="Lon: %{x:.5f}<br>Lat: %{y:.5f}<extra>" + level + "</extra>",
            )
        )

    _apply_soc_layout(
        fig,
        f"Baseline vs. Simulated {scenario_label} Trajectory (SIMULATED)",
        height=380,
    )
    fig.update_layout(
        hovermode="closest",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
    )
    return fig


def create_tactical_gps_map(
    df: pd.DataFrame,
    data_label: str = "SIMULATED",
    baseline_df: pd.DataFrame | None = None,
) -> folium.Map:
    """
    Build an interactive dark-themed Folium tactical GPS map.

    Includes:
    - Dark map tiles (CartoDB dark_matter)
    - Automatic map centering & bounds fitting
    - Connected GPS trajectory PolyLine
    - Color-coded CircleMarkers for LOW / MEDIUM / HIGH / UNSCORED points
    - Highlighted current vehicle location marker at the latest point
    - Rich HTML popups (timestamp, lat, lon, speed, risk level) and dark SOC legend
    """
    if df is None or df.empty:
        raise ValueError("Cannot build GPS map from an empty DataFrame.")
    if "latitude" not in df.columns or "longitude" not in df.columns:
        raise ValueError("DataFrame must include 'latitude' and 'longitude' columns for mapping.")

    lat_series = pd.to_numeric(df["latitude"], errors="coerce")
    lon_series = pd.to_numeric(df["longitude"], errors="coerce")
    valid_mask = np.isfinite(lat_series) & np.isfinite(lon_series)
    valid_df = df.loc[valid_mask].copy()

    if valid_df.empty:
        raise ValueError("No valid finite latitude/longitude coordinates available to plot.")

    valid_df["latitude"] = lat_series.loc[valid_mask].astype(float)
    valid_df["longitude"] = lon_series.loc[valid_mask].astype(float)

    center_lat = float(valid_df["latitude"].mean())
    center_lon = float(valid_df["longitude"].mean())

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        control_scale=True,
    )

    coords = list(zip(valid_df["latitude"], valid_df["longitude"]))
    all_lats = valid_df["latitude"].tolist()
    all_lons = valid_df["longitude"].tolist()

    has_baseline = (
        baseline_df is not None
        and not baseline_df.empty
        and "latitude" in baseline_df.columns
        and "longitude" in baseline_df.columns
    )
    if has_baseline:
        base_lat = pd.to_numeric(baseline_df["latitude"], errors="coerce")
        base_lon = pd.to_numeric(baseline_df["longitude"], errors="coerce")
        base_valid = baseline_df.loc[np.isfinite(base_lat) & np.isfinite(base_lon)]
        if len(base_valid) > 1:
            base_coords = list(
                zip(base_lat.loc[base_valid.index].astype(float), base_lon.loc[base_valid.index].astype(float))
            )
            folium.PolyLine(
                locations=base_coords,
                color=THEME_COLORS["status_normal"],
                weight=3.0,
                opacity=0.80,
                dash_array="6, 6",
                tooltip="Normal Baseline Trajectory (Same Seed)",
            ).add_to(fmap)
            all_lats.extend(base_lat.loc[base_valid.index].astype(float).tolist())
            all_lons.extend(base_lon.loc[base_valid.index].astype(float).tolist())

    if len(coords) > 1:
        folium.PolyLine(
            locations=coords,
            color=THEME_COLORS["accent_blue"],
            weight=3.5,
            opacity=0.85,
            tooltip=f"GPS Trajectory ({html.escape(data_label)})",
        ).add_to(fmap)

        min_lat, max_lat = float(min(all_lats)), float(max(all_lats))
        min_lon, max_lon = float(min(all_lons)), float(max(all_lons))
        if (max_lat - min_lat) > 1e-6 or (max_lon - min_lon) > 1e-6:
            fmap.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(25, 25))

    for _, row in valid_df.iterrows():
        risk = str(row["risk_level"]) if "risk_level" in valid_df.columns else "UNSCORED"
        color = RISK_COLOR_MAP.get(risk, THEME_COLORS["text_secondary"])
        radius = 7.0 if risk == "HIGH" else (5.5 if risk == "MEDIUM" else 4.5)

        ts_text = html.escape(str(row["timestamp"])) if "timestamp" in valid_df.columns else "N/A"
        speed_val = (
            f"{float(row['speed']):.2f} m/s"
            if "speed" in valid_df.columns and pd.notna(row["speed"])
            else "N/A"
        )
        reason_text = (
            html.escape(str(row["combined_reasons"]))
            if "combined_reasons" in valid_df.columns and pd.notna(row["combined_reasons"])
            else "Telemetry point"
        )

        popup_html = (
            '<div style="background:#0F172A;color:#F8FAFC;padding:8px 10px;'
            'border:1px solid #1E293B;border-radius:8px;font-family:sans-serif;'
            'font-size:12px;min-width:210px;">'
            f'<div style="color:#00D4FF;font-weight:700;margin-bottom:4px;">{html.escape(data_label)}</div>'
            f'<div><b>Timestamp:</b> {ts_text}</div>'
            f'<div><b>Latitude:</b> {row["latitude"]:.6f}</div>'
            f'<div><b>Longitude:</b> {row["longitude"]:.6f}</div>'
            f'<div><b>Speed:</b> {speed_val}</div>'
            f'<div><b>Risk Level:</b> <span style="color:{color};font-weight:700;">{html.escape(risk)}</span></div>'
            f'<div style="margin-top:4px;color:#94A3B8;">{reason_text}</div>'
            "</div>"
        )

        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=1.5,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{ts_text} | {risk}",
        ).add_to(fmap)

    # Highlight latest vehicle location with a neon cyan SOC marker
    latest = valid_df.iloc[-1]
    latest_ts = html.escape(str(latest["timestamp"])) if "timestamp" in valid_df.columns else "Latest"
    latest_risk = str(latest["risk_level"]) if "risk_level" in valid_df.columns else "UNSCORED"
    latest_speed = (
        f"{float(latest['speed']):.2f} m/s"
        if "speed" in valid_df.columns and pd.notna(latest["speed"])
        else "N/A"
    )
    vehicle_popup = (
        '<div style="background:#0F172A;color:#F8FAFC;padding:8px 10px;'
        'border:1px solid #00D4FF;border-radius:8px;font-family:sans-serif;font-size:12px;min-width:210px;">'
        '<div style="color:#00D4FF;font-weight:700;margin-bottom:4px;">Current Vehicle Location</div>'
        f'<div><b>Source:</b> {html.escape(data_label)}</div>'
        f'<div><b>Timestamp:</b> {latest_ts}</div>'
        f'<div><b>Lat / Lon:</b> {latest["latitude"]:.6f}, {latest["longitude"]:.6f}</div>'
        f'<div><b>Speed:</b> {latest_speed}</div>'
        f'<div><b>Risk Level:</b> {html.escape(latest_risk)}</div>'
        "</div>"
    )
    folium.Marker(
        location=[float(latest["latitude"]), float(latest["longitude"])],
        popup=folium.Popup(vehicle_popup, max_width=280),
        tooltip="Current Vehicle Location",
        icon=folium.DivIcon(
            icon_size=(22, 22),
            icon_anchor=(11, 11),
            html=(
                '<div style="width:18px;height:18px;border-radius:50%;'
                'background:#00D4FF;border:3px solid #070B19;'
                'box-shadow:0 0 12px #00D4FF;"></div>'
            ),
        ),
    ).add_to(fmap)

    # Add clear dark-navy tactical legend overlay
    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 20px;
        left: 20px;
        z-index: 9999;
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid #00D4FF;
        border-radius: 10px;
        padding: 10px 12px;
        color: #F8FAFC;
        font-family: sans-serif;
        font-size: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.55);
    ">
        <div style="font-weight:700;color:#00D4FF;margin-bottom:6px;">
            Tactical Legend ({html.escape(data_label)})
        </div>
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#00D4FF;margin-right:6px;"></span>Vehicle Position (Latest)</div>
        <div><span style="display:inline-block;width:12px;height:3px;background:#3B82F6;vertical-align:middle;margin-right:6px;"></span>GPS Trajectory</div>
        {"<div><span style='display:inline-block;width:12px;height:0;border-top:2px dashed #22C55E;vertical-align:middle;margin-right:6px;'></span>Normal Baseline</div>" if has_baseline else ""}
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#22C55E;margin-right:6px;"></span>LOW Risk</div>
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#F59E0B;margin-right:6px;"></span>MEDIUM Risk</div>
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#EF4444;margin-right:6px;"></span>HIGH Risk</div>
        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#94A3B8;margin-right:6px;"></span>UNSCORED (Initial Fix)</div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend_html))
    return fmap
