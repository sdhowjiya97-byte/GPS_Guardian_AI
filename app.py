"""
GPS Guardian AI — Cybersecurity SOC Dashboard (Phase 4, Step 2).

Run with:
    streamlit run app.py

NOTE:
    Built-in scenario feeds use SIMULATED telemetry from data/sample/ or
    src/data_generator.py. Simulated results do NOT detect actual satellite
    signal interference or prove real-world GNSS spoofing performance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.data_generator import generate_gps_data
from src.data_splits import TRAIN_NORMAL_SEED
from src.detector import (
    BASE_ML_FEATURES,
    DEFAULT_MODEL_PATH,
    combine_detections,
    load_isolation_forest_bundle,
    train_isolation_forest,
)
from src.evaluation import evaluate_detections
from src.preprocessing import load_and_preprocess_csv, preprocess_gps_data
from src.ui_styles import (
    inject_soc_css,
    render_alert_item,
    render_kpi_card,
    render_placeholder_card,
    render_soc_header,
)
from src.visualizations import (
    create_baseline_vs_attack_trajectory_chart,
    create_detection_scores_chart,
    create_risk_distribution_chart,
    create_sensor_analytics_chart,
    create_speed_comparison_chart,
    create_tactical_gps_map,
    create_trajectory_preview_chart,
)

PAGES = (
    "Overview",
    "Live GPS Monitor",
    "Attack Simulation",
    "Detection Analytics",
    "System Information",
)

SIMULATED_SCENARIOS = {
    "Normal": "normal",
    "Teleportation": "teleportation",
    "Drift": "drift",
    "Sensor mismatch": "sensor_mismatch",
}

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
SAMPLE_OVERVIEW_CSV = SAMPLE_DIR / "simulated_drift.csv"
SAMPLE_NORMAL_CSV = SAMPLE_DIR / "simulated_normal.csv"


def init_session_state() -> None:
    """Initialize Streamlit session state keys once per user session."""
    st.session_state.setdefault("active_page", "Overview")
    st.session_state.setdefault("live_scenario", "Teleportation")
    st.session_state.setdefault("sim_scenario", "Teleportation")
    st.session_state.setdefault("sim_num_points", 150)
    st.session_state.setdefault("sim_seed", 42)
    st.session_state.setdefault("sim_table_filter", "Attack Window & Row 0")
    st.session_state.setdefault("sim_results", None)


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> dict[str, Any]:
    """Load the saved Isolation Forest bundle, or train from dedicated normal train seed if missing."""
    if DEFAULT_MODEL_PATH.exists():
        return load_isolation_forest_bundle(DEFAULT_MODEL_PATH)
    normal_df = preprocess_gps_data(
        generate_gps_data(num_points=500, scenario="normal", seed=TRAIN_NORMAL_SEED)
    )
    bundle = train_isolation_forest(normal_df, contamination=0.02, random_state=42)
    bundle["data_seed"] = TRAIN_NORMAL_SEED
    return bundle


@st.cache_resource(show_spinner=False)
def get_gps_only_model_bundle() -> dict[str, Any]:
    """
    Train and cache a GPS-only Isolation Forest bundle for external CSVs without IMU columns.

    Uses the dedicated training split seed (TRAIN_NORMAL_SEED) rather than
    data/sample/simulated_normal.csv so fallback training never reuses evaluation samples.
    """
    normal_df = preprocess_gps_data(
        generate_gps_data(num_points=500, scenario="normal", seed=TRAIN_NORMAL_SEED)
    )
    bundle = train_isolation_forest(
        normal_df,
        feature_columns=list(BASE_ML_FEATURES),
        contamination=0.02,
        random_state=42,
    )
    bundle["data_seed"] = TRAIN_NORMAL_SEED
    return bundle


@st.cache_data(show_spinner=False)
def load_overview_telemetry() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and score the sample overview feed using existing pipeline modules."""
    bundle = get_model_bundle()
    preprocessed = load_and_preprocess_csv(SAMPLE_OVERVIEW_CSV)
    detected = combine_detections(preprocessed, bundle=bundle)
    eval_table = evaluate_detections(detected, scenario_name="Sample Drift Feed")
    return detected, eval_table


@st.cache_data(show_spinner=False)
def load_simulated_scenario(scenario_key: str) -> pd.DataFrame:
    """Load or generate a simulated scenario dataset and run full detection."""
    bundle = get_model_bundle()
    sample_path = SAMPLE_DIR / f"simulated_{scenario_key}.csv"
    if sample_path.exists():
        preprocessed = load_and_preprocess_csv(sample_path)
    else:
        raw_df = generate_gps_data(num_points=150, scenario=scenario_key, seed=42)  # type: ignore[arg-type]
        preprocessed = preprocess_gps_data(raw_df)
    return combine_detections(preprocessed, bundle=bundle)


def process_uploaded_csv(uploaded_file: Any) -> tuple[pd.DataFrame, str, bool]:
    """
    Validate, preprocess, and run detection on a user-uploaded CSV file.

    Returns ``(detected_df, data_label, used_gps_only_model)``.
    Raises ``ValueError`` for empty, unreadable, or schema-incompatible CSVs.
    """
    try:
        raw_df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Uploaded CSV file is empty.") from exc
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not parse uploaded file as a valid UTF-8 CSV: {exc}") from exc

    if raw_df.empty:
        raise ValueError("Uploaded CSV file contains column headers but zero telemetry rows.")

    preprocessed = preprocess_gps_data(raw_df)

    full_bundle = get_model_bundle()
    has_full_features = all(col in preprocessed.columns for col in full_bundle["feature_columns"])
    if has_full_features:
        active_bundle = full_bundle
        used_gps_only = False
    else:
        active_bundle = get_gps_only_model_bundle()
        used_gps_only = True

    detected = combine_detections(preprocessed, bundle=active_bundle)

    is_explicit_sim = (
        "data_source" in detected.columns
        and (detected["data_source"].astype(str) == "SIMULATED").all()
    )
    filename = getattr(uploaded_file, "name", "uploaded.csv")
    data_label = (
        f"SIMULATED ({filename})" if is_explicit_sim else f"UPLOADED CSV ({filename})"
    )
    return detected, data_label, used_gps_only


def render_sidebar(bundle: dict[str, Any]) -> str:
    """Render SOC sidebar navigation and real system status indicators."""
    with st.sidebar:
        st.html(
            """
            <div class="soc-sidebar-brand">
                <h3>GPS <span>Guardian AI</span></h3>
                <p>GNSS Spoofing Detection SOC</p>
            </div>
            """
        )

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="active_page",
            help="Switch between SOC dashboard views.",
        )

        st.divider()
        st.markdown("**System Status**")
        st.caption(":green[:material/check_circle:] Rule Engine: Online")
        st.caption(":violet[:material/neurology:] ML Engine: Isolation Forest Ready")
        st.caption(":blue[:material/science:] Built-in Feeds: SIMULATED Only")
        st.caption(f"Model features: `{len(bundle.get('feature_columns', []))}` numeric signals")

    return str(selected_page)


def render_overview_page(detected_df: pd.DataFrame, eval_table: pd.DataFrame) -> None:
    """Render the Overview SOC dashboard page with KPIs, placeholders, alerts, and charts."""
    scored_df = detected_df[detected_df["is_scored"]]
    unscored_count = int((~detected_df["is_scored"]).sum())
    total_points = len(detected_df)

    rule_alerts = int(scored_df["rule_alert"].sum())
    ml_anomalies = int(scored_df["ml_anomaly"].sum())
    high_risk_count = int((scored_df["risk_level"] == "HIGH").sum())
    medium_risk_count = int((scored_df["risk_level"] == "MEDIUM").sum())
    peak_ml_score = float(scored_df["ml_anomaly_score"].max()) if not scored_df.empty else 0.0
    peak_rule_score = float(scored_df["rule_risk_score"].max()) if not scored_df.empty else 0.0

    threat_active = (high_risk_count + medium_risk_count) > 0
    threat_label = "ELEVATED" if threat_active else "NOMINAL"
    threat_accent = "red" if high_risk_count > 0 else ("cyan" if medium_risk_count > 0 else "green")

    st.info(
        "Displaying **SIMULATED** baseline telemetry from `data/sample/simulated_drift.csv`. "
        "Anomaly and risk scores indicate unusual behavior (0–100), not detection accuracy.",
        title="Simulation & Score Notice",
        icon=":material/info:",
    )

    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        render_kpi_card(
            label="Telemetry Analyzed",
            value=f"{len(scored_df)} / {total_points}",
            caption=f"{unscored_count} initial fix unscored (Row 0)",
            accent="cyan",
        )
    with kpi_cols[1]:
        render_kpi_card(
            label="Threat Posture",
            value=threat_label,
            caption=f"{high_risk_count} HIGH · {medium_risk_count} MEDIUM alerts",
            accent=threat_accent,
        )
    with kpi_cols[2]:
        render_kpi_card(
            label="Rule-Based Alerts",
            value=str(rule_alerts),
            caption=f"Peak rule severity: {peak_rule_score:.1f} / 100",
            accent="blue",
        )
    with kpi_cols[3]:
        render_kpi_card(
            label="Isolation Forest Flags",
            value=str(ml_anomalies),
            caption=f"Peak ML anomaly score: {peak_ml_score:.1f} / 100",
            accent="purple",
        )
    with kpi_cols[4]:
        combined_row = eval_table[eval_table["detector"] == "Combined (Rule + ML)"]
        raw_f1 = combined_row["f1_score"].iloc[0] if not combined_row.empty else None
        f1_text = f"{float(raw_f1):.2%}" if pd.notna(raw_f1) else "N/A"
        render_kpi_card(
            label="Simulated F1 (Combined)",
            value=f1_text,
            caption="Evaluated vs. synthetic ground truth",
            accent="green",
        )

    st.space("small")

    map_col, alert_col = st.columns([3, 2])
    with map_col:
        with st.container(border=True):
            st.subheader("Tactical GPS Map & Trajectory")
            render_placeholder_card(
                heading="Full Interactive Folium Map Available on 'Live GPS Monitor'",
                description=(
                    "Open Live GPS Monitor in the sidebar to inspect the interactive dark Folium "
                    "map, switch attack scenarios, or upload a GPS CSV file."
                ),
            )
            st.plotly_chart(
                create_trajectory_preview_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Simulated vehicle GPS latitude and longitude trajectory colored by risk level",
            )

    with alert_col:
        with st.container(border=True):
            st.subheader("Recent Threat Alerts")
            st.caption("Showing top flagged simulated events (separate Rule + ML visibility)")

            flagged = scored_df[scored_df["risk_level"].isin(["HIGH", "MEDIUM"])].tail(5).iloc[::-1]
            if flagged.empty:
                render_alert_item(
                    meta="Status: NOMINAL",
                    message="No rule violations or Isolation Forest anomalies detected.",
                    severity="info",
                )
            else:
                for _, row in flagged.iterrows():
                    sev = "high" if row["risk_level"] == "HIGH" else "medium"
                    meta = (
                        f"{row['timestamp']} · {row['risk_level']} · "
                        f"Rule {row['rule_risk_score']:.0f}/100 · ML {row['ml_anomaly_score']:.1f}/100"
                    )
                    render_alert_item(meta=meta, message=str(row["combined_reasons"]), severity=sev)

            if unscored_count > 0:
                render_alert_item(
                    meta=f"Initial Fix ({unscored_count} row) · UNSCORED",
                    message="Row 0 has no prior GPS fix and is kept unscored rather than silently marked normal.",
                    severity="info",
                )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        with st.container(border=True):
            st.plotly_chart(
                create_speed_comparison_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Reported GPS speed compared with Haversine calculated speed over time",
            )
    with chart_right:
        with st.container(border=True):
            st.plotly_chart(
                create_detection_scores_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Rule-based risk score and Isolation Forest anomaly score over time",
            )

    sensor_col, dist_col = st.columns([3, 2])
    with sensor_col:
        with st.container(border=True):
            st.plotly_chart(
                create_sensor_analytics_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Inertial sensor yaw rate and acceleration mismatch signals compared with GPS",
            )
    with dist_col:
        with st.container(border=True):
            st.plotly_chart(
                create_risk_distribution_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Breakdown of telemetry rows across LOW, MEDIUM, HIGH, and UNSCORED risk levels",
            )


def render_live_gps_monitor_page() -> None:
    """Render the Live GPS Monitor page with Folium tactical map, dataset selector, and CSV upload."""
    with st.container(border=True):
        ctrl_left, ctrl_right = st.columns([3, 2], vertical_alignment="bottom")
        with ctrl_left:
            selected_scenario = st.segmented_control(
                "Simulated Dataset Scenario",
                options=list(SIMULATED_SCENARIOS.keys()),
                default="Teleportation",
                required=True,
                key="live_scenario",
                help="Select a built-in SIMULATED scenario when no external CSV is uploaded.",
            )
        with ctrl_right:
            uploaded_file = st.file_uploader(
                "Upload GPS CSV (Optional External Telemetry)",
                type=["csv"],
                key="live_csv_upload",
                help="Required columns: timestamp, latitude, longitude, altitude, speed, heading.",
            )

    if uploaded_file is not None:
        try:
            detected_df, data_label, used_gps_only = process_uploaded_csv(uploaded_file)
        except ValueError as exc:
            st.error(
                f"Invalid CSV file: {exc}",
                title="CSV Validation Failed",
                icon=":material/error:",
            )
            return

        if used_gps_only:
            st.info(
                f"Active Source: **{data_label}** · Uploaded file has GPS columns only (no IMU "
                "accelerometer/gyroscope columns), so GPS-only rules and Isolation Forest are running.",
                title="Uploaded Telemetry Loaded (GPS-Only Mode)",
                icon=":material/upload_file:",
            )
        else:
            st.success(
                f"Active Source: **{data_label}** · Full GPS + IMU schema validated.",
                title="Uploaded Telemetry Loaded",
                icon=":material/upload_file:",
            )
    else:
        scenario_label = str(selected_scenario or "Teleportation")
        scenario_key = SIMULATED_SCENARIOS[scenario_label]
        detected_df = load_simulated_scenario(scenario_key)
        data_label = f"SIMULATED ({scenario_label})"
        st.info(
            f"Active Source: **{data_label}** · All coordinates, trajectories, and alerts are "
            "simulated for software demonstration only and do not detect real satellite interference.",
            title="Simulated Telemetry Active",
            icon=":material/satellite_alt:",
        )

    latest = detected_df.iloc[-1]
    scored_df = detected_df[detected_df["is_scored"]]
    unscored_count = int((~detected_df["is_scored"]).sum())

    latest_risk = str(latest["risk_level"])
    risk_accent = (
        "red"
        if latest_risk == "HIGH"
        else ("cyan" if latest_risk in {"MEDIUM", "UNSCORED"} else "green")
    )

    if not bool(latest["is_scored"]):
        rule_status = "UNSCORED"
        rule_caption = "Latest point lacks a previous GPS fix"
        ml_status = "UNSCORED"
        ml_caption = "Not classified (no prior fix)"
    else:
        rule_fired = bool(latest["rule_alert"])
        rule_total = int(scored_df["rule_alert"].sum())
        rule_status = "ALERT" if rule_fired else "CLEAR"
        rule_caption = (
            f"Score {latest['rule_risk_score']:.0f}/100 · {rule_total} total rule alerts"
        )

        ml_fired = bool(latest["ml_anomaly"])
        ml_total = int(scored_df["ml_anomaly"].sum())
        ml_status = "ANOMALY" if ml_fired else "NORMAL"
        ml_caption = (
            f"Anomaly score {latest['ml_anomaly_score']:.1f}/100 (not accuracy) · {ml_total} ML flags"
        )

    # Top live telemetry & detector status KPIs
    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        render_kpi_card(
            label="Current Position (Latest)",
            value=f"{float(latest['latitude']):.4f}, {float(latest['longitude']):.4f}",
            caption=f"Timestamp: {latest['timestamp']}",
            accent="cyan",
        )
    with kpi_cols[1]:
        render_kpi_card(
            label="Speed & Heading",
            value=f"{float(latest['speed']):.1f} m/s · {float(latest['heading']):.0f}°",
            caption=f"Altitude: {float(latest['altitude']):.1f} m",
            accent="blue",
        )
    with kpi_cols[2]:
        high_cnt = int((scored_df["risk_level"] == "HIGH").sum())
        med_cnt = int((scored_df["risk_level"] == "MEDIUM").sum())
        render_kpi_card(
            label="Current Risk Level",
            value=latest_risk,
            caption=f"Feed totals: {high_cnt} HIGH · {med_cnt} MEDIUM",
            accent=risk_accent,
        )
    with kpi_cols[3]:
        render_kpi_card(
            label="Rule-Based Status",
            value=rule_status,
            caption=rule_caption,
            accent="red" if rule_status == "ALERT" else "green",
        )
    with kpi_cols[4]:
        render_kpi_card(
            label="Isolation Forest Status",
            value=ml_status,
            caption=ml_caption,
            accent="purple",
        )

    st.space("small")

    # Main Tactical Folium Map + Alert Feed
    map_col, alert_col = st.columns([3, 2])
    with map_col:
        with st.container(border=True):
            st.subheader("Interactive Dark Tactical GPS Map")
            st.caption(
                f"Source: {data_label} · Click any point marker for timestamp, coordinates, speed, and risk details."
            )
            tactical_map = create_tactical_gps_map(detected_df, data_label=data_label)
            st_folium(
                tactical_map,
                key=f"live_gps_map_{data_label}",
                height=470,
                width=None,
                returned_objects=[],
            )

    with alert_col:
        with st.container(border=True):
            st.subheader("Live Alert Feed")
            st.caption("Independent Rule-Based + Isolation Forest detections")

            flagged = scored_df[scored_df["risk_level"].isin(["HIGH", "MEDIUM"])].tail(7).iloc[::-1]
            if flagged.empty:
                render_alert_item(
                    meta=f"{data_label} · NOMINAL",
                    message="No suspicious jumps, drift, or sensor mismatches detected.",
                    severity="info",
                )
            else:
                for _, row in flagged.iterrows():
                    sev = "high" if row["risk_level"] == "HIGH" else "medium"
                    meta = (
                        f"{row['timestamp']} · {row['risk_level']} · "
                        f"Rule {row['rule_risk_score']:.0f}/100 · ML {row['ml_anomaly_score']:.1f}/100"
                    )
                    render_alert_item(meta=meta, message=str(row["combined_reasons"]), severity=sev)

            if unscored_count > 0:
                render_alert_item(
                    meta=f"Unscored Rows ({unscored_count}) · UNSCORED",
                    message="Initial GPS fix without a prior reading is marked UNSCORED (not silently normal).",
                    severity="info",
                )

    # Recent GPS Readings Table
    with st.container(border=True):
        st.subheader("Recent GPS Readings")
        display_cols = [
            col
            for col in (
                "timestamp",
                "latitude",
                "longitude",
                "speed",
                "heading",
                "altitude",
                "rule_alert",
                "rule_risk_score",
                "ml_anomaly",
                "ml_anomaly_score",
                "risk_level",
                "combined_reasons",
                "data_source",
            )
            if col in detected_df.columns
        ]
        recent_table = detected_df[display_cols].tail(25).iloc[::-1]
        st.dataframe(
            recent_table,
            width="stretch",
            hide_index=True,
            alt="Recent GPS telemetry readings with rule-based and Isolation Forest detection results",
        )


def run_attack_simulation_pipeline(
    scenario_label: str,
    num_points: int,
    seed: int,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate baseline + simulated scenario telemetry and run preprocessing,
    detection, and synthetic evaluation without duplicating backend logic.
    """
    scenario_key = SIMULATED_SCENARIOS[scenario_label]
    baseline_raw = generate_gps_data(num_points=num_points, scenario="normal", seed=seed)
    attack_raw = generate_gps_data(num_points=num_points, scenario=scenario_key, seed=seed)  # type: ignore[arg-type]

    baseline_preprocessed = preprocess_gps_data(baseline_raw)
    attack_preprocessed = preprocess_gps_data(attack_raw)
    detected_df = combine_detections(attack_preprocessed, bundle=bundle)
    eval_table = evaluate_detections(detected_df, scenario_name=f"Simulated {scenario_label}")

    return {
        "scenario_label": scenario_label,
        "scenario_key": scenario_key,
        "num_points": int(num_points),
        "seed": int(seed),
        "baseline_raw": baseline_raw,
        "baseline_df": baseline_preprocessed,
        "attack_raw": attack_raw,
        "detected_df": detected_df,
        "eval_table": eval_table,
    }


def render_attack_simulation_page(bundle: dict[str, Any]) -> None:
    """Render the interactive Attack Simulation dashboard page."""
    with st.container(border=True):
        st.subheader("Simulation Parameters (SIMULATED Telemetry)")
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(
            [2.4, 1.5, 1.0, 1.1], vertical_alignment="bottom"
        )
        with ctrl_col1:
            selected_scenario = st.segmented_control(
                "Attack Scenario",
                options=list(SIMULATED_SCENARIOS.keys()),
                default="Teleportation",
                required=True,
                key="sim_scenario",
                help="Choose normal driving or one of the three simulated spoofing attack scenarios.",
            )
        with ctrl_col2:
            num_points = st.slider(
                "Telemetry Points (1 Hz)",
                min_value=10,
                max_value=500,
                value=150,
                step=10,
                key="sim_num_points",
                help="Number of 1-second GPS + IMU samples to simulate (minimum 10).",
            )
        with ctrl_col3:
            seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=99999,
                value=42,
                step=1,
                key="sim_seed",
                help="Use the same seed to reproduce the exact drive and baseline comparison.",
            )
        with ctrl_col4:
            run_clicked = st.button(
                "Run Simulation",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
                key="run_sim_btn",
            )

    if run_clicked:
        scenario_label = str(selected_scenario or "Teleportation")
        st.session_state["sim_results"] = run_attack_simulation_pipeline(
            scenario_label=scenario_label,
            num_points=int(num_points),
            seed=int(seed),
            bundle=bundle,
        )

    sim_results = st.session_state.get("sim_results")
    if sim_results is None:
        render_placeholder_card(
            heading="Ready to Run Simulated Attack Scenario",
            description=(
                "Select an attack scenario, adjust telemetry point count (>= 10) and random seed, "
                "then click 'Run Simulation' to generate a normal baseline comparison, run Rule-Based "
                "and Isolation Forest detection, and inspect charts and downloadable CSV outputs."
            ),
        )
        return

    scenario_label = str(sim_results["scenario_label"])
    scenario_key = str(sim_results["scenario_key"])
    sim_points = int(sim_results["num_points"])
    sim_seed = int(sim_results["seed"])
    baseline_df: pd.DataFrame = sim_results["baseline_df"]
    attack_raw: pd.DataFrame = sim_results["attack_raw"]
    detected_df: pd.DataFrame = sim_results["detected_df"]
    eval_table: pd.DataFrame = sim_results["eval_table"]

    scored_df = detected_df[detected_df["is_scored"]]
    unscored_df = detected_df[~detected_df["is_scored"]]
    unscored_count = int(len(unscored_df))

    st.info(
        f"Displaying **SIMULATED** `{scenario_label}` telemetry ({sim_points} points, seed={sim_seed}) "
        "compared against a Normal Baseline generated with the exact same seed. "
        "All data is purely synthetic for testing and does NOT prove real-world GNSS spoofing detection.",
        title=f"SIMULATED Scenario Active: {scenario_label}",
        icon=":material/science:",
    )

    # Top KPI summary (separating Rule-Based, Isolation Forest, Combined Risk, and Row 0 Unscored)
    rule_alerts = int(scored_df["rule_alert"].sum())
    peak_rule_score = float(scored_df["rule_risk_score"].max()) if not scored_df.empty else 0.0
    ml_anomalies = int(scored_df["ml_anomaly"].sum())
    peak_ml_score = float(scored_df["ml_anomaly_score"].max()) if not scored_df.empty else 0.0
    high_cnt = int((scored_df["risk_level"] == "HIGH").sum())
    med_cnt = int((scored_df["risk_level"] == "MEDIUM").sum())
    low_cnt = int((scored_df["risk_level"] == "LOW").sum())
    spoofed_gt_cnt = int((detected_df["is_spoofed"] == 1).sum())

    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        render_kpi_card(
            label="Simulated Points",
            value=f"{len(scored_df)} scored / {sim_points}",
            caption=f"{unscored_count} Row 0 UNSCORED · {spoofed_gt_cnt} ground-truth spoofed",
            accent="cyan",
        )
    with kpi_cols[1]:
        render_kpi_card(
            label="Rule-Based Alerts",
            value=f"{rule_alerts}",
            caption=f"Status: {'TRIGGERED' if rule_alerts > 0 else 'CLEAR'} · Peak {peak_rule_score:.0f}/100",
            accent="red" if rule_alerts > 0 else "green",
        )
    with kpi_cols[2]:
        render_kpi_card(
            label="Isolation Forest Flags",
            value=f"{ml_anomalies}",
            caption=f"Peak anomaly score {peak_ml_score:.1f}/100 (not accuracy)",
            accent="purple",
        )
    with kpi_cols[3]:
        render_kpi_card(
            label="Combined Risk Levels",
            value=f"{high_cnt} HIGH · {med_cnt} MED",
            caption=f"{low_cnt} LOW · {unscored_count} UNSCORED",
            accent="red" if high_cnt > 0 else ("blue" if med_cnt > 0 else "green"),
        )
    with kpi_cols[4]:
        comb_row = eval_table[eval_table["detector"] == "Combined (Rule + ML)"]
        raw_f1 = comb_row["f1_score"].iloc[0] if not comb_row.empty else None
        f1_val = f"{float(raw_f1):.2%}" if pd.notna(raw_f1) else "N/A"
        render_kpi_card(
            label="Synthetic F1 (Combined)",
            value=f1_val,
            caption="Ground-truth check on scored rows only",
            accent="green",
        )

    st.space("small")

    # Separate Rule-Based vs Isolation Forest Detection Breakdown Cards
    det_left, det_right = st.columns(2)
    with det_left:
        with st.container(border=True):
            st.subheader("Rule-Based Detection Output (Independent)")
            st.caption("Deterministic physics & IMU thresholds · Row 0 kept UNSCORED")
            triggered_reasons = sorted(
                {
                    reason.strip()
                    for val in scored_df.loc[scored_df["rule_alert"] == True, "rule_reasons"]  # noqa: E712
                    for reason in str(val).split(";")
                    if reason.strip() and reason.strip() != "None"
                }
            )
            if triggered_reasons:
                for reason in triggered_reasons:
                    render_alert_item(
                        meta=f"Rule Engine · {rule_alerts} row(s) flagged",
                        message=reason,
                        severity="high",
                    )
            else:
                render_alert_item(
                    meta="Rule Engine · 0 rows flagged",
                    message="No deterministic speed, jump, drift, or IMU rule thresholds breached.",
                    severity="info",
                )

    with det_right:
        with st.container(border=True):
            st.subheader("Isolation Forest ML Output (Independent)")
            st.caption(
                "Unsupervised anomaly model · Anomaly scores (0–100) measure unusualness, NOT accuracy"
            )
            ml_norm_cnt = int((scored_df["ml_prediction"] == 1).sum())
            ml_anom_cnt = int((scored_df["ml_prediction"] == -1).sum())
            ml_unsc_cnt = int((detected_df["ml_prediction"] == 0).sum())
            mean_ml = float(scored_df["ml_anomaly_score"].mean()) if not scored_df.empty else 0.0
            render_alert_item(
                meta=f"ML Predictions · -1 Anomaly: {ml_anom_cnt} | 1 Normal: {ml_norm_cnt} | 0 Unscored: {ml_unsc_cnt}",
                message=(
                    f"Mean ML anomaly score: {mean_ml:.1f}/100 (Peak: {peak_ml_score:.1f}/100). "
                    f"Initial Row 0 remains UNSCORED (ml_prediction=0, ml_anomaly=<NA>)."
                ),
                severity="medium" if ml_anom_cnt > 0 else "info",
            )

    # Baseline vs Simulated Trajectory Map & Plotly Comparison
    traj_left, traj_right = st.columns(2)
    with traj_left:
        with st.container(border=True):
            st.subheader("Interactive Folium Tactical Map (Baseline + Attack)")
            st.caption(
                f"Source: SIMULATED ({scenario_label}) · Dashed green = Normal Baseline (seed {sim_seed})"
            )
            tactical_map = create_tactical_gps_map(
                detected_df,
                data_label=f"SIMULATED ({scenario_label})",
                baseline_df=baseline_df,
            )
            st_folium(
                tactical_map,
                key=f"sim_map_{scenario_key}_{sim_points}_{sim_seed}",
                height=400,
                width=None,
                returned_objects=[],
            )
    with traj_right:
        with st.container(border=True):
            st.subheader("Baseline vs. Simulated Trajectory Comparison")
            st.caption("Green dashed line = Normal Baseline · Markers = Simulated Risk Levels")
            st.plotly_chart(
                create_baseline_vs_attack_trajectory_chart(
                    baseline_df=baseline_df,
                    attack_df=detected_df,
                    scenario_label=scenario_label,
                ),
                width="stretch",
                theme=None,
                alt=f"Normal baseline trajectory compared with simulated {scenario_label} trajectory",
            )

    # Speed Comparison, Detection Scores, Sensor Analytics & Risk Distribution
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        with st.container(border=True):
            st.plotly_chart(
                create_speed_comparison_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Simulated reported GPS speed compared with calculated Haversine speed",
            )
    with chart_col2:
        with st.container(border=True):
            st.plotly_chart(
                create_detection_scores_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Rule-based risk score versus Isolation Forest anomaly score over simulation timeline",
            )

    sensor_col, dist_col = st.columns([3, 2])
    with sensor_col:
        with st.container(border=True):
            st.plotly_chart(
                create_sensor_analytics_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Simulated inertial sensor yaw rate and acceleration mismatch signals",
            )
    with dist_col:
        with st.container(border=True):
            st.plotly_chart(
                create_risk_distribution_chart(detected_df),
                width="stretch",
                theme=None,
                alt="Distribution of simulated telemetry points across LOW, MEDIUM, HIGH, and UNSCORED",
            )

    # Synthetic Evaluation Table + CSV Export
    with st.container(border=True):
        st.subheader("Synthetic Evaluation Summary & CSV Export")
        st.caption(
            "Metrics below evaluate synthetic ground-truth labels on scored rows only (Row 0 excluded). "
            "Not a measure of real-world GNSS performance."
        )
        st.dataframe(
            eval_table[
                [
                    "detector",
                    "evaluated_rows",
                    "unscored_rows",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                ]
            ],
            width="stretch",
            hide_index=True,
            alt="Synthetic evaluation metrics comparing Rule-Based, Isolation Forest, and Combined detectors",
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download Simulated Telemetry CSV",
                data=attack_raw.to_csv(index=False).encode("utf-8"),
                file_name=f"simulated_{scenario_key}_n{sim_points}_seed{sim_seed}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="download_raw_sim_csv",
            )
        with dl_col2:
            st.download_button(
                label="Download Detection Results CSV",
                data=detected_df.to_csv(index=False).encode("utf-8"),
                file_name=f"detected_{scenario_key}_n{sim_points}_seed{sim_seed}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="download_detected_sim_csv",
            )

    # Attack-Window & Row 0 Telemetry Table
    with st.container(border=True):
        st.subheader("Simulated Telemetry & Detection Inspection Table")
        table_filter = st.segmented_control(
            "Table Row Filter",
            options=["Attack Window & Row 0", "Flagged Alerts Only", "All Telemetry Rows"],
            default="Attack Window & Row 0",
            required=True,
            key="sim_table_filter",
            help="Filter rows to inspect the UNSCORED initial row, spoofed attack window, or alerts.",
        )

        if table_filter == "Flagged Alerts Only":
            filtered_df = detected_df[detected_df["risk_level"].isin(["HIGH", "MEDIUM"])]
        elif table_filter == "All Telemetry Rows":
            filtered_df = detected_df
        else:
            mask = (~detected_df["is_scored"]) | (detected_df["is_spoofed"] == 1)
            filtered_df = detected_df[mask]

        inspect_cols = [
            col
            for col in (
                "timestamp",
                "latitude",
                "longitude",
                "speed",
                "calculated_speed_mps",
                "is_spoofed",
                "attack_type",
                "is_scored",
                "rule_alert",
                "rule_risk_score",
                "rule_reasons",
                "ml_prediction",
                "ml_anomaly",
                "ml_anomaly_score",
                "risk_level",
                "combined_reasons",
                "data_source",
            )
            if col in filtered_df.columns
        ]
        st.dataframe(
            filtered_df[inspect_cols],
            width="stretch",
            hide_index=True,
            alt="Detailed simulated telemetry rows showing separate rule-based and Isolation Forest outputs",
        )


def render_placeholder_page(
    page_name: str,
    summary: str,
    planned_modules: list[str],
) -> None:
    """Render a clean SOC placeholder layout for pages scheduled in upcoming steps."""
    with st.container(border=True):
        st.subheader(f"{page_name}")
        render_placeholder_card(
            heading=f"{page_name} — Scheduled for Upcoming Phase 4 Steps",
            description=summary,
        )
        st.space("small")
        st.markdown("**Planned Capabilities:**")
        for item in planned_modules:
            st.markdown(f"- {item}")


def render_system_information_page(bundle: dict[str, Any]) -> None:
    """Render the System Information page showing real pipeline and model metadata."""
    with st.container(border=True):
        st.subheader("System Architecture & Model Metadata")
        render_placeholder_card(
            heading="System Diagnostics & Configuration View",
            description=(
                "Live threshold editors and CSV export controls will be expanded here later. "
                "Below is the verified metadata from the loaded pipeline."
            ),
        )
        st.space("small")

        info_cols = st.columns(3)
        with info_cols[0]:
            render_kpi_card(
                label="ML Algorithm",
                value=str(bundle.get("model_type", "IsolationForest")),
                caption="Trained strictly on normal simulated telemetry",
                accent="purple",
            )
        with info_cols[1]:
            render_kpi_card(
                label="Contamination Setting",
                value=f"{float(bundle.get('contamination', 0.02)):.2%}",
                caption=f"Random seed: {bundle.get('random_state', 42)}",
                accent="cyan",
            )
        with info_cols[2]:
            render_kpi_card(
                label="ML Input Features",
                value=str(len(bundle.get("feature_columns", []))),
                caption="Ground-truth labels strictly excluded",
                accent="blue",
            )

        st.space("small")
        features_df = pd.DataFrame({"Engineered ML Feature": bundle.get("feature_columns", [])})
        st.dataframe(
            features_df,
            width="stretch",
            hide_index=True,
            alt="List of numerical engineered features used by the Isolation Forest model",
        )


def main() -> None:
    """Application entrypoint for the GPS Guardian AI Streamlit dashboard."""
    st.set_page_config(
        page_title="GPS Guardian AI — SOC Dashboard",
        page_icon=":material/shield_lock:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_soc_css()
    init_session_state()

    bundle = get_model_bundle()
    active_page = render_sidebar(bundle)

    render_soc_header(
        title_prefix="GPS GUARDIAN",
        title_accent="AI",
        subtitle="Intelligent GPS Spoofing Detection System · Security Operations Center (Simulated Telemetry)",
        badges=[
            ("SIMULATED DATA", "blue"),
            ("RULE ENGINE: ACTIVE", "normal"),
            ("ISOLATION FOREST: READY", "ai"),
            ("SOC MONITOR", "cyan"),
        ],
    )

    if active_page == "Overview":
        detected_df, eval_table = load_overview_telemetry()
        render_overview_page(detected_df, eval_table)
    elif active_page == "Live GPS Monitor":
        render_live_gps_monitor_page()
    elif active_page == "Attack Simulation":
        render_attack_simulation_page(bundle)
    elif active_page == "Detection Analytics":
        render_placeholder_page(
            page_name="Detection Analytics",
            summary=(
                "Placeholder for deep-dive confusion matrices, Rule vs. Isolation Forest comparisons, "
                "and threshold tuning backed by src/evaluation.py."
            ),
            planned_modules=[
                "Scenario-wise Accuracy, Precision, Recall, and F1 tables",
                "Interactive Confusion Matrix heatmaps (TN, FP, FN, TP)",
                "Configurable RuleThresholds sensitivity panel",
            ],
        )
    else:
        render_system_information_page(bundle)


if __name__ == "__main__":
    main()
