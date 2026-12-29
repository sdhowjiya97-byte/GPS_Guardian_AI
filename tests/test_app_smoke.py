"""Headless Streamlit UI smoke & integration tests using AppTest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_generator import generate_gps_data

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_boots_on_overview_without_exceptions() -> None:
    """Verify the Overview page loads cleanly with KPI cards, charts, and no exceptions."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at.exception
    assert at.session_state["active_page"] == "Overview"
    assert len(at.get("plotly_chart")) >= 4


def test_sidebar_navigation_across_all_pages() -> None:
    """Verify switching across all 5 SOC sidebar pages works without errors."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    assert not at.exception

    for page_name in (
        "Live GPS Monitor",
        "Attack Simulation",
        "Detection Analytics",
        "System Information",
        "Overview",
    ):
        at.sidebar.radio(key="active_page").set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
        assert at.session_state["active_page"] == page_name


@pytest.mark.parametrize(
    "scenario_label",
    ["Normal", "Teleportation", "Drift", "Sensor mismatch"],
)
def test_live_gps_monitor_all_simulated_scenarios(scenario_label: str) -> None:
    """Verify Live GPS Monitor renders map, table, and status cleanly for all 4 scenarios."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    at.sidebar.radio(key="active_page").set_value("Live GPS Monitor").run()
    assert not at.exception

    at.segmented_control(key="live_scenario").set_value(scenario_label).run()
    assert not at.exception
    assert not at.error
    assert len(at.dataframe) >= 1


def test_live_gps_monitor_valid_and_invalid_csv_uploads() -> None:
    """Verify valid GPS+IMU and GPS-only CSVs succeed, while empty/invalid CSVs show clear errors."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    at.sidebar.radio(key="active_page").set_value("Live GPS Monitor").run()

    # 1. Valid GPS-only CSV (no IMU columns) -> must run cleanly with info banner
    gps_only_df = generate_gps_data(num_points=25, scenario="normal", seed=3)[
        ["timestamp", "latitude", "longitude", "altitude", "speed", "heading"]
    ]
    gps_only_bytes = gps_only_df.to_csv(index=False).encode("utf-8")
    at.file_uploader(key="live_csv_upload").upload("gps_only.csv", gps_only_bytes).run()
    assert not at.exception
    assert not at.error
    assert len(at.dataframe) >= 1

    # 2. Invalid CSV missing required columns -> must display st.error cleanly
    bad_df = pd.DataFrame({"timestamp": ["2026-01-15T09:00:00Z"], "latitude": [37.77]})
    at.file_uploader(key="live_csv_upload").upload(
        "bad.csv", bad_df.to_csv(index=False).encode("utf-8")
    ).run()
    assert not at.exception
    assert len(at.error) >= 1

    # 3. Empty CSV -> must display st.error cleanly
    at.file_uploader(key="live_csv_upload").upload("empty.csv", b"").run()
    assert not at.exception
    assert len(at.error) >= 1


@pytest.mark.parametrize(
    "scenario_label,num_points",
    [
        ("Normal", 10),
        ("Teleportation", 60),
        ("Drift", 60),
        ("Sensor mismatch", 60),
    ],
)
def test_attack_simulation_executes_all_scenarios(
    scenario_label: str, num_points: int
) -> None:
    """Verify Attack Simulation runs every scenario (including min 10 points) and keeps Row 0 UNSCORED."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    at.sidebar.radio(key="active_page").set_value("Attack Simulation").run()
    assert not at.exception
    assert at.session_state["sim_results"] is None

    at.segmented_control(key="sim_scenario").set_value(scenario_label)
    at.slider(key="sim_num_points").set_value(num_points)
    at.number_input(key="sim_seed").set_value(77)
    at.button(key="run_sim_btn").click().run()

    assert not at.exception
    assert not at.error

    sim_res = at.session_state["sim_results"]
    assert sim_res is not None
    assert sim_res["scenario_label"] == scenario_label
    assert sim_res["num_points"] == num_points
    assert sim_res["seed"] == 77

    detected_df = sim_res["detected_df"]
    assert len(detected_df) == num_points
    assert (detected_df["data_source"] == "SIMULATED").all()
    assert detected_df["is_simulated"].all()
    assert not detected_df.loc[0, "is_scored"]
    assert detected_df.loc[0, "risk_level"] == "UNSCORED"

    # Charts, evaluation table, inspection table, and download buttons rendered
    assert len(at.get("plotly_chart")) >= 5
    assert len(at.dataframe) >= 2
    assert len(at.get("download_button")) == 2


def test_attack_simulation_persists_state_across_table_filter_changes() -> None:
    """Verify simulation results persist in session state when interacting with table filters."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=25).run()
    at.sidebar.radio(key="active_page").set_value("Attack Simulation").run()

    at.segmented_control(key="sim_scenario").set_value("Drift")
    at.slider(key="sim_num_points").set_value(50)
    at.button(key="run_sim_btn").click().run()
    assert not at.exception

    # Default filter shows Row 0 + spoofed attack rows (< 50 total)
    initial_table_rows = len(at.dataframe[-1].value)
    assert initial_table_rows < 50

    # Switching table filter must preserve sim_results and show all 50 rows
    at.segmented_control(key="sim_table_filter").set_value("All Telemetry Rows").run()
    assert not at.exception
    assert at.session_state["sim_results"] is not None
    assert len(at.dataframe[-1].value) == 50
