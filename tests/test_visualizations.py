"""Unit tests for Folium tactical GPS map rendering and edge cases."""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.detector import combine_detections, train_isolation_forest
from src.preprocessing import preprocess_gps_data
from src.visualizations import (
    create_baseline_vs_attack_trajectory_chart,
    create_tactical_gps_map,
)


@pytest.fixture(scope="module")
def detector_bundle() -> dict:
    """Train a small Isolation Forest bundle for map visualization tests."""
    norm_df = preprocess_gps_data(generate_gps_data(num_points=120, scenario="normal", seed=11))
    return train_isolation_forest(norm_df, contamination=0.02, random_state=42)


@pytest.mark.parametrize(
    "scenario",
    ["normal", "teleportation", "drift", "sensor_mismatch"],
)
def test_tactical_map_renders_for_all_scenarios(scenario: str, detector_bundle: dict) -> None:
    """Verify Folium map renders dark tiles, trajectory line, markers, popups, and legend."""
    raw = generate_gps_data(num_points=60, scenario=scenario, seed=42)
    detected = combine_detections(preprocess_gps_data(raw), bundle=detector_bundle)

    fmap = create_tactical_gps_map(detected, data_label=f"SIMULATED ({scenario})")
    assert isinstance(fmap, folium.Map)

    rendered_html = fmap.get_root().render()
    # Dark tiles, legend, current vehicle marker, and popup details
    assert "dark_all" in rendered_html
    assert "Tactical Legend" in rendered_html
    assert "Current Vehicle Location" in rendered_html
    assert "Risk Level:" in rendered_html
    assert "Timestamp:" in rendered_html
    assert "Speed:" in rendered_html
    assert f"SIMULATED ({scenario})" in rendered_html


def test_tactical_map_centers_on_coordinates_and_handles_partial_nans() -> None:
    """Map auto-centers on valid coordinates and skips partial NaN coordinate rows safely."""
    df = pd.DataFrame(
        {
            "timestamp": ["2026-01-15T09:00:00Z", "2026-01-15T09:00:01Z", "2026-01-15T09:00:02Z"],
            "latitude": [37.770, np.nan, 37.780],
            "longitude": [-122.420, -122.415, -122.410],
            "speed": [10.0, 11.0, 12.0],
            "risk_level": ["UNSCORED", "LOW", "HIGH"],
            "combined_reasons": ["Unscored", "Normal", "Alert"],
        }
    )

    fmap = create_tactical_gps_map(df, data_label="TEST")
    assert fmap.location[0] == pytest.approx(37.775, abs=1e-4)
    assert fmap.location[1] == pytest.approx(-122.415, abs=1e-4)


def test_tactical_map_rejects_empty_and_missing_coordinate_datasets() -> None:
    """Empty DataFrames, missing coordinate columns, or all-NaN coordinates raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        create_tactical_gps_map(pd.DataFrame())

    with pytest.raises(ValueError, match="latitude"):
        create_tactical_gps_map(pd.DataFrame({"speed": [10.0]}))

    all_nan_df = pd.DataFrame(
        {
            "timestamp": ["2026-01-15T09:00:00Z"],
            "latitude": [np.nan],
            "longitude": [np.nan],
        }
    )
    with pytest.raises(ValueError, match="No valid finite"):
        create_tactical_gps_map(all_nan_df)


def test_baseline_vs_attack_map_and_plotly_chart(detector_bundle: dict) -> None:
    """Baseline trajectory overlay renders cleanly in both Plotly comparison and Folium map."""
    baseline = preprocess_gps_data(generate_gps_data(num_points=40, scenario="normal", seed=42))
    attack = combine_detections(
        preprocess_gps_data(generate_gps_data(num_points=40, scenario="drift", seed=42)),
        bundle=detector_bundle,
    )

    fig = create_baseline_vs_attack_trajectory_chart(baseline, attack, scenario_label="Drift")
    trace_names = [trace.name for trace in fig.data]
    assert "Normal Baseline (Same Seed)" in trace_names
    assert "Drift Path" in trace_names

    fmap = create_tactical_gps_map(attack, data_label="SIMULATED (Drift)", baseline_df=baseline)
    rendered = fmap.get_root().render()
    assert "Normal Baseline" in rendered
