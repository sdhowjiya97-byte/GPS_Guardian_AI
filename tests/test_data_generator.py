"""Unit tests for the simulated GPS and IMU data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import (
    VALID_SCENARIOS,
    generate_and_save_sample,
    generate_gps_data,
    save_simulated_csv,
)


def _haversine_step_distances_m(df: pd.DataFrame) -> np.ndarray:
    """Compute step-by-step Haversine distances in meters between consecutive rows."""
    lat = np.radians(df["latitude"].to_numpy())
    lon = np.radians(df["longitude"].to_numpy())
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return 6_371_000.0 * c


def _haversine_pair_distances_m(df_a: pd.DataFrame, df_b: pd.DataFrame) -> np.ndarray:
    """Compute point-wise Haversine distance in meters between two aligned DataFrames."""
    lat1 = np.radians(df_a["latitude"].to_numpy())
    lon1 = np.radians(df_a["longitude"].to_numpy())
    lat2 = np.radians(df_b["latitude"].to_numpy())
    lon2 = np.radians(df_b["longitude"].to_numpy())
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return 6_371_000.0 * c


@pytest.mark.parametrize("scenario", VALID_SCENARIOS)
def test_schema_row_count_and_simulation_labels(scenario: str) -> None:
    """Every scenario outputs the required columns, row count, and simulated labels."""
    num_points = 80
    df = generate_gps_data(num_points=num_points, scenario=scenario, seed=42)

    expected_cols = {
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "speed",
        "heading",
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "data_source",
        "is_simulated",
        "simulation_scenario",
        "is_spoofed",
        "attack_type",
    }
    assert expected_cols.issubset(set(df.columns))
    assert len(df) == num_points
    assert not df.isna().any().any()
    assert (df["data_source"] == "SIMULATED").all()
    assert df["is_simulated"].all()
    assert (df["simulation_scenario"] == scenario).all()


def test_reproducibility_with_seed() -> None:
    """Using the same seed produces identical telemetry; different seeds differ."""
    df_a = generate_gps_data(num_points=60, scenario="drift", seed=123)
    df_b = generate_gps_data(num_points=60, scenario="drift", seed=123)
    df_c = generate_gps_data(num_points=60, scenario="drift", seed=999)

    pd.testing.assert_frame_equal(df_a, df_b)
    assert not df_a["latitude"].equals(df_c["latitude"])


def test_normal_movement_is_gradual_and_unspoofed() -> None:
    """Normal driving has realistic step distances and zero spoofed flags."""
    df = generate_gps_data(num_points=120, scenario="normal", seed=7)
    step_distances = _haversine_step_distances_m(df)

    assert (df["is_spoofed"] == 0).all()
    assert (df["attack_type"] == "none").all()
    assert step_distances.max() < 40.0
    assert step_distances.mean() > 5.0


def test_teleportation_produces_sudden_jump() -> None:
    """Teleportation injects a massive sudden spatial jump and labels attacked rows."""
    df = generate_gps_data(num_points=120, scenario="teleportation", seed=42)
    step_distances = _haversine_step_distances_m(df)

    assert (df["is_spoofed"] == 1).any()
    assert set(df.loc[df["is_spoofed"] == 1, "attack_type"]) == {"teleportation"}
    assert step_distances.max() > 1_000.0


def test_drift_diverges_gradually_without_teleport_jump() -> None:
    """Drift separates gradually from the true path without huge single-step jumps."""
    normal_df = generate_gps_data(num_points=120, scenario="normal", seed=42)
    drift_df = generate_gps_data(num_points=120, scenario="drift", seed=42)

    step_distances = _haversine_step_distances_m(drift_df)
    divergence_m = _haversine_pair_distances_m(normal_df, drift_df)

    assert (drift_df["is_spoofed"] == 1).any()
    assert set(drift_df.loc[drift_df["is_spoofed"] == 1, "attack_type"]) == {"drift"}
    # No single-step teleport jump
    assert step_distances.max() < 80.0
    # Cumulative drift becomes large by the end of the trace
    assert divergence_m[-1] > 400.0


def test_sensor_mismatch_conflicts_with_imu() -> None:
    """Sensor mismatch creates strong disagreement between GPS yaw rate and gyro_z."""
    df = generate_gps_data(num_points=120, scenario="sensor_mismatch", seed=42)
    spoofed = df["is_spoofed"] == 1

    assert spoofed.any()
    assert set(df.loc[spoofed, "attack_type"]) == {"sensor_mismatch"}

    # Compute GPS-implied heading change per second wrapped to [-180, 180)
    gps_yaw_rate = ((df["heading"].diff() + 180.0) % 360.0) - 180.0
    yaw_discrepancy = (gps_yaw_rate - df["gyro_z"]).abs()

    normal_mean_diff = yaw_discrepancy.loc[~spoofed].dropna().mean()
    spoofed_mean_diff = yaw_discrepancy.loc[spoofed].mean()

    assert spoofed_mean_diff > normal_mean_diff + 5.0


def test_invalid_inputs_raise_value_error() -> None:
    """Reject too few points or unsupported scenario names."""
    with pytest.raises(ValueError, match="num_points"):
        generate_gps_data(num_points=5, scenario="normal")

    with pytest.raises(ValueError, match="Invalid scenario"):
        generate_gps_data(num_points=50, scenario="unknown_attack")  # type: ignore[arg-type]


def test_save_simulated_csv_and_helper(tmp_path) -> None:
    """Saving generated telemetry writes a readable CSV with matching rows."""
    df, csv_path = generate_and_save_sample(
        num_points=40,
        scenario="teleportation",
        seed=11,
        filename="test_output.csv",
        output_dir=tmp_path,
    )
    assert csv_path.exists()
    loaded = pd.read_csv(csv_path)
    assert len(loaded) == len(df) == 40
    assert (loaded["data_source"] == "SIMULATED").all()

    default_path = save_simulated_csv(df, output_dir=tmp_path)
    assert default_path.name == "simulated_teleportation.csv"
    assert default_path.exists()
