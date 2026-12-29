"""Unit tests for GPS preprocessing and feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.preprocessing import (
    GPS_ENGINEERED_FEATURES,
    IMU_ENGINEERED_FEATURES,
    haversine_distance_m,
    load_and_preprocess_csv,
    load_gps_csv,
    preprocess_gps_data,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def test_known_coordinates_distance_speed_accel_and_heading() -> None:
    """Verify Haversine distance, speed, acceleration, heading wrap, and zero-dt safety."""
    # Moving ~0.001 deg north per step along lon=0 (1 deg lat ~ 111,194.9 m -> 0.001 deg ~ 111.195 m)
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-15T10:00:00Z",
                "2026-01-15T10:00:10Z",  # +10s -> ~11.1195 m/s
                "2026-01-15T10:00:15Z",  # +5s  -> ~22.2390 m/s -> accel ~ +2.2239 m/s^2
                "2026-01-15T10:00:15Z",  # duplicate timestamp (0s diff) -> must not divide by zero
            ],
            "latitude": [0.000, 0.001, 0.002, 0.002],
            "longitude": [0.0, 0.0, 0.0, 0.0],
            "altitude": [10.0, 12.0, 14.0, 14.0],
            "speed": [11.12, 11.12, 22.24, 0.0],
            "heading": [358.0, 2.0, 4.0, 4.0],
        }
    )

    processed = preprocess_gps_data(df)
    expected_step_m = float(haversine_distance_m(0.0, 0.0, 0.001, 0.0))

    # Row 0 safely initialized
    assert processed.loc[0, "time_diff_s"] == 0.0
    assert processed.loc[0, "distance_m"] == 0.0
    assert processed.loc[0, "calculated_speed_mps"] == 0.0
    assert processed.loc[0, "calculated_accel_mps2"] == 0.0
    assert processed.loc[0, "speed_diff_mps"] == 0.0

    # Row 1: distance ~111.195 m in 10s -> speed ~11.1195 m/s; no fake row-1 accel spike
    assert processed.loc[1, "distance_m"] == pytest.approx(expected_step_m, rel=1e-4)
    assert processed.loc[1, "calculated_speed_mps"] == pytest.approx(expected_step_m / 10.0, rel=1e-4)
    assert processed.loc[1, "calculated_accel_mps2"] == 0.0
    assert processed.loc[1, "heading_change_deg"] == pytest.approx(4.0, abs=1e-4)

    # Row 2: ~111.195 m in 5s -> speed ~22.239 m/s; accel = (22.239 - 11.1195) / 5
    expected_speed_2 = expected_step_m / 5.0
    expected_accel_2 = (expected_speed_2 - (expected_step_m / 10.0)) / 5.0
    assert processed.loc[2, "calculated_speed_mps"] == pytest.approx(expected_speed_2, rel=1e-4)
    assert processed.loc[2, "calculated_accel_mps2"] == pytest.approx(expected_accel_2, rel=1e-3)
    assert processed.loc[2, "abs_speed_diff_mps"] < 0.05

    # Row 3: duplicate timestamp (dt = 0) handled without NaN or inf
    assert processed.loc[3, "time_diff_s"] == 0.0
    assert processed.loc[3, "calculated_speed_mps"] == 0.0
    assert processed.loc[3, "calculated_accel_mps2"] == 0.0
    assert not np.isinf(processed.select_dtypes(include=[np.number]).to_numpy()).any()


def test_normal_gps_movement_features_and_preserved_labels() -> None:
    """Normal telemetry shows consistent speeds, small diffs, and intact simulation labels."""
    raw_df = generate_gps_data(num_points=120, scenario="normal", seed=42)
    processed = preprocess_gps_data(raw_df)

    for col in GPS_ENGINEERED_FEATURES + IMU_ENGINEERED_FEATURES:
        assert col in processed.columns
        assert not processed[col].isna().any()

    # Labels must remain intact
    pd.testing.assert_series_equal(processed["data_source"], raw_df["data_source"])
    pd.testing.assert_series_equal(processed["is_simulated"], raw_df["is_simulated"])
    pd.testing.assert_series_equal(processed["is_spoofed"], raw_df["is_spoofed"])
    pd.testing.assert_series_equal(processed["attack_type"], raw_df["attack_type"])

    # Normal driving has close calculated vs reported speed and low IMU mismatch
    assert processed["abs_speed_diff_mps"].mean() < 3.0
    assert processed["yaw_rate_mismatch_dps"].mean() < 2.0
    assert processed["distance_m"].max() < 40.0


def test_teleportation_features_spike_strongly() -> None:
    """Teleportation produces massive distance, calculated speed, and speed-diff spikes."""
    raw_df = generate_gps_data(num_points=120, scenario="teleportation", seed=42)
    processed = preprocess_gps_data(raw_df)

    assert processed["distance_m"].max() > 1_000.0
    assert processed["calculated_speed_mps"].max() > 1_000.0
    assert processed["abs_speed_diff_mps"].max() > 1_000.0
    assert processed["abs_calculated_accel_mps2"].max() > 1_000.0


def test_gradual_drift_features_increase_during_attack() -> None:
    """Drift increases speed discrepancy, rolling speed diff, and bearing-heading mismatch."""
    raw_df = generate_gps_data(num_points=120, scenario="drift", seed=42)
    processed = preprocess_gps_data(raw_df)

    spoofed = processed["is_spoofed"] == 1
    normal = ~spoofed

    assert (
        processed.loc[spoofed, "rolling_speed_diff_mean_5"].mean()
        > processed.loc[normal, "rolling_speed_diff_mean_5"].mean() + 3.0
    )
    assert (
        processed.loc[spoofed, "bearing_heading_diff_deg"].mean()
        > processed.loc[normal, "bearing_heading_diff_deg"].mean() + 5.0
    )
    assert (
        processed.loc[spoofed, "altitude_rate_mps"].mean()
        > processed.loc[normal, "altitude_rate_mps"].mean() + 0.3
    )


def test_sensor_mismatch_features_expose_imu_conflict() -> None:
    """Sensor mismatch strongly elevates yaw-rate, lateral accel, and peak accel mismatch."""
    raw_df = generate_gps_data(num_points=120, scenario="sensor_mismatch", seed=42)
    processed = preprocess_gps_data(raw_df)

    spoofed = processed["is_spoofed"] == 1
    normal = ~spoofed

    assert (
        processed.loc[spoofed, "yaw_rate_mismatch_dps"].mean()
        > processed.loc[normal, "yaw_rate_mismatch_dps"].mean() + 5.0
    )
    assert (
        processed.loc[spoofed, "lateral_accel_mismatch_mps2"].mean()
        > processed.loc[normal, "lateral_accel_mismatch_mps2"].mean() + 3.0
    )
    assert processed.loc[spoofed, "accel_x_mismatch_mps2"].max() > 1.5


def test_missing_numeric_values_are_safely_handled() -> None:
    """Missing values in GPS and IMU columns are safely interpolated without NaNs left behind."""
    raw_df = generate_gps_data(num_points=40, scenario="normal", seed=10)
    raw_df.loc[5, "latitude"] = np.nan
    raw_df.loc[6, "longitude"] = np.nan
    raw_df.loc[10, "speed"] = np.nan
    raw_df.loc[15, "altitude"] = np.nan
    raw_df.loc[20, "gyro_z"] = np.nan

    processed = preprocess_gps_data(raw_df)
    assert not processed[list(GPS_ENGINEERED_FEATURES + IMU_ENGINEERED_FEATURES)].isna().any().any()


def test_invalid_timestamps_and_schema_errors() -> None:
    """Invalid timestamps, missing columns, and invalid types raise clear ValueErrors."""
    valid_df = generate_gps_data(num_points=20, scenario="normal", seed=1)

    bad_ts_df = valid_df.copy()
    bad_ts_df.loc[3, "timestamp"] = "not-a-valid-timestamp"
    with pytest.raises(ValueError, match="Invalid timestamp"):
        preprocess_gps_data(bad_ts_df)

    missing_ts_df = valid_df.copy()
    missing_ts_df.loc[0, "timestamp"] = None
    with pytest.raises(ValueError, match="timestamp"):
        preprocess_gps_data(missing_ts_df)

    missing_col_df = valid_df.drop(columns=["heading"])
    with pytest.raises(ValueError, match="Missing required GPS columns"):
        preprocess_gps_data(missing_col_df)

    bad_num_df = valid_df.copy()
    bad_num_df["latitude"] = bad_num_df["latitude"].astype(object)
    bad_num_df.loc[2, "latitude"] = "abc"
    with pytest.raises(ValueError, match="Non-numeric values"):
        preprocess_gps_data(bad_num_df)


def test_load_generated_sample_csvs() -> None:
    """Verify generated sample CSV files in data/sample/ load and preprocess cleanly."""
    sample_file = SAMPLE_DIR / "simulated_teleportation.csv"
    if sample_file.exists():
        raw = load_gps_csv(sample_file)
        processed = load_and_preprocess_csv(sample_file)
        assert len(processed) == len(raw)
        assert (processed["data_source"] == "SIMULATED").all()
        assert processed["distance_m"].max() > 1_000.0
