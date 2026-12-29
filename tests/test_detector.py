"""Unit tests for rule-based and Isolation Forest GPS spoofing detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.detector import (
    FORBIDDEN_LABEL_COLUMNS,
    RuleThresholds,
    combine_detections,
    detect_rule_based,
    load_isolation_forest_bundle,
    predict_isolation_forest,
    save_isolation_forest_bundle,
    select_ml_feature_columns,
    train_isolation_forest,
)
from src.preprocessing import preprocess_gps_data


@pytest.fixture(scope="module")
def trained_bundle() -> dict:
    """Train an Isolation Forest bundle on normal simulated driving telemetry."""
    normal_raw = generate_gps_data(num_points=400, scenario="normal", seed=101)
    normal_proc = preprocess_gps_data(normal_raw)
    return train_isolation_forest(normal_proc, contamination=0.02, random_state=42)


def test_rule_based_detection_independently_across_scenarios() -> None:
    """Rule-based detector marks row 0 unscored, stays quiet on normal data, and catches attacks."""
    normal_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario="normal", seed=42))
    normal_rules = detect_rule_based(normal_df)
    assert not normal_rules.loc[0, "rule_scored"]
    assert pd.isna(normal_rules.loc[0, "rule_alert"])

    scored_norm = normal_rules.loc[normal_rules["rule_scored"]]
    assert not scored_norm["rule_alert"].any()
    assert (scored_norm["rule_risk_score"] == 0.0).all()
    assert (scored_norm["rule_reasons"] == "None").all()

    for scenario in ("teleportation", "drift", "sensor_mismatch"):
        attack_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario=scenario, seed=42))
        attack_rules = detect_rule_based(attack_df)
        spoofed_mask = attack_rules["is_spoofed"] == 1
        assert attack_rules.loc[spoofed_mask, "rule_alert"].any(), f"Rules missed {scenario}"
        assert attack_rules.loc[spoofed_mask, "rule_risk_score"].max() > 0.0


def test_rule_thresholds_are_configurable() -> None:
    """Custom RuleThresholds change rule sensitivity as expected."""
    normal_df = preprocess_gps_data(generate_gps_data(num_points=80, scenario="normal", seed=42))
    strict = RuleThresholds(max_step_distance_m=5.0, max_gps_speed_mps=5.0)
    strict_res = detect_rule_based(normal_df, thresholds=strict)
    assert strict_res["rule_alert"].any()


def test_isolation_forest_independently_on_normal_and_attacks(trained_bundle: dict) -> None:
    """Isolation Forest marks row 0 unscored, stays mostly normal on normal data, and flags attacks."""
    normal_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario="normal", seed=42))
    norm_pred = predict_isolation_forest(normal_df, trained_bundle)

    # Row 0 has no previous GPS fix and must be explicitly marked unscored (not silently normal)
    assert not norm_pred.loc[0, "ml_scored"]
    assert norm_pred.loc[0, "ml_prediction"] == 0
    assert pd.isna(norm_pred.loc[0, "ml_anomaly"])
    assert pd.isna(norm_pred.loc[0, "ml_anomaly_score"])

    scored_norm = norm_pred.loc[norm_pred["ml_scored"]]
    assert set(scored_norm["ml_prediction"]).issubset({-1, 1})
    assert (scored_norm["ml_anomaly"] == (scored_norm["ml_prediction"] == -1)).all()
    assert (
        (scored_norm["ml_anomaly_score"] >= 0.0) & (scored_norm["ml_anomaly_score"] <= 100.0)
    ).all()
    # Most normal points should not be flagged as anomalies
    assert scored_norm["ml_anomaly"].mean() < 0.10

    for scenario in ("teleportation", "drift", "sensor_mismatch"):
        attack_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario=scenario, seed=42))
        attack_pred = predict_isolation_forest(attack_df, trained_bundle)
        spoofed = (attack_pred["is_spoofed"] == 1) & attack_pred["ml_scored"]
        assert attack_pred.loc[spoofed, "ml_anomaly"].any(), f"ML missed {scenario}"
        assert (
            attack_pred.loc[spoofed, "ml_anomaly_score"].mean()
            > scored_norm["ml_anomaly_score"].mean()
        )


def test_combined_detections_keep_both_results_and_assign_risk_levels(trained_bundle: dict) -> None:
    """Combined output preserves individual columns, marks row 0 UNSCORED, and assigns LOW/MEDIUM/HIGH."""
    normal_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario="normal", seed=42))
    norm_combined = combine_detections(normal_df, trained_bundle)

    expected_cols = {
        "rule_scored",
        "rule_alert",
        "rule_reasons",
        "rule_risk_score",
        "ml_scored",
        "ml_anomaly",
        "ml_anomaly_score",
        "ml_prediction",
        "is_scored",
        "risk_level",
        "combined_reasons",
    }
    assert expected_cols.issubset(set(norm_combined.columns))
    assert norm_combined.loc[0, "risk_level"] == "UNSCORED"
    assert not norm_combined.loc[0, "is_scored"]

    scored_norm = norm_combined.loc[norm_combined["is_scored"]]
    assert set(scored_norm["risk_level"]).issubset({"LOW", "MEDIUM", "HIGH"})
    assert (scored_norm["risk_level"] == "LOW").mean() > 0.90

    for scenario in ("teleportation", "drift", "sensor_mismatch"):
        attack_df = preprocess_gps_data(generate_gps_data(num_points=150, scenario=scenario, seed=42))
        combined = combine_detections(attack_df, trained_bundle)
        spoofed = combined["is_spoofed"] == 1
        assert (combined.loc[spoofed, "risk_level"] == "HIGH").any(), (
            f"Expected HIGH risk alerts for {scenario}"
        )
        assert not combined["combined_reasons"].isna().any()


def test_save_and_load_isolation_forest_bundle(tmp_path, trained_bundle: dict) -> None:
    """Saved Joblib bundle reloads cleanly and produces identical predictions."""
    model_path = tmp_path / "test_iforest.joblib"
    saved_path = save_isolation_forest_bundle(trained_bundle, model_path)
    assert saved_path.exists()

    reloaded = load_isolation_forest_bundle(saved_path)
    test_df = preprocess_gps_data(generate_gps_data(num_points=60, scenario="teleportation", seed=9))

    pred_orig = predict_isolation_forest(test_df, trained_bundle)
    pred_loaded = predict_isolation_forest(test_df, reloaded)

    pd.testing.assert_series_equal(pred_orig["ml_prediction"], pred_loaded["ml_prediction"])
    pd.testing.assert_series_equal(pred_orig["ml_anomaly_score"], pred_loaded["ml_anomaly_score"])


def test_handles_missing_and_infinite_feature_values(trained_bundle: dict) -> None:
    """Missing (NaN) and infinite (inf/-inf) feature values are handled without crashing."""
    df = preprocess_gps_data(generate_gps_data(num_points=50, scenario="normal", seed=12))
    df.loc[5, "distance_m"] = np.nan
    df.loc[6, "calculated_speed_mps"] = np.inf
    df.loc[7, "abs_speed_diff_mps"] = -np.inf
    df.loc[8, "yaw_rate_mismatch_dps"] = np.nan

    res = combine_detections(df, trained_bundle)
    scored_res = res.loc[res["is_scored"]]
    assert not scored_res["rule_risk_score"].isna().any()
    assert not scored_res["ml_anomaly_score"].isna().any()
    assert np.isfinite(scored_res["ml_anomaly_score"]).all()
    assert np.isfinite(scored_res["rule_risk_score"]).all()


def test_label_columns_are_never_used_as_ml_features(trained_bundle: dict) -> None:
    """Confirm label/metadata columns are excluded from ML features and blocked if forced."""
    df = preprocess_gps_data(generate_gps_data(num_points=60, scenario="teleportation", seed=42))
    selected = select_ml_feature_columns(df)
    assert set(selected).isdisjoint(FORBIDDEN_LABEL_COLUMNS)
    assert set(trained_bundle["feature_columns"]).isdisjoint(FORBIDDEN_LABEL_COLUMNS)

    # Attempting to train on spoofed rows must fail
    with pytest.raises(ValueError, match="ONLY on normal data"):
        train_isolation_forest(df)

    # Attempting to pass a label column explicitly must fail
    normal_df = preprocess_gps_data(generate_gps_data(num_points=60, scenario="normal", seed=42))
    with pytest.raises(ValueError, match="Forbidden label columns"):
        train_isolation_forest(normal_df, feature_columns=["distance_m", "is_spoofed"])
