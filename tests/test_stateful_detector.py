"""Unit tests for the experimental causal stateful trajectory anomaly detector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.data_splits import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    assert_disjoint_splits,
    build_research_splits,
)
from src.detector import combine_detections, train_isolation_forest
from src.preprocessing import preprocess_gps_data
from src.stateful_detector import (
    StatefulThresholds,
    combine_with_stateful,
    detect_stateful_trajectory,
)


def test_normal_driving_zero_false_positives_and_row0_unscored() -> None:
    """Normal simulated driving produces zero alerts and keeps Row 0 explicitly UNSCORED."""
    raw = generate_gps_data(num_points=150, scenario="normal", seed=201)
    proc = preprocess_gps_data(raw)
    res = detect_stateful_trajectory(proc)

    assert not res.loc[0, "stateful_scored"]
    assert pd.isna(res.loc[0, "stateful_alert"])
    assert pd.isna(res.loc[0, "stateful_score"])

    scored = res.loc[res["stateful_scored"]]
    assert not scored["stateful_alert"].any()
    assert scored["stateful_residual_m"].max() < 20.0


def test_teleportation_detects_jump_persistent_offset_and_recovers() -> None:
    """Stateful detector flags jump onset, persistent offset rows, AND recovers afterward."""
    raw = generate_gps_data(num_points=150, scenario="teleportation", seed=201)
    proc = preprocess_gps_data(raw)
    res = detect_stateful_trajectory(proc)

    scored = res.loc[res["stateful_scored"]]
    spoofed = scored[scored["is_spoofed"] == 1]
    post_attack = scored[scored.index > spoofed.index[-1] + 5]

    # Sudden jump AND sustained offset rows should all be caught
    assert spoofed["stateful_alert"].mean() > 0.95
    # After the vehicle returns to the true path, detector must recover cleanly
    assert not post_attack.empty
    assert not post_attack["stateful_alert"].any()


def test_reacquire_prevents_permanent_lock_in() -> None:
    """With reacquire_after_steps enabled, sustained plausible movement clears alerts."""
    raw = generate_gps_data(num_points=150, scenario="teleportation", seed=201)
    proc = preprocess_gps_data(raw)
    cfg = StatefulThresholds(reacquire_after_steps=8, max_plausible_reacquire_step_m=45.0)
    res = detect_stateful_trajectory(proc, thresholds=cfg)

    assert res["stateful_reasons"].str.contains("re-acquired", case=False).any()
    # Immediately after re-acquisition the state matches the plausible path so alerts clear
    reacq_idx = int(
        res.index[res["stateful_reasons"].str.contains("re-acquired", case=False)][0]
    )
    assert res.loc[reacq_idx + 1, "stateful_alert"] == False  # noqa: E712


def test_strict_causality_future_changes_do_not_affect_past() -> None:
    """Altering future rows (t > 60) must produce bit-identical outputs on rows 0..60."""
    raw_a = generate_gps_data(num_points=120, scenario="normal", seed=202)
    raw_b = raw_a.copy()
    # Inject a massive future teleportation jump starting at row 61
    raw_b.loc[61:, "latitude"] = raw_b.loc[61:, "latitude"] + 0.08
    raw_b.loc[61:, "longitude"] = raw_b.loc[61:, "longitude"] - 0.08
    raw_b.loc[61:, "altitude"] = raw_b.loc[61:, "altitude"] + 500.0

    out_a = detect_stateful_trajectory(raw_a)
    out_b = detect_stateful_trajectory(raw_b)

    cols = [
        "stateful_scored",
        "stateful_alert",
        "stateful_score",
        "stateful_residual_m",
        "stateful_alt_residual_m",
        "stateful_ema_residual_m",
        "stateful_reasons",
    ]
    pd.testing.assert_frame_equal(out_a.loc[:60, cols], out_b.loc[:60, cols])


def test_no_label_or_metadata_leakage() -> None:
    """Dropping or inverting ground-truth labels and scenario names must not change output."""
    raw = generate_gps_data(num_points=100, scenario="drift", seed=203)
    proc = preprocess_gps_data(raw)

    no_labels = proc.drop(
        columns=["is_spoofed", "attack_type", "simulation_scenario", "data_source", "is_simulated"]
    )
    flipped_labels = proc.copy()
    flipped_labels["is_spoofed"] = 1 - flipped_labels["is_spoofed"]
    flipped_labels["attack_type"] = "fake_override"
    flipped_labels["simulation_scenario"] = "normal"

    out_orig = detect_stateful_trajectory(proc)
    out_none = detect_stateful_trajectory(no_labels)
    out_flip = detect_stateful_trajectory(flipped_labels)

    cols = ["stateful_scored", "stateful_alert", "stateful_score", "stateful_residual_m"]
    pd.testing.assert_frame_equal(out_orig[cols], out_none[cols])
    pd.testing.assert_frame_equal(out_orig[cols], out_flip[cols])


def test_handles_zero_dt_and_non_finite_values() -> None:
    """Duplicate timestamps (dt=0) and NaN GPS rows stay unscored without crashing."""
    df = preprocess_gps_data(generate_gps_data(num_points=25, scenario="normal", seed=204))
    df.loc[5, "time_diff_s"] = 0.0
    df.loc[6, "latitude"] = np.nan

    res = detect_stateful_trajectory(df)
    assert not res.loc[0, "stateful_scored"]
    assert not res.loc[5, "stateful_scored"]
    assert not res.loc[6, "stateful_scored"]
    assert pd.isna(res.loc[5, "stateful_alert"])
    assert pd.isna(res.loc[6, "stateful_alert"])


def test_combine_with_stateful_preserves_existing_columns_and_split_isolation() -> None:
    """Hybrid wrapper preserves existing detector outputs and splits remain strictly disjoint."""
    splits = build_research_splits(
        train_num_points=120,
        eval_num_points=60,
        val_seeds=VALIDATION_SEEDS[:1],
        test_seeds=TEST_SEEDS[:1],
    )
    assert_disjoint_splits(
        [splits["manifest"]["train_seed"]],
        splits["manifest"]["val_seeds"],
        splits["manifest"]["test_seeds"],
    )

    bundle = train_isolation_forest(preprocess_gps_data(splits["train"]), random_state=42)
    val_df = preprocess_gps_data(splits["validation"][("teleportation", VALIDATION_SEEDS[0])])
    base = combine_detections(val_df, bundle)
    hybrid = combine_with_stateful(base)

    for col in ("rule_alert", "ml_anomaly", "risk_level", "stateful_alert", "hybrid_alert", "hybrid_risk_level"):
        assert col in hybrid.columns
    assert hybrid.loc[0, "hybrid_risk_level"] == "UNSCORED"
    pd.testing.assert_series_equal(base["rule_alert"], hybrid["rule_alert"])
    pd.testing.assert_series_equal(base["ml_anomaly"], hybrid["ml_anomaly"])


def test_missing_required_columns_and_empty_input() -> None:
    """Empty DataFrames and missing kinematic columns raise clear ValueErrors."""
    with pytest.raises(ValueError, match="empty"):
        detect_stateful_trajectory(pd.DataFrame())

    with pytest.raises(ValueError, match="Missing required column"):
        detect_stateful_trajectory(pd.DataFrame({"latitude": [37.7], "longitude": [-122.4]}))
