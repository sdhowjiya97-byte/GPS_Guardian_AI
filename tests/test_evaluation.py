"""Unit tests for detection evaluation and performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.detector import combine_detections, train_isolation_forest
from src.evaluation import (
    compute_binary_metrics,
    evaluate_all_scenarios,
    evaluate_detections,
    evaluate_events,
    format_confusion_matrix_summary,
    format_display_metrics,
)
from src.preprocessing import preprocess_gps_data


@pytest.fixture(scope="module")
def scenario_results() -> dict[str, pd.DataFrame]:
    """Run the full pipeline across all 4 synthetic scenarios without leaking labels."""
    normal_train = preprocess_gps_data(generate_gps_data(num_points=500, scenario="normal", seed=101))
    bundle = train_isolation_forest(normal_train, contamination=0.02, random_state=42)

    scenarios = {
        "Normal": "normal",
        "Teleportation": "teleportation",
        "Drift": "drift",
        "Sensor mismatch": "sensor_mismatch",
    }
    return {
        label: combine_detections(
            preprocess_gps_data(generate_gps_data(num_points=150, scenario=key, seed=42)),
            bundle=bundle,
        )
        for label, key in scenarios.items()
    }


def test_exact_confusion_matrix_and_classification_metrics() -> None:
    """Verify TN, FP, FN, TP, accuracy, precision, recall, and F1 against hand-calculated values."""
    # Ground truth: 4 normal (0), 4 spoofed (1)
    # Predictions:  3 TN, 1 FP, 1 FN, 3 TP -> acc=6/8=0.75, prec=3/4=0.75, rec=3/4=0.75, f1=0.75
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])

    metrics = compute_binary_metrics(
        y_true=y_true,
        y_pred=y_pred,
        detector_name="Test Detector",
        scenario_name="UnitTest",
        unscored_rows=1,
    )

    assert metrics["evaluated_rows"] == 8
    assert metrics["unscored_rows"] == 1
    assert metrics["tn"] == 3
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 3
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 0.75
    assert metrics["f1_score"] == 0.75


def test_separate_evaluation_of_rule_ml_and_combined() -> None:
    """Rule-based, Isolation Forest, and Combined detectors are scored separately."""
    # Row 0 is unscored; rows 1..4 are scored with distinct rule vs ML outcomes
    df = pd.DataFrame(
        {
            "is_spoofed": [0, 0, 0, 1, 1],
            "has_previous_fix": [False, True, True, True, True],
            "is_scored": [False, True, True, True, True],
            "rule_scored": [False, True, True, True, True],
            "ml_scored": [False, True, True, True, True],
            "rule_alert": pd.Series([pd.NA, False, True, True, False], dtype="boolean"),
            "ml_anomaly": pd.Series([pd.NA, False, False, True, True], dtype="boolean"),
            "risk_level": ["UNSCORED", "LOW", "MEDIUM", "HIGH", "MEDIUM"],
        }
    )

    eval_df = evaluate_detections(df, scenario_name="SyntheticCheck")
    assert len(eval_df) == 3
    assert (eval_df["evaluated_rows"] == 4).all()
    assert (eval_df["unscored_rows"] == 1).all()

    by_det = eval_df.set_index("detector")
    # Rule-based on rows 1..4: y_true=[0,0,1,1], y_pred=[0,1,1,0] -> TN=1, FP=1, FN=1, TP=1
    assert (by_det.loc["Rule-Based Detection", ["tn", "fp", "fn", "tp"]].tolist()) == [1, 1, 1, 1]
    # Isolation Forest on rows 1..4: y_true=[0,0,1,1], y_pred=[0,0,1,1] -> TN=2, FP=0, FN=0, TP=2
    assert (by_det.loc["Isolation Forest (ML)", ["tn", "fp", "fn", "tp"]].tolist()) == [2, 0, 0, 2]
    # Combined (MEDIUM/HIGH) on rows 1..4: y_true=[0,0,1,1], y_pred=[0,1,1,1] -> TN=1, FP=1, FN=0, TP=2
    assert (by_det.loc["Combined (Rule + ML)", ["tn", "fp", "fn", "tp"]].tolist()) == [1, 1, 0, 2]


def test_first_row_unscored_is_excluded_not_silently_normal() -> None:
    """Unscored first row must be excluded from evaluation rather than counted as normal."""
    # Even if row 0 is labeled is_spoofed=1, it is unscored and must NOT count as FN or TN
    df = pd.DataFrame(
        {
            "is_spoofed": [1, 0, 1],
            "has_previous_fix": [False, True, True],
            "is_scored": [False, True, True],
            "rule_scored": [False, True, True],
            "ml_scored": [False, True, True],
            "rule_alert": pd.Series([pd.NA, False, True], dtype="boolean"),
            "ml_anomaly": pd.Series([pd.NA, False, True], dtype="boolean"),
            "risk_level": ["UNSCORED", "LOW", "HIGH"],
        }
    )
    eval_df = evaluate_detections(df, scenario_name="FirstRowCheck")
    assert (eval_df["evaluated_rows"] == 2).all()
    assert (eval_df["unscored_rows"] == 1).all()
    assert (eval_df["fn"] == 0).all()
    assert (eval_df["accuracy"] == 1.0).all()

    # All-unscored DataFrame must fail rather than report misleading metrics
    only_unscored = df.iloc[[0]].copy()
    with pytest.raises(ValueError, match="No scored rows remain"):
        evaluate_detections(only_unscored)


def test_normal_data_false_positives_and_attack_scenario_metrics(
    scenario_results: dict[str, pd.DataFrame],
) -> None:
    """Verify normal false positive rate stays low and attack scenarios are evaluated cleanly."""
    all_eval = evaluate_all_scenarios(scenario_results)
    scen_df = all_eval["scenario_metrics"]
    overall_df = all_eval["overall_metrics"]

    # Every 150-row scenario excludes row 0 -> 149 evaluated rows, 1 unscored row
    assert (scen_df["evaluated_rows"] == 149).all()
    assert (scen_df["unscored_rows"] == 1).all()

    # Normal scenario: Rule-based has 0 false positives; ML has very few false positives
    norm_rows = scen_df[scen_df["scenario"] == "Normal"].set_index("detector")
    assert norm_rows.loc["Rule-Based Detection", "fp"] == 0
    assert norm_rows.loc["Isolation Forest (ML)", "fp"] <= 5

    # Drift and Sensor mismatch achieve strong recall in Combined mode
    drift_comb = scen_df[
        (scen_df["scenario"] == "Drift") & (scen_df["detector"] == "Combined (Rule + ML)")
    ].iloc[0]
    sensor_comb = scen_df[
        (scen_df["scenario"] == "Sensor mismatch")
        & (scen_df["detector"] == "Combined (Rule + ML)")
    ].iloc[0]
    tele_comb = scen_df[
        (scen_df["scenario"] == "Teleportation")
        & (scen_df["detector"] == "Combined (Rule + ML)")
    ].iloc[0]

    assert drift_comb["recall"] > 0.90
    assert sensor_comb["recall"] > 0.95
    assert tele_comb["tp"] >= 1

    # Overall evaluation pools 4 * 149 = 596 evaluated rows and 4 unscored rows
    assert (overall_df["evaluated_rows"] == 596).all()
    assert (overall_df["unscored_rows"] == 4).all()

    cm_summary = format_confusion_matrix_summary(overall_df)
    assert set(["tn", "fp", "fn", "tp"]).issubset(cm_summary.columns)


def test_missing_or_invalid_ground_truth_labels_raise_value_error(
    scenario_results: dict[str, pd.DataFrame],
) -> None:
    """Missing, NaN, or non-binary is_spoofed labels raise clear ValueErrors."""
    valid_df = scenario_results["Normal"].copy()

    no_label_df = valid_df.drop(columns=["is_spoofed"])
    with pytest.raises(ValueError, match="is_spoofed"):
        evaluate_detections(no_label_df)

    nan_label_df = valid_df.copy()
    nan_label_df.loc[5, "is_spoofed"] = np.nan
    with pytest.raises(ValueError, match="Missing values"):
        evaluate_detections(nan_label_df)

    bad_value_df = valid_df.copy()
    bad_value_df.loc[5, "is_spoofed"] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        evaluate_detections(bad_value_df)

    text_label_df = valid_df.copy()
    text_label_df["is_spoofed"] = text_label_df["is_spoofed"].astype(object)
    text_label_df.loc[5, "is_spoofed"] = "spoof"
    with pytest.raises(ValueError, match="non-numeric"):
        evaluate_detections(text_label_df)


def test_undefined_metrics_and_false_alarm_rate_on_normal_only(
    scenario_results: dict[str, pd.DataFrame],
) -> None:
    """Normal-only scenarios report None/N/A for undefined metrics and valid FP rate."""
    eval_df = evaluate_detections(scenario_results["Normal"], scenario_name="Normal")
    assert (eval_df["evaluation_level"] == "row_level").all()

    by_det = eval_df.set_index("detector")
    rule = by_det.loc["Rule-Based Detection"]
    assert pd.isna(rule["precision"])
    assert pd.isna(rule["recall"])
    assert pd.isna(rule["f1_score"])
    assert pd.isna(rule["roc_auc"])
    assert pd.isna(rule["pr_auc"])
    assert rule["fp"] == 0
    assert rule["fp_rate"] == 0.0
    assert rule["false_alarms_per_hour"] == 0.0

    display_df = format_display_metrics(eval_df)
    assert display_df.loc[display_df["detector"] == "Rule-Based Detection", "precision"].iloc[0] == "N/A"
    assert display_df.loc[display_df["detector"] == "Rule-Based Detection", "recall"].iloc[0] == "N/A"
    assert display_df.loc[display_df["detector"] == "Rule-Based Detection", "f1_score"].iloc[0] == "N/A"


def test_roc_auc_pr_auc_and_false_alarms_per_hour() -> None:
    """Verify ROC-AUC, PR-AUC, FP rate, and false alarms per hour against known arrays."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    y_score = np.array([10.0, 20.0, 30.0, 60.0, 40.0, 70.0, 80.0, 90.0])

    # 4 normal rows over 0.5 hours, 1 FP -> 2.0 false alarms/hour, fp_rate = 0.25
    metrics = compute_binary_metrics(
        y_true=y_true,
        y_pred=y_pred,
        detector_name="RankTest",
        y_score=y_score,
        normal_duration_hours=0.5,
    )
    assert metrics["fp_rate"] == 0.25
    assert metrics["false_alarms_per_hour"] == 2.0
    assert metrics["roc_auc"] is not None and metrics["roc_auc"] > 0.90
    assert metrics["pr_auc"] is not None and metrics["pr_auc"] > 0.90


def test_event_level_evaluation_and_detection_latency() -> None:
    """Event-level evaluation computes event_recall and latency from attack onset separately."""
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-15T09:00:00Z", periods=8, freq="1s").strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "is_spoofed": [0, 0, 1, 1, 1, 0, 1, 1],
            "has_previous_fix": [False, True, True, True, True, True, True, True],
            "is_scored": [False, True, True, True, True, True, True, True],
            "rule_scored": [False, True, True, True, True, True, True, True],
            "ml_scored": [False, True, True, True, True, True, True, True],
            # Event 1 (idx 2..4): detected at idx 4 -> latency 2.0s; Event 2 (idx 6..7): missed
            "rule_alert": pd.Series([pd.NA, False, False, False, True, False, False, False], dtype="boolean"),
            # Both events detected at onset -> latency 0.0s
            "ml_anomaly": pd.Series([pd.NA, False, True, False, False, False, True, False], dtype="boolean"),
            "risk_level": ["UNSCORED", "LOW", "MEDIUM", "LOW", "MEDIUM", "LOW", "MEDIUM", "LOW"],
        }
    )

    ev_df = evaluate_events(df, scenario_name="TwoEvents")
    assert (ev_df["evaluation_level"] == "event_level").all()
    by_det = ev_df.set_index("detector")

    assert by_det.loc["Rule-Based Detection", "total_attack_events"] == 2
    assert by_det.loc["Rule-Based Detection", "detected_attack_events"] == 1
    assert by_det.loc["Rule-Based Detection", "event_recall"] == 0.5
    assert by_det.loc["Rule-Based Detection", "detection_latency_s"] == 2.0

    assert by_det.loc["Isolation Forest (ML)", "event_recall"] == 1.0
    assert by_det.loc["Isolation Forest (ML)", "detection_latency_s"] == 0.0
