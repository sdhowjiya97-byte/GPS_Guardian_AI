"""
Evaluation and performance metrics for GPS Guardian AI detectors.

Calculates standard binary classification metrics (Accuracy, Precision, Recall,
F1-score, False Positive Rate, False Alarms/Hour, ROC-AUC, PR-AUC, and
TN/FP/FN/TP confusion matrix counts) against the ground-truth ``is_spoofed``
simulation label, separately for:
1. Rule-based detection (``rule_alert``)
2. Isolation Forest detection (``ml_anomaly``)
3. Combined detection (``risk_level`` in {"MEDIUM", "HIGH"})

Undefined metrics:
    When a denominator is mathematically zero (for example Precision, Recall,
    and F1 on a normal-only scenario with zero actual spoofed samples, or
    ROC-AUC / PR-AUC when only one class is present), metrics are returned as
    ``None`` (rendered as ``"N/A"`` via ``format_display_metrics``) rather than
    a misleading ``0.0``.

Row-level vs. Event-level evaluation:
    - Row-level tables include ``evaluation_level = "row_level"``.
    - Event-level tables include ``evaluation_level = "event_level"`` and group
      contiguous runs of ``is_spoofed == 1`` into distinct attack events to
      measure ``event_recall`` and ``detection_latency_s`` from attack onset.

First-row / unscored handling:
    Rows marked unscored (e.g., row 0 without a previous GPS fix, where
    ``is_scored == False``, ``risk_level == "UNSCORED"``, or prediction is NA)
    are explicitly excluded from metric computation rather than silently counted
    as normal predictions.

IMPORTANT DISCLAIMER:
    These metrics evaluate **synthetic simulation scenarios** only and do NOT
    prove real-world GNSS spoofing detection accuracy. Evaluation metrics are
    strictly separate from anomaly scores and risk scores, and must never be
    fed back into model training or label leakage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

DETECTOR_LABELS = {
    "rule_based": "Rule-Based Detection",
    "isolation_forest": "Isolation Forest (ML)",
    "combined": "Combined (Rule + ML)",
}


def _validate_ground_truth(series: pd.Series) -> np.ndarray:
    """Validate that ground-truth ``is_spoofed`` contains only binary 0/1 values."""
    if series.isna().any():
        raise ValueError("Missing values found in ground-truth 'is_spoofed' column.")

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=int)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValueError("Invalid non-numeric values found in 'is_spoofed' column.")

    unique_vals = set(numeric.unique().tolist())
    if not unique_vals.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"Ground-truth 'is_spoofed' must contain only 0 and 1, found: {sorted(unique_vals)}"
        )
    return numeric.to_numpy(dtype=int)


def _scored_row_mask(df: pd.DataFrame) -> np.ndarray:
    """
    Identify rows eligible for evaluation (excludes unscored rows without a previous fix).
    """
    mask = np.ones(len(df), dtype=bool)
    if "is_scored" in df.columns:
        mask &= df["is_scored"].fillna(False).to_numpy(dtype=bool)
    if "has_previous_fix" in df.columns:
        mask &= df["has_previous_fix"].fillna(False).to_numpy(dtype=bool)
    if "risk_level" in df.columns:
        mask &= (df["risk_level"].astype(str) != "UNSCORED").to_numpy(dtype=bool)
    if "ml_scored" in df.columns:
        mask &= df["ml_scored"].fillna(False).to_numpy(dtype=bool)
    if "rule_scored" in df.columns:
        mask &= df["rule_scored"].fillna(False).to_numpy(dtype=bool)
    return mask


def _compute_normal_duration_hours(df: pd.DataFrame, y_true: np.ndarray) -> float | None:
    """
    Estimate total observed duration (in hours) across scored normal rows.

    Uses ``time_diff_s`` when available; falls back to positive diffs of parsed
    ``timestamp``. Returns ``None`` when timing information is unavailable or zero.
    """
    normal_mask = y_true == 0
    if not np.any(normal_mask):
        return None

    if "time_diff_s" in df.columns:
        dt = pd.to_numeric(df["time_diff_s"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        total_s = float(np.sum(np.clip(dt[normal_mask], 0.0, None)))
        return total_s / 3600.0 if total_s > 0.0 else None

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if ts.notna().sum() >= 2:
            dt = ts.diff().dt.total_seconds().fillna(0.0).to_numpy(dtype=float)
            total_s = float(np.sum(np.clip(dt[normal_mask], 0.0, None)))
            return total_s / 3600.0 if total_s > 0.0 else None

    return None


def _safe_ranking_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray | None,
) -> tuple[float | None, float | None]:
    """Compute ROC-AUC and PR-AUC (average precision) when both classes are present."""
    if y_score is None:
        return None, None
    scores = np.asarray(y_score, dtype=float)
    if len(scores) != len(y_true) or not np.all(np.isfinite(scores)):
        return None, None
    if len(np.unique(y_true)) < 2:
        return None, None
    return (
        round(float(roc_auc_score(y_true, scores)), 4),
        round(float(average_precision_score(y_true, scores)), 4),
    )


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    detector_name: str,
    scenario_name: str = "overall",
    unscored_rows: int = 0,
    y_score: np.ndarray | pd.Series | None = None,
    normal_duration_hours: float | None = None,
) -> dict[str, Any]:
    """
    Compute row-level classification and research metrics.

    Mathematically undefined metrics (e.g., Precision when TP+FP=0, Recall when
    TP+FN=0, F1 when actual_spoofed=0, ROC-AUC/PR-AUC on single-class data) are
    returned as ``None`` rather than misleading ``0.0``.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    if len(y_t) == 0:
        raise ValueError(f"No scored rows available to evaluate '{detector_name}'.")
    if len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred lengths must match.")

    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    actual_normal = int(tn + fp)
    actual_spoofed = int(tp + fn)

    precision: float | None = (
        round(float(tp / (tp + fp)), 4) if (tp + fp) > 0 else None
    )
    recall: float | None = (
        round(float(tp / (tp + fn)), 4) if (tp + fn) > 0 else None
    )

    if actual_spoofed == 0:
        f1: float | None = None
    elif (tp + fp) == 0 or tp == 0:
        f1 = 0.0
    else:
        f1 = round(float(2.0 * tp / (2.0 * tp + fp + fn)), 4)

    fp_rate: float | None = (
        round(float(fp / actual_normal), 4) if actual_normal > 0 else None
    )
    false_alarms_per_hour: float | None = (
        round(float(fp / normal_duration_hours), 2)
        if (normal_duration_hours is not None and normal_duration_hours > 0.0)
        else None
    )

    roc_auc, pr_auc = _safe_ranking_metrics(
        y_t, np.asarray(y_score, dtype=float) if y_score is not None else None
    )

    return {
        "evaluation_level": "row_level",
        "scenario": scenario_name,
        "detector": detector_name,
        "evaluated_rows": int(len(y_t)),
        "unscored_rows": int(unscored_rows),
        "actual_normal": actual_normal,
        "actual_spoofed": actual_spoofed,
        "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fp_rate": fp_rate,
        "false_alarms_per_hour": false_alarms_per_hour,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _extract_predictions(
    df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | None]]:
    """Extract binary 0/1 prediction arrays and optional continuous scores per detector."""
    preds: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray | None] = {}

    rule_scores: np.ndarray | None = None
    ml_scores: np.ndarray | None = None

    if "rule_risk_score" in df.columns:
        arr = pd.to_numeric(df["rule_risk_score"], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(arr)):
            rule_scores = arr

    if "ml_anomaly_score" in df.columns:
        arr = pd.to_numeric(df["ml_anomaly_score"], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(arr)):
            ml_scores = arr

    if "rule_alert" in df.columns:
        if df["rule_alert"].isna().any():
            raise ValueError("Found unscored/missing values in 'rule_alert' within scored rows.")
        preds["rule_based"] = df["rule_alert"].to_numpy(dtype=bool).astype(int)
        scores["rule_based"] = rule_scores

    if "ml_anomaly" in df.columns:
        if df["ml_anomaly"].isna().any():
            raise ValueError("Found unscored/missing values in 'ml_anomaly' within scored rows.")
        preds["isolation_forest"] = df["ml_anomaly"].to_numpy(dtype=bool).astype(int)
        scores["isolation_forest"] = ml_scores

    if "risk_level" in df.columns:
        levels = df["risk_level"].astype(str)
        if (levels == "UNSCORED").any():
            raise ValueError("Found 'UNSCORED' in 'risk_level' within scored rows.")
        valid_levels = {"LOW", "MEDIUM", "HIGH"}
        invalid = set(levels.unique()) - valid_levels
        if invalid:
            raise ValueError(f"Invalid risk_level values found: {sorted(invalid)}")
        preds["combined"] = levels.isin(["MEDIUM", "HIGH"]).to_numpy(dtype=int)
        if rule_scores is not None and ml_scores is not None:
            scores["combined"] = 0.5 * rule_scores + 0.5 * ml_scores
        else:
            scores["combined"] = None

    if not preds:
        raise ValueError(
            "No detector output columns ('rule_alert', 'ml_anomaly', 'risk_level') found."
        )
    return preds, scores


def evaluate_detections(
    detected_df: pd.DataFrame,
    scenario_name: str = "overall",
) -> pd.DataFrame:
    """
    Evaluate rule-based, Isolation Forest, and combined detections at the **row level**.

    Unscored rows (e.g., row 0 without a previous GPS fix) are automatically
    excluded and reported in ``unscored_rows``.
    """
    if detected_df.empty:
        raise ValueError("Cannot evaluate an empty DataFrame.")
    if "is_spoofed" not in detected_df.columns:
        raise ValueError("Ground-truth column 'is_spoofed' is required for evaluation.")

    scored_mask = _scored_row_mask(detected_df)
    unscored_count = int((~scored_mask).sum())
    scored_df = detected_df.loc[scored_mask]

    if scored_df.empty:
        raise ValueError("No scored rows remain after excluding unscored rows.")

    y_true = _validate_ground_truth(scored_df["is_spoofed"])
    detector_preds, detector_scores = _extract_predictions(scored_df)
    normal_hours = _compute_normal_duration_hours(scored_df, y_true)

    rows = [
        compute_binary_metrics(
            y_true=y_true,
            y_pred=y_pred,
            detector_name=DETECTOR_LABELS.get(key, key),
            scenario_name=scenario_name,
            unscored_rows=unscored_count,
            y_score=detector_scores.get(key),
            normal_duration_hours=normal_hours,
        )
        for key, y_pred in detector_preds.items()
    ]
    return pd.DataFrame(rows)


def compute_event_metrics(
    scored_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    detector_name: str,
    scenario_name: str = "overall",
) -> dict[str, Any]:
    """
    Evaluate detection at the **event level** by grouping contiguous ``is_spoofed == 1`` runs.

    Returns ``event_recall`` and ``detection_latency_s`` (seconds from attack onset
    timestamp to first positive detection inside each detected attack event).
    """
    timestamps = (
        pd.to_datetime(scored_df["timestamp"], utc=True, errors="coerce")
        if "timestamp" in scored_df.columns
        else None
    )

    events: list[tuple[int, int]] = []
    in_event = False
    start_idx = 0
    for idx, label in enumerate(y_true):
        if label == 1 and not in_event:
            in_event = True
            start_idx = idx
        elif label == 0 and in_event:
            events.append((start_idx, idx))
            in_event = False
    if in_event:
        events.append((start_idx, len(y_true)))

    total_events = len(events)
    detected_events = 0
    latencies_s: list[float] = []

    for ev_start, ev_end in events:
        hits = np.flatnonzero(y_pred[ev_start:ev_end] == 1)
        if len(hits) > 0:
            detected_events += 1
            first_hit = ev_start + int(hits[0])
            if (
                timestamps is not None
                and pd.notna(timestamps.iloc[ev_start])
                and pd.notna(timestamps.iloc[first_hit])
            ):
                latencies_s.append(
                    float((timestamps.iloc[first_hit] - timestamps.iloc[ev_start]).total_seconds())
                )

    event_recall: float | None = (
        round(float(detected_events / total_events), 4) if total_events > 0 else None
    )
    median_latency: float | None = (
        round(float(np.median(latencies_s)), 2) if latencies_s else None
    )

    return {
        "evaluation_level": "event_level",
        "scenario": scenario_name,
        "detector": detector_name,
        "total_attack_events": int(total_events),
        "detected_attack_events": int(detected_events),
        "event_recall": event_recall,
        "detection_latency_s": median_latency,
    }


def evaluate_events(
    detected_df: pd.DataFrame,
    scenario_name: str = "overall",
) -> pd.DataFrame:
    """
    Evaluate rule-based, Isolation Forest, and combined detections at the **event level**.
    """
    if detected_df.empty:
        raise ValueError("Cannot evaluate an empty DataFrame.")
    if "is_spoofed" not in detected_df.columns:
        raise ValueError("Ground-truth column 'is_spoofed' is required for evaluation.")

    scored_mask = _scored_row_mask(detected_df)
    scored_df = detected_df.loc[scored_mask]
    if scored_df.empty:
        raise ValueError("No scored rows remain after excluding unscored rows.")

    y_true = _validate_ground_truth(scored_df["is_spoofed"])
    detector_preds, _ = _extract_predictions(scored_df)

    rows = [
        compute_event_metrics(
            scored_df=scored_df,
            y_true=y_true,
            y_pred=y_pred,
            detector_name=DETECTOR_LABELS.get(key, key),
            scenario_name=scenario_name,
        )
        for key, y_pred in detector_preds.items()
    ]
    return pd.DataFrame(rows)


def evaluate_all_scenarios(
    scenario_dfs: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    Evaluate multiple scenario DataFrames independently and combined overall.

    Returns
    -------
    dict[str, pandas.DataFrame]
        - ``"scenario_metrics"``: Row-level metrics per scenario and detector.
        - ``"overall_metrics"``: Row-level pooled metrics across all scenarios.
        - ``"event_metrics"``: Event-level metrics per scenario and detector.
    """
    if not scenario_dfs:
        raise ValueError("scenario_dfs cannot be empty.")

    scenario_tables: list[pd.DataFrame] = []
    event_tables: list[pd.DataFrame] = []
    combined_frames: list[pd.DataFrame] = []

    for scenario_name, df in scenario_dfs.items():
        scenario_tables.append(evaluate_detections(df, scenario_name=scenario_name))
        event_tables.append(evaluate_events(df, scenario_name=scenario_name))
        combined_frames.append(df)

    pooled_df = pd.concat(combined_frames, ignore_index=True)
    overall_table = evaluate_detections(pooled_df, scenario_name="Overall (All 4 Scenarios)")

    return {
        "scenario_metrics": pd.concat(scenario_tables, ignore_index=True),
        "overall_metrics": overall_table,
        "event_metrics": pd.concat(event_tables, ignore_index=True),
    }


def format_confusion_matrix_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean confusion matrix table (TN, FP, FN, TP) from an evaluation DataFrame."""
    cols = [
        "scenario",
        "detector",
        "evaluated_rows",
        "unscored_rows",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    return metrics_df[cols].copy()


def format_display_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of metrics with undefined ``None``/``NaN`` values displayed as ``'N/A'``."""
    out = metrics_df.copy()
    return out.astype(object).where(pd.notna(out), "N/A")
