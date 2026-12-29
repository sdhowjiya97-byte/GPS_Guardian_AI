"""
Rule-based and Isolation Forest spoofing detection engine for GPS Guardian AI.

This module keeps two detection paradigms strictly separate before combining
them for operator visibility:
1. Rule-Based Detection: deterministic threshold checks on physical kinematics
   and GPS-vs-IMU consistency.
2. Isolation Forest ML Detection: unsupervised anomaly detection trained ONLY
   on normal simulated telemetry (never using ground-truth labels as inputs).

First-row / missing-previous-fix handling:
- Rows without a previous GPS fix (``has_previous_fix == False`` or
  ``time_diff_s <= 0``) have placeholder movement features and are explicitly
  marked as UNSCORED rather than silently classified as normal.

IMPORTANT DISCLAIMERS:
- Simulated telemetry and detections here are for software testing and education
  only and do NOT prove real-world GNSS spoofing detection performance.
- ``ml_anomaly_score`` (and combined risk levels) reflect how unusual a sample
  appears compared to normal training data — they are NOT detection accuracy and
  NOT calibrated attack probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.preprocessing import IMU_ENGINEERED_FEATURES

# Default path for saving/loading the trained Isolation Forest bundle
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "isolation_forest_bundle.joblib"

# Core location-invariant features used by Isolation Forest (never raw lat/lon or labels)
BASE_ML_FEATURES = (
    "distance_m",
    "calculated_speed_mps",
    "abs_calculated_accel_mps2",
    "abs_heading_change_deg",
    "bearing_heading_diff_deg",
    "abs_speed_diff_mps",
    "speed_mismatch_ratio",
    "altitude_change_m",
    "altitude_rate_mps",
    "rolling_distance_mean_5",
    "rolling_speed_diff_mean_5",
)

# Optional IMU-based features added when inertial columns are present in the DataFrame
IMU_ML_FEATURES = (
    "accel_x_mismatch_mps2",
    "yaw_rate_mismatch_dps",
    "lateral_accel_mismatch_mps2",
    "imu_accel_magnitude",
    "imu_gyro_magnitude",
)

# Label and metadata columns that must NEVER enter the ML feature matrix
FORBIDDEN_LABEL_COLUMNS = frozenset(
    {
        "timestamp",
        "data_source",
        "is_simulated",
        "simulation_scenario",
        "is_spoofed",
        "attack_type",
        "has_previous_fix",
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
)


@dataclass
class RuleThresholds:
    """
    Configurable physical and sensor-consistency thresholds for rule-based detection.

    Attributes
    ----------
    max_step_distance_m : float
        Maximum plausible single-step distance (meters) before flagging a jump.
    max_gps_speed_mps : float
        Maximum plausible GPS-derived vehicle speed (m/s; 60 m/s = 216 km/h).
    max_calculated_accel_mps2 : float
        Maximum plausible GPS-derived acceleration magnitude (m/s^2).
    max_speed_mismatch_mps : float
        Max allowed |calculated_speed_mps - reported speed| (m/s) on a single row.
    max_rolling_speed_diff_mps : float
        Max allowed 5-sample rolling mean of speed mismatch (m/s) to catch gradual drift.
    max_bearing_heading_diff_deg : float
        Max allowed disagreement (degrees) between movement bearing and reported heading.
    max_yaw_rate_mismatch_dps : float
        Max allowed |GPS yaw rate - gyroscope yaw rate| (deg/s) for IMU consistency.
    max_accel_x_mismatch_mps2 : float
        Max allowed |GPS longitudinal accel - accel_x| (m/s^2) for IMU consistency.
    max_lateral_accel_mismatch_mps2 : float
        Max allowed |expected lateral accel - accel_y| (m/s^2) for IMU consistency.
    """

    max_step_distance_m: float = 100.0
    max_gps_speed_mps: float = 60.0
    max_calculated_accel_mps2: float = 15.0
    max_speed_mismatch_mps: float = 6.0
    max_rolling_speed_diff_mps: float = 4.5
    max_bearing_heading_diff_deg: float = 25.0
    max_yaw_rate_mismatch_dps: float = 4.5
    max_accel_x_mismatch_mps2: float = 1.4
    max_lateral_accel_mismatch_mps2: float = 2.0


def _get_scored_mask(df: pd.DataFrame) -> np.ndarray:
    """
    Identify rows that have a valid previous GPS fix for movement-based scoring.

    Rows without a previous fix (row 0 or zero/negative time_diff_s) are
    explicitly excluded from movement scoring so placeholder zeros are not
    misclassified as normal or anomalous.
    """
    if "has_previous_fix" in df.columns:
        return df["has_previous_fix"].fillna(False).to_numpy(dtype=bool)
    if "time_diff_s" in df.columns:
        dt = pd.to_numeric(df["time_diff_s"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return dt > 0.0
    mask = np.ones(len(df), dtype=bool)
    if len(df) > 0:
        mask[0] = False
    return mask


def _safe_series(df: pd.DataFrame, column: str, default: float = 0.0) -> np.ndarray:
    """Extract a numeric column safely, replacing NaN/inf with a safe default."""
    if column not in df.columns:
        return np.full(len(df), default, dtype=float)
    arr = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float, copy=True)
    return np.where(np.isfinite(arr), arr, default)


def detect_rule_based(
    df: pd.DataFrame,
    thresholds: RuleThresholds | None = None,
) -> pd.DataFrame:
    """
    Run deterministic rule-based GPS spoofing checks independently of ML.

    Rows without a previous GPS fix are marked ``rule_scored = False``,
    ``rule_alert = pd.NA``, and ``rule_risk_score = np.nan`` instead of being
    silently treated as normal.
    """
    if df.empty:
        raise ValueError("Cannot run rule-based detection on an empty DataFrame.")

    cfg = thresholds or RuleThresholds()
    result = df.copy()
    n = len(result)
    scored_mask = _get_scored_mask(result)

    distance_m = _safe_series(result, "distance_m")
    calc_speed = _safe_series(result, "calculated_speed_mps")
    abs_accel = _safe_series(result, "abs_calculated_accel_mps2")
    abs_speed_diff = _safe_series(result, "abs_speed_diff_mps")
    rolling_speed_diff = _safe_series(result, "rolling_speed_diff_mean_5")
    bearing_diff = _safe_series(result, "bearing_heading_diff_deg")

    has_imu = all(
        col in result.columns
        for col in ("yaw_rate_mismatch_dps", "accel_x_mismatch_mps2", "lateral_accel_mismatch_mps2")
    )
    yaw_mismatch = _safe_series(result, "yaw_rate_mismatch_dps")
    accel_x_mismatch = _safe_series(result, "accel_x_mismatch_mps2")
    lat_accel_mismatch = _safe_series(result, "lateral_accel_mismatch_mps2")

    rule_specs: list[tuple[np.ndarray, str, float]] = [
        (
            (distance_m > cfg.max_step_distance_m) | (calc_speed > cfg.max_gps_speed_mps),
            "Impossible GPS speed or sudden distance jump",
            45.0,
        ),
        (
            abs_accel > cfg.max_calculated_accel_mps2,
            "Unusual GPS-derived acceleration spike",
            25.0,
        ),
        (
            abs_speed_diff > cfg.max_speed_mismatch_mps,
            "Calculated vs reported GPS speed mismatch",
            25.0,
        ),
        (
            rolling_speed_diff > cfg.max_rolling_speed_diff_mps,
            "Sustained GPS drift (rolling speed mismatch)",
            30.0,
        ),
        (
            bearing_diff > cfg.max_bearing_heading_diff_deg,
            "GPS heading disagrees with movement bearing",
            20.0,
        ),
    ]

    if has_imu:
        imu_conflict = (
            (yaw_mismatch > cfg.max_yaw_rate_mismatch_dps)
            | (accel_x_mismatch > cfg.max_accel_x_mismatch_mps2)
            | (lat_accel_mismatch > cfg.max_lateral_accel_mismatch_mps2)
        )
        rule_specs.append(
            (imu_conflict, "GPS movement conflicts with IMU accelerometer/gyroscope", 40.0)
        )

    rule_risk_score = np.zeros(n, dtype=float)
    reasons_per_row: list[list[str]] = [[] for _ in range(n)]

    for mask, label, weight in rule_specs:
        active = mask & scored_mask
        rule_risk_score = np.where(active, rule_risk_score + weight, rule_risk_score)
        for idx in np.flatnonzero(active):
            reasons_per_row[idx].append(label)

    rule_risk_score = np.clip(np.round(rule_risk_score, 2), 0.0, 100.0)
    rule_alert_series = pd.Series(
        [len(reasons_per_row[i]) > 0 if scored_mask[i] else pd.NA for i in range(n)],
        index=result.index,
        dtype="boolean",
    )
    rule_risk_score = np.where(scored_mask, rule_risk_score, np.nan)
    rule_reasons = [
        ("; ".join(reasons_per_row[i]) if reasons_per_row[i] else "None")
        if scored_mask[i]
        else "Unscored (no previous GPS fix)"
        for i in range(n)
    ]

    result["rule_scored"] = scored_mask
    result["rule_alert"] = rule_alert_series
    result["rule_reasons"] = rule_reasons
    result["rule_risk_score"] = rule_risk_score
    return result


def select_ml_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Choose engineered numerical ML feature columns present in ``df``.

    Explicitly blocks any ground-truth label or metadata columns.
    """
    candidates = list(BASE_ML_FEATURES)
    if all(col in df.columns for col in IMU_ENGINEERED_FEATURES):
        candidates.extend(IMU_ML_FEATURES)

    selected = [col for col in candidates if col in df.columns]
    if not selected:
        raise ValueError(
            "No engineered ML feature columns found. Run preprocess_gps_data() first."
        )

    leaked = set(selected).intersection(FORBIDDEN_LABEL_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden label columns cannot be used as ML features: {sorted(leaked)}")

    return selected


def _prepare_feature_matrix(
    df: pd.DataFrame,
    feature_columns: list[str],
    fill_medians: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Build a finite float NumPy matrix from ``feature_columns``.

    Converts inf/-inf to NaN and fills missing values using training medians
    (or column medians during training, falling back to 0.0 if a column is all NaN).
    """
    leaked = set(feature_columns).intersection(FORBIDDEN_LABEL_COLUMNS)
    if leaked:
        raise ValueError(f"Forbidden label columns detected in ML features: {sorted(leaked)}")

    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required ML feature columns: {missing_cols}")

    feat_df = df[feature_columns].apply(pd.to_numeric, errors="coerce").copy()
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)

    computed_medians: dict[str, float] = {}
    for col in feature_columns:
        if fill_medians is not None and col in fill_medians:
            fill_val = float(fill_medians[col])
        else:
            median_val = feat_df[col].median(skipna=True)
            fill_val = float(median_val) if pd.notna(median_val) else 0.0
        computed_medians[col] = fill_val
        feat_df[col] = feat_df[col].fillna(fill_val)

    return feat_df.to_numpy(dtype=float), computed_medians


def train_isolation_forest(
    normal_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    contamination: float = 0.02,
    n_estimators: int = 150,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train an Isolation Forest anomaly detector using ONLY normal GPS data.

    Rows without a previous GPS fix are excluded from training so placeholder
    zeros on row 0 do not distort normal baseline statistics.
    """
    if normal_df.empty:
        raise ValueError("Cannot train Isolation Forest on an empty DataFrame.")

    if "is_spoofed" in normal_df.columns and (normal_df["is_spoofed"] == 1).any():
        raise ValueError(
            "Isolation Forest must be trained ONLY on normal data (found rows with is_spoofed == 1)."
        )

    scored_mask = _get_scored_mask(normal_df)
    train_subset = normal_df.loc[scored_mask]
    if train_subset.empty:
        raise ValueError("No scored rows (with previous GPS fix) available for training.")

    cols = feature_columns if feature_columns is not None else select_ml_feature_columns(train_subset)
    X_raw, fill_medians = _prepare_feature_matrix(train_subset, cols)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X_scaled)

    train_decisions = model.decision_function(X_scaled)

    return {
        "model_type": "IsolationForest",
        "model": model,
        "scaler": scaler,
        "feature_columns": list(cols),
        "fill_medians": fill_medians,
        "contamination": float(contamination),
        "random_state": int(random_state),
        "train_decision_min": float(np.min(train_decisions)),
        "train_decision_max": float(np.max(train_decisions)),
    }


def save_isolation_forest_bundle(
    bundle: dict[str, Any],
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Save a trained Isolation Forest bundle to disk with Joblib."""
    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    return target


def load_isolation_forest_bundle(
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Load a previously saved Isolation Forest bundle using Joblib."""
    target = Path(model_path)
    if not target.exists():
        raise FileNotFoundError(f"Saved Isolation Forest bundle not found: {target}")
    bundle = joblib.load(target)
    if not isinstance(bundle, dict) or "model" not in bundle or "scaler" not in bundle:
        raise ValueError(f"Invalid model bundle format in: {target}")
    return bundle


def predict_isolation_forest(
    df: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """
    Run Isolation Forest anomaly prediction on preprocessed GPS telemetry.

    Rows without a previous GPS fix are marked ``ml_scored = False``,
    ``ml_prediction = 0`` (unscored), ``ml_anomaly = pd.NA``, and
    ``ml_anomaly_score = np.nan`` instead of being silently treated as normal.

    NOTE: ``ml_anomaly_score`` (0–100) is NOT detection accuracy and NOT an
    attack probability.
    """
    if df.empty:
        raise ValueError("Cannot predict on an empty DataFrame.")

    feature_columns: list[str] = bundle["feature_columns"]
    fill_medians: dict[str, float] = bundle["fill_medians"]
    scaler: StandardScaler = bundle["scaler"]
    model: IsolationForest = bundle["model"]

    n = len(df)
    scored_mask = _get_scored_mask(df)

    predictions = np.zeros(n, dtype=int)  # 0 = unscored, 1 = normal, -1 = anomaly
    anomaly_scores = np.full(n, np.nan, dtype=float)
    anomaly_flags: list[Any] = [pd.NA] * n

    if scored_mask.any():
        scored_df = df.loc[scored_mask]
        X_raw, _ = _prepare_feature_matrix(scored_df, feature_columns, fill_medians=fill_medians)
        X_scaled = scaler.transform(X_raw)

        decision_scores = model.decision_function(X_scaled)
        preds = model.predict(X_scaled).astype(int)
        scores = np.round(np.clip((0.25 - decision_scores) / 0.50 * 100.0, 0.0, 100.0), 2)

        scored_positions = np.flatnonzero(scored_mask)
        for pos, pred_val, score_val in zip(scored_positions, preds, scores):
            predictions[pos] = int(pred_val)
            anomaly_scores[pos] = float(score_val)
            anomaly_flags[pos] = bool(pred_val == -1)

    result = df.copy()
    result["ml_scored"] = scored_mask
    result["ml_prediction"] = predictions
    result["ml_anomaly"] = pd.Series(anomaly_flags, index=result.index, dtype="boolean")
    result["ml_anomaly_score"] = anomaly_scores
    return result


def combine_detections(
    df: pd.DataFrame,
    bundle: dict[str, Any],
    thresholds: RuleThresholds | None = None,
) -> pd.DataFrame:
    """
    Run rule-based checks and Isolation Forest independently, then summarize both.

    Preserves every individual column and marks rows without a previous GPS fix
    as ``is_scored = False`` and ``risk_level = "UNSCORED"``.

    NOTE: ``risk_level`` and scores indicate alert severity only, NOT model accuracy.
    """
    with_rules = detect_rule_based(df, thresholds=thresholds)
    with_both = predict_isolation_forest(with_rules, bundle=bundle)

    is_scored = (
        with_both["rule_scored"].to_numpy(dtype=bool)
        & with_both["ml_scored"].to_numpy(dtype=bool)
    )
    rule_alert = with_both["rule_alert"]
    rule_score = with_both["rule_risk_score"].to_numpy(dtype=float)
    ml_anomaly = with_both["ml_anomaly"]
    ml_score = with_both["ml_anomaly_score"].to_numpy(dtype=float)
    rule_reasons = with_both["rule_reasons"].tolist()

    risk_levels: list[str] = []
    combined_reasons: list[str] = []

    for i in range(len(with_both)):
        if not is_scored[i]:
            risk_levels.append("UNSCORED")
            combined_reasons.append(
                "Unscored: no previous GPS fix available for movement-based detection"
            )
            continue

        r_flag = bool(rule_alert.iloc[i])
        m_flag = bool(ml_anomaly.iloc[i])
        r_reason = str(rule_reasons[i])

        if (r_flag and m_flag) or (rule_score[i] >= 60.0):
            risk_levels.append("HIGH")
        elif r_flag or m_flag:
            risk_levels.append("MEDIUM")
        else:
            risk_levels.append("LOW")

        if r_flag and m_flag:
            combined_reasons.append(
                f"Rule violation ({r_reason}) + Isolation Forest anomaly (score {ml_score[i]:.1f}/100)"
            )
        elif r_flag:
            combined_reasons.append(
                f"Rule violation ({r_reason}); Isolation Forest within normal baseline (score {ml_score[i]:.1f}/100)"
            )
        elif m_flag:
            combined_reasons.append(
                f"Isolation Forest anomaly (score {ml_score[i]:.1f}/100); no hard rule thresholds breached"
            )
        else:
            combined_reasons.append("No rule violations and ML features within normal baseline")

    with_both["is_scored"] = is_scored
    with_both["risk_level"] = risk_levels
    with_both["combined_reasons"] = combined_reasons
    return with_both


def thresholds_to_dict(thresholds: RuleThresholds | None = None) -> dict[str, float]:
    """Return RuleThresholds values as a plain dictionary for logging or config display."""
    return asdict(thresholds or RuleThresholds())
