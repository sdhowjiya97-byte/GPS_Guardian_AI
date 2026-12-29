"""
Thin Starlette ASGI backend bridge for the GPS Guardian AI custom HUD frontend.

This module exposes JSON API endpoints backed directly by the existing
modules in ``src/`` without duplicating or modifying detection, preprocessing,
data generation, or evaluation logic.

IMPORTANT DISCLAIMERS:
- Built-in scenario feeds generate purely SIMULATED telemetry for software
  testing and educational demonstration; they do NOT prove real-world GNSS
  spoofing detection.
- Anomaly Risk Score (0-100) and ``ml_anomaly_score`` reflect alert severity /
  unusualness relative to normal baseline data—they are NOT detection accuracy
  and NOT calibrated attack probabilities.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.data_generator import VALID_SCENARIOS, generate_gps_data
from src.data_splits import TRAIN_NORMAL_SEED
from src.detector import (
    BASE_ML_FEATURES,
    DEFAULT_MODEL_PATH,
    RuleThresholds,
    combine_detections,
    load_isolation_forest_bundle,
    thresholds_to_dict,
    train_isolation_forest,
)
from src.evaluation import (
    evaluate_all_scenarios,
    evaluate_detections,
    format_confusion_matrix_summary,
)
from src.preprocessing import load_and_preprocess_csv, preprocess_gps_data

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
SAMPLE_NORMAL_CSV = SAMPLE_DIR / "simulated_normal.csv"
WEB_DIR = PROJECT_ROOT / "web"

SCENARIO_DISPLAY_NAMES = {
    "normal": "Normal",
    "teleportation": "Teleportation",
    "drift": "Drift",
    "sensor_mismatch": "Sensor mismatch",
}

_FULL_BUNDLE_CACHE: dict[str, Any] | None = None
_GPS_ONLY_BUNDLE_CACHE: dict[str, Any] | None = None


def _get_full_model_bundle() -> dict[str, Any]:
    """Load and cache the saved Isolation Forest bundle (or train from dedicated train seed)."""
    global _FULL_BUNDLE_CACHE
    if _FULL_BUNDLE_CACHE is None:
        if DEFAULT_MODEL_PATH.exists():
            _FULL_BUNDLE_CACHE = load_isolation_forest_bundle(DEFAULT_MODEL_PATH)
        else:
            normal_df = preprocess_gps_data(
                generate_gps_data(num_points=500, scenario="normal", seed=TRAIN_NORMAL_SEED)
            )
            bundle = train_isolation_forest(normal_df, contamination=0.02, random_state=42)
            bundle["data_seed"] = TRAIN_NORMAL_SEED
            _FULL_BUNDLE_CACHE = bundle
    return _FULL_BUNDLE_CACHE


def _get_gps_only_model_bundle() -> dict[str, Any]:
    """
    Train and cache a GPS-only Isolation Forest bundle for external CSVs without IMU.

    Uses the dedicated training split seed (TRAIN_NORMAL_SEED) rather than
    data/sample/simulated_normal.csv so fallback training never reuses evaluation samples.
    """
    global _GPS_ONLY_BUNDLE_CACHE
    if _GPS_ONLY_BUNDLE_CACHE is None:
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
        _GPS_ONLY_BUNDLE_CACHE = bundle
    return _GPS_ONLY_BUNDLE_CACHE


def _select_bundle(preprocessed_df: pd.DataFrame) -> tuple[dict[str, Any], bool]:
    """Choose the full GPS+IMU bundle when all features exist, else GPS-only bundle."""
    full_bundle = _get_full_model_bundle()
    if all(col in preprocessed_df.columns for col in full_bundle["feature_columns"]):
        return full_bundle, False
    return _get_gps_only_model_bundle(), True


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Pandas scalars and NaN/pd.NA values into strict JSON-safe primitives."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _parse_thresholds(raw_thresholds: dict[str, Any] | None) -> RuleThresholds:
    """Build a validated RuleThresholds instance from optional dictionary overrides."""
    defaults = RuleThresholds()
    if not raw_thresholds:
        return defaults
    if not isinstance(raw_thresholds, dict):
        raise ValueError("'thresholds' must be a JSON object.")

    valid_fields = set(thresholds_to_dict(defaults).keys())
    unknown = set(raw_thresholds.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown threshold parameter(s): {sorted(unknown)}")

    kwargs: dict[str, float] = {}
    for key in valid_fields:
        if key in raw_thresholds:
            val = float(raw_thresholds[key])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Threshold '{key}' must be a positive finite number.")
            kwargs[key] = val
    return RuleThresholds(**kwargs)


def _compute_anomaly_risk_score(scored_df: pd.DataFrame) -> tuple[float, str]:
    """
    Compute the 0-100 Anomaly Risk Score (severity/unusualness, NOT accuracy).

    Combines Rule Risk Score and Isolation Forest Anomaly Score per scored row,
    adding a consensus boost when both independent detectors flag the same row.
    """
    if scored_df.empty:
        return 0.0, "Unscored"

    rule_scores = pd.to_numeric(scored_df["rule_risk_score"], errors="coerce").fillna(0.0)
    ml_scores = pd.to_numeric(scored_df["ml_anomaly_score"], errors="coerce").fillna(0.0)
    both_flagged = (
        scored_df["rule_alert"].fillna(False).to_numpy(dtype=bool)
        & scored_df["ml_anomaly"].fillna(False).to_numpy(dtype=bool)
    )

    row_combined = 0.50 * rule_scores + 0.50 * ml_scores + np.where(both_flagged, 20.0, 0.0)
    peak_score = round(float(np.clip(np.max(row_combined), 0.0, 100.0)), 1)

    has_high = bool((scored_df["risk_level"] == "HIGH").any())
    has_rule_alert = bool(scored_df["rule_alert"].fillna(False).any())
    med_ratio = float((scored_df["risk_level"] == "MEDIUM").mean())

    if has_high or peak_score >= 70.0:
        return peak_score, "High Risk"
    if has_rule_alert or med_ratio > 0.10 or peak_score >= 45.0:
        return peak_score, "Medium Risk"
    return peak_score, "Low Risk"


def build_dashboard_payload(
    detected_df: pd.DataFrame,
    bundle: dict[str, Any],
    thresholds: RuleThresholds,
    *,
    scenario_key: str,
    scenario_label: str,
    seed: int | None,
    baseline_df: pd.DataFrame | None = None,
    used_gps_only: bool = False,
    source_name: str | None = None,
) -> dict[str, Any]:
    """
    Assemble a complete JSON-serializable dashboard payload from detected telemetry.
    """
    scored_df = detected_df[detected_df["is_scored"]]
    unscored_count = int((~detected_df["is_scored"]).sum())
    latest = detected_df.iloc[-1]

    high_cnt = int((scored_df["risk_level"] == "HIGH").sum())
    med_cnt = int((scored_df["risk_level"] == "MEDIUM").sum())
    low_cnt = int((scored_df["risk_level"] == "LOW").sum())
    alert_count = high_cnt + med_cnt

    rule_alert_count = int(scored_df["rule_alert"].sum()) if not scored_df.empty else 0
    ml_anomaly_count = int(scored_df["ml_anomaly"].sum()) if not scored_df.empty else 0

    peak_rule_score = (
        round(float(scored_df["rule_risk_score"].max()), 1) if not scored_df.empty else 0.0
    )
    peak_ml_score = (
        round(float(scored_df["ml_anomaly_score"].max()), 1) if not scored_df.empty else 0.0
    )

    anomaly_risk_score, anomaly_risk_level = _compute_anomaly_risk_score(scored_df)

    if high_cnt > 0:
        gps_status = "Spoofed"
    elif rule_alert_count > 0 or (len(scored_df) > 0 and (med_cnt / len(scored_df)) > 0.10):
        gps_status = "Warning"
    elif scored_df.empty:
        gps_status = "Initializing"
    else:
        gps_status = "Normal"

    is_simulated = bool(
        "data_source" in detected_df.columns
        and (detected_df["data_source"].astype(str) == "SIMULATED").all()
    )
    data_source_label = "SIMULATED" if is_simulated else "UPLOADED_CSV"
    monitoring_mode = "Simulated Monitoring" if is_simulated else "Uploaded Telemetry Analysis"

    # Threat banner summary (for the red alert card with radar sweep)
    flagged_df = scored_df[scored_df["risk_level"].isin(["HIGH", "MEDIUM"])]
    if not flagged_df.empty:
        # Pick the highest-severity row to summarize
        high_rows = flagged_df[flagged_df["risk_level"] == "HIGH"]
        rep_row = high_rows.iloc[0] if not high_rows.empty else flagged_df.iloc[0]
        banner_severity = "HIGH" if not high_rows.empty else "MEDIUM"
        max_dist = float(flagged_df["distance_m"].max()) if "distance_m" in flagged_df else 0.0
        if max_dist > 1000.0:
            summary_text = f"Unusual location jump detected ({max_dist / 1000.0:.1f} km step)"
        else:
            summary_text = str(rep_row["combined_reasons"])
        threat_banner = {
            "active": True,
            "severity": banner_severity,
            "headline": "Possible GPS Spoofing Detected!",
            "summary": summary_text,
            "rule_triggered": rule_alert_count > 0,
            "ml_triggered": ml_anomaly_count > 0,
            "peak_rule_risk_score": peak_rule_score,
            "peak_ml_anomaly_score": peak_ml_score,
            "blip_count": int(len(flagged_df)),
        }
    else:
        threat_banner = {
            "active": False,
            "severity": "LOW",
            "headline": "No GPS Spoofing Detected",
            "summary": "All scored telemetry points match normal kinematic and ML baselines.",
            "rule_triggered": False,
            "ml_triggered": False,
            "peak_rule_risk_score": peak_rule_score,
            "peak_ml_anomaly_score": peak_ml_score,
            "blip_count": 0,
        }

    # Sensor readings (convert m/s^2 -> g, deg/s -> rad/s) + last 24-point sparklines
    tail_df = detected_df.tail(24)
    if "accel_x" in detected_df.columns:
        accel_g_series = (
            pd.to_numeric(tail_df["accel_x"], errors="coerce").fillna(0.0).abs() / 9.81
        )
        latest_accel_g = round(float(abs(float(latest["accel_x"])) / 9.81), 3)
    else:
        accel_g_series = (
            pd.to_numeric(tail_df["abs_calculated_accel_mps2"], errors="coerce").fillna(0.0)
            / 9.81
        )
        latest_accel_g = round(float(float(latest["abs_calculated_accel_mps2"]) / 9.81), 3)

    if "gyro_z" in detected_df.columns:
        gyro_rad_series = np.radians(
            pd.to_numeric(tail_df["gyro_z"], errors="coerce").fillna(0.0).abs()
        )
        latest_gyro_rad = round(float(abs(np.radians(float(latest["gyro_z"])))), 3)
    else:
        gyro_rad_series = np.radians(
            pd.to_numeric(tail_df["abs_heading_change_deg"], errors="coerce").fillna(0.0)
        )
        latest_gyro_rad = round(float(abs(np.radians(float(latest["abs_heading_change_deg"])))), 3)

    compass_series = pd.to_numeric(tail_df["heading"], errors="coerce").fillna(0.0)

    sensors = {
        "status": "Live",
        "has_imu": "accel_x" in detected_df.columns and "gyro_z" in detected_df.columns,
        "accelerometer_g": latest_accel_g,
        "gyroscope_rad_s": latest_gyro_rad,
        "compass_deg": round(float(latest["heading"]), 1),
        "sparklines": {
            "accelerometer_g": [round(float(v), 4) for v in accel_g_series.tolist()],
            "gyroscope_rad_s": [round(float(v), 4) for v in gyro_rad_series.tolist()],
            "compass_deg": [round(float(v), 2) for v in compass_series.tolist()],
        },
    }

    # Map routes & per-point payload
    baseline_route = (
        [
            [round(float(r["latitude"]), 6), round(float(r["longitude"]), 6)]
            for _, r in baseline_df.iterrows()
        ]
        if baseline_df is not None and not baseline_df.empty
        else []
    )
    reported_route = [
        [round(float(r["latitude"]), 6), round(float(r["longitude"]), 6)]
        for _, r in detected_df.iterrows()
    ]

    points_payload: list[dict[str, Any]] = []
    for idx, row in detected_df.iterrows():
        point_dict: dict[str, Any] = {
            "index": int(idx),
            "timestamp": str(row["timestamp"]),
            "latitude": round(float(row["latitude"]), 6),
            "longitude": round(float(row["longitude"]), 6),
            "altitude": round(float(row["altitude"]), 2),
            "speed_mps": round(float(row["speed"]), 3),
            "speed_kmh": round(float(row["speed"]) * 3.6, 1),
            "calculated_speed_mps": round(float(row["calculated_speed_mps"]), 3),
            "heading": round(float(row["heading"]), 2),
            "distance_m": round(float(row["distance_m"]), 2),
            "is_scored": bool(row["is_scored"]),
            "rule_scored": bool(row["rule_scored"]),
            "rule_alert": _json_safe(row["rule_alert"]),
            "rule_risk_score": _json_safe(row["rule_risk_score"]),
            "rule_reasons": str(row["rule_reasons"]),
            "ml_scored": bool(row["ml_scored"]),
            "ml_prediction": int(row["ml_prediction"]),
            "ml_anomaly": _json_safe(row["ml_anomaly"]),
            "ml_anomaly_score": _json_safe(row["ml_anomaly_score"]),
            "risk_level": str(row["risk_level"]),
            "combined_reasons": str(row["combined_reasons"]),
        }
        if "is_spoofed" in detected_df.columns:
            point_dict["is_spoofed"] = _json_safe(row["is_spoofed"])
        if "attack_type" in detected_df.columns:
            point_dict["attack_type"] = str(row["attack_type"])
        points_payload.append(point_dict)

    # Movement analysis wave chart arrays
    movement_analysis = {
        "timestamps": [str(ts) for ts in detected_df["timestamp"].tolist()],
        "speed_kmh": [round(float(v) * 3.6, 2) for v in detected_df["speed"].tolist()],
        "calculated_speed_kmh": [
            round(float(v) * 3.6, 2) for v in detected_df["calculated_speed_mps"].tolist()
        ],
        "acceleration_mps2": [
            round(float(v), 3) for v in detected_df["abs_calculated_accel_mps2"].tolist()
        ],
        "rule_risk_score": [_json_safe(v) for v in detected_df["rule_risk_score"].tolist()],
        "ml_anomaly_score": [_json_safe(v) for v in detected_df["ml_anomaly_score"].tolist()],
        "risk_level": [str(v) for v in detected_df["risk_level"].tolist()],
        "is_scored": [bool(v) for v in detected_df["is_scored"].tolist()],
    }

    # Recent activity feed (prioritize latest normal + flagged transitions + Row 0 unscored)
    recent_activity: list[dict[str, Any]] = []
    if not flagged_df.empty:
        # Take up to 2 recent normal/flagged points + latest point for crisp timeline
        sample_indices = sorted(
            set(
                [0]
                + [int(flagged_df.index[0]), int(flagged_df.index[-1])]
                + [int(detected_df.index[-1])]
            )
        )
    else:
        n_rows = len(detected_df)
        sample_indices = sorted(set([0, max(1, n_rows // 2), n_rows - 1]))

    for row_idx in sample_indices[-5:]:
        r = detected_df.iloc[row_idx]
        rl = str(r["risk_level"])
        if rl == "UNSCORED":
            act_status = "unscored"
            msg = "Initial GPS fix recorded (UNSCORED — no prior fix)"
        elif rl == "HIGH":
            act_status = "threat"
            msg = str(r["rule_reasons"]) if bool(r["rule_alert"]) else "Isolation Forest anomaly detected"
        elif rl == "MEDIUM":
            act_status = "warning"
            msg = str(r["combined_reasons"])
        else:
            act_status = "normal"
            msg = "Normal movement verified"
        recent_activity.append(
            {
                "timestamp": str(r["timestamp"]),
                "status": act_status,
                "risk_level": rl,
                "message": msg,
            }
        )

    # Full alert log (scored MEDIUM/HIGH rows, newest first)
    alerts_list = [
        p for p in reversed(points_payload) if p["is_scored"] and p["risk_level"] in ("HIGH", "MEDIUM")
    ]

    # Optional synthetic evaluation metrics when ground truth is present
    evaluation_payload: dict[str, Any] | None = None
    if "is_spoofed" in detected_df.columns and not detected_df["is_spoofed"].isna().any():
        try:
            eval_df = evaluate_detections(detected_df, scenario_name=scenario_label)
            cm_df = format_confusion_matrix_summary(eval_df)
            evaluation_payload = {
                "disclaimer": "Synthetic ground-truth evaluation on scored rows only; NOT real-world GNSS accuracy.",
                "metrics": [_json_safe(rec) for rec in eval_df.to_dict(orient="records")],
                "confusion_matrices": [_json_safe(rec) for rec in cm_df.to_dict(orient="records")],
            }
        except ValueError:
            evaluation_payload = None

    return _json_safe(
        {
            "meta": {
                "data_source": data_source_label,
                "source_name": source_name or f"simulated_{scenario_key}",
                "is_simulated": is_simulated,
                "scenario": scenario_key,
                "scenario_label": scenario_label,
                "num_points": int(len(detected_df)),
                "seed": seed,
                "used_gps_only_model": used_gps_only,
                "system_status": "System Online",
                "monitoring_mode": monitoring_mode,
                "disclaimer": (
                    "All built-in data is SIMULATED for software testing and education only "
                    "and does NOT prove real-world GNSS spoofing detection."
                ),
                "score_disclaimer": (
                    "Anomaly Risk Score (0-100) and ml_anomaly_score reflect alert severity / "
                    "unusualness only—they are NOT detection accuracy or attack probability."
                ),
            },
            "kpis": {
                "latitude": round(float(latest["latitude"]), 4),
                "longitude": round(float(latest["longitude"]), 4),
                "timestamp": str(latest["timestamp"]),
                "speed_mps": round(float(latest["speed"]), 2),
                "speed_kmh": int(round(float(latest["speed"]) * 3.6)),
                "heading_deg": round(float(latest["heading"]), 1),
                "altitude_m": round(float(latest["altitude"]), 1),
                "gps_status": gps_status,
                "ai_monitor_status": "Active",
                "ai_model_type": str(bundle.get("model_type", "IsolationForest")),
                "ai_feature_count": int(len(bundle.get("feature_columns", []))),
                "anomaly_risk_score": anomaly_risk_score,
                "anomaly_risk_level": anomaly_risk_level,
                "total_rows": int(len(detected_df)),
                "scored_rows": int(len(scored_df)),
                "unscored_rows": unscored_count,
                "alert_count": alert_count,
                "high_risk_count": high_cnt,
                "medium_risk_count": med_cnt,
                "low_risk_count": low_cnt,
                "rule_alert_count": rule_alert_count,
                "ml_anomaly_count": ml_anomaly_count,
            },
            "threat_banner": threat_banner,
            "sensors": sensors,
            "map": {
                "center": [
                    round(float(detected_df["latitude"].mean()), 6),
                    round(float(detected_df["longitude"].mean()), 6),
                ],
                "baseline_route": baseline_route,
                "reported_route": reported_route,
                "points": points_payload,
            },
            "movement_analysis": movement_analysis,
            "recent_activity": recent_activity,
            "alerts": alerts_list,
            "evaluation": evaluation_payload,
            "thresholds": thresholds_to_dict(thresholds),
            "model_info": {
                "model_type": str(bundle.get("model_type", "IsolationForest")),
                "contamination": float(bundle.get("contamination", 0.02)),
                "random_state": int(bundle.get("random_state", 42)),
                "feature_columns": list(bundle.get("feature_columns", [])),
            },
        }
    )


def run_simulated_dashboard(
    scenario: str = "teleportation",
    num_points: int = 150,
    seed: int = 42,
    thresholds: RuleThresholds | None = None,
) -> dict[str, Any]:
    """Generate simulated baseline + attack telemetry and return full dashboard JSON."""
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"Invalid scenario '{scenario}'. Choose from: {VALID_SCENARIOS}.")
    if num_points < 10 or num_points > 1000:
        raise ValueError("num_points must be between 10 and 1000.")

    active_thresholds = thresholds or RuleThresholds()
    baseline_raw = generate_gps_data(num_points=num_points, scenario="normal", seed=seed)
    attack_raw = generate_gps_data(num_points=num_points, scenario=scenario, seed=seed)  # type: ignore[arg-type]

    baseline_proc = preprocess_gps_data(baseline_raw)
    attack_proc = preprocess_gps_data(attack_raw)
    bundle, used_gps_only = _select_bundle(attack_proc)
    detected = combine_detections(attack_proc, bundle=bundle, thresholds=active_thresholds)

    return build_dashboard_payload(
        detected_df=detected,
        bundle=bundle,
        thresholds=active_thresholds,
        scenario_key=scenario,
        scenario_label=SCENARIO_DISPLAY_NAMES.get(scenario, scenario),
        seed=seed,
        baseline_df=baseline_proc,
        used_gps_only=used_gps_only,
    )


async def api_health(_request: Request) -> JSONResponse:
    """Health check endpoint confirming ASGI bridge and model availability."""
    bundle = _get_full_model_bundle()
    return JSONResponse(
        {
            "status": "ok",
            "system": "GPS Guardian AI",
            "system_status": "System Online",
            "monitoring_mode": "Simulated Monitoring",
            "model_type": str(bundle.get("model_type", "IsolationForest")),
            "feature_count": int(len(bundle.get("feature_columns", []))),
        }
    )


async def api_dashboard(request: Request) -> JSONResponse:
    """GET dashboard payload for a simulated scenario, point count, and seed."""
    params = request.query_params
    scenario = params.get("scenario", "teleportation")
    try:
        num_points = int(params.get("num_points", "150"))
        seed = int(params.get("seed", "42"))
        payload = run_simulated_dashboard(
            scenario=scenario,
            num_points=num_points,
            seed=seed,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(_json_safe(payload))


async def api_simulate(request: Request) -> JSONResponse:
    """POST simulation parameters and optional RuleThresholds overrides."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"error": "JSON body must be an object."}, status_code=400)

    try:
        scenario = str(body.get("scenario", "teleportation"))
        num_points = int(body.get("num_points", 150))
        seed = int(body.get("seed", 42))
        thresholds = _parse_thresholds(body.get("thresholds"))
        payload = run_simulated_dashboard(
            scenario=scenario,
            num_points=num_points,
            seed=seed,
            thresholds=thresholds,
        )
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    return JSONResponse(_json_safe(payload))


async def api_upload(request: Request) -> JSONResponse:
    """POST an external or simulated CSV file and run preprocessing + detection."""
    content_type = request.headers.get("content-type", "")
    filename = "uploaded.csv"

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None:
                return JSONResponse(
                    {"error": "Missing 'file' field in multipart form upload."},
                    status_code=400,
                )
            filename = getattr(upload, "filename", "uploaded.csv") or "uploaded.csv"
            raw_bytes = await upload.read()
            if not raw_bytes:
                raise ValueError("Uploaded CSV file is empty.")
            raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            body = await request.json()
            if not isinstance(body, dict) or "csv_text" not in body:
                raise ValueError("Expected multipart 'file' upload or JSON with 'csv_text'.")
            filename = str(body.get("filename", "uploaded.csv"))
            csv_text = str(body["csv_text"])
            if not csv_text.strip():
                raise ValueError("Uploaded CSV text is empty.")
            raw_df = pd.read_csv(io.StringIO(csv_text))

        if raw_df.empty:
            raise ValueError("Uploaded CSV contains headers but zero telemetry rows.")

        preprocessed = preprocess_gps_data(raw_df)
        bundle, used_gps_only = _select_bundle(preprocessed)
        detected = combine_detections(preprocessed, bundle=bundle)

        payload = build_dashboard_payload(
            detected_df=detected,
            bundle=bundle,
            thresholds=RuleThresholds(),
            scenario_key="uploaded",
            scenario_label=f"Uploaded ({filename})",
            seed=None,
            baseline_df=None,
            used_gps_only=used_gps_only,
            source_name=filename,
        )
        return JSONResponse(_json_safe(payload))
    except (ValueError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        return JSONResponse({"error": f"Invalid CSV file: {exc}"}, status_code=400)


async def api_scenarios_summary(request: Request) -> JSONResponse:
    """GET scenario-wise and overall synthetic evaluation metrics across all 4 scenarios."""
    params = request.query_params
    try:
        num_points = int(params.get("num_points", "150"))
        seed = int(params.get("seed", "42"))
        if num_points < 10 or num_points > 1000:
            raise ValueError("num_points must be between 10 and 1000.")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    bundle = _get_full_model_bundle()
    scenario_dfs: dict[str, pd.DataFrame] = {}
    for key, label in SCENARIO_DISPLAY_NAMES.items():
        raw = generate_gps_data(num_points=num_points, scenario=key, seed=seed)  # type: ignore[arg-type]
        proc = preprocess_gps_data(raw)
        scenario_dfs[label] = combine_detections(proc, bundle=bundle)

    eval_out = evaluate_all_scenarios(scenario_dfs)
    scenario_metrics = eval_out["scenario_metrics"]
    overall_metrics = eval_out["overall_metrics"]

    return JSONResponse(
        _json_safe(
            {
                "disclaimer": (
                    "Metrics below evaluate synthetic simulated scenarios on scored rows only "
                    "(Row 0 excluded); they do NOT prove real-world GNSS spoofing accuracy."
                ),
                "num_points": num_points,
                "seed": seed,
                "overall_metrics": overall_metrics.to_dict(orient="records"),
                "scenario_metrics": scenario_metrics.to_dict(orient="records"),
                "overall_confusion_matrices": format_confusion_matrix_summary(
                    overall_metrics
                ).to_dict(orient="records"),
                "scenario_confusion_matrices": format_confusion_matrix_summary(
                    scenario_metrics
                ).to_dict(orient="records"),
            }
        )
    )


async def api_export_csv(request: Request) -> Response:
    """Download simulated raw telemetry or detection results as a CSV attachment."""
    params = request.query_params
    scenario = params.get("scenario", "teleportation")
    kind = params.get("kind", "detected")
    try:
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario '{scenario}'.")
        if kind not in ("raw", "detected"):
            raise ValueError("Query parameter 'kind' must be 'raw' or 'detected'.")
        num_points = int(params.get("num_points", "150"))
        seed = int(params.get("seed", "42"))
        if num_points < 10 or num_points > 1000:
            raise ValueError("num_points must be between 10 and 1000.")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    raw_df = generate_gps_data(num_points=num_points, scenario=scenario, seed=seed)  # type: ignore[arg-type]
    if kind == "raw":
        csv_bytes = raw_df.to_csv(index=False).encode("utf-8")
        filename = f"simulated_{scenario}_n{num_points}_seed{seed}.csv"
    else:
        proc_df = preprocess_gps_data(raw_df)
        bundle, _ = _select_bundle(proc_df)
        detected_df = combine_detections(proc_df, bundle=bundle)
        csv_bytes = detected_df.to_csv(index=False).encode("utf-8")
        filename = f"detected_{scenario}_n{num_points}_seed{seed}.csv"

    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def root_status(_request: Request) -> JSONResponse:
    """Fallback root endpoint before Step 2 installs static HTML/CSS/JS in web/."""
    return JSONResponse(
        {
            "system": "GPS Guardian AI — Backend API Bridge (Step 1)",
            "status": "online",
            "endpoints": [
                "/api/health",
                "/api/dashboard",
                "/api/simulate",
                "/api/upload",
                "/api/scenarios/summary",
                "/api/export/csv",
            ],
        }
    )


routes: list[Any] = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/dashboard", api_dashboard, methods=["GET"]),
    Route("/api/simulate", api_simulate, methods=["POST"]),
    Route("/api/upload", api_upload, methods=["POST"]),
    Route("/api/scenarios/summary", api_scenarios_summary, methods=["GET"]),
    Route("/api/export/csv", api_export_csv, methods=["GET"]),
]

if (WEB_DIR / "index.html").exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="web"))
else:
    routes.append(Route("/", root_status, methods=["GET"]))

app = Starlette(debug=False, routes=routes)
