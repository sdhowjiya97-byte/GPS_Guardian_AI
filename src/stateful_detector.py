"""
Experimental causal stateful trajectory anomaly detector for GPS Guardian AI.

Maintains a strictly causal dead-reckoning estimate of expected vehicle motion
using historical GPS positions and (when available) IMU accelerometer/gyroscope
readings. Designed to detect both:
1. Sudden position jumps (teleportation onset), AND
2. Persistent position offsets (rows that remain shifted far from the trusted
   predicted trajectory even when step-to-step motion looks locally smooth).

STRICT CAUSALITY & NO-LEAKAGE GUARANTEES:
- At step ``i``, only observations ``0..i`` are ever read. Future rows are
  never accessed.
- Ground-truth labels, scenario names, and attack metadata columns
  (``is_spoofed``, ``attack_type``, ``simulation_scenario``, ``data_source``,
  ``is_simulated``) are NEVER read as detector inputs.
- Rows without a valid previous GPS fix (Row 0 or ``time_diff_s <= 0``) are
  explicitly marked ``stateful_scored = False``, ``stateful_alert = pd.NA``,
  ``stateful_score = np.nan``.

IMPORTANT DISCLAIMER:
    This experimental module is evaluated strictly on synthetic (SIMULATED)
    telemetry. It does NOT claim validation against real-world GNSS spoofing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import haversine_distance_m

EARTH_RADIUS_METERS = 6_371_000.0


@dataclass
class StatefulThresholds:
    """
    Configurable thresholds for the causal stateful trajectory detector.

    Attributes
    ----------
    jump_threshold_m : float
        Horizontal innovation residual (meters) above which a row is flagged as
        a jump or persistent offset from the trusted predicted trajectory.
    alt_jump_threshold_m : float
        Vertical altitude innovation residual (meters) above which a row is
        flagged.
    persistent_ema_threshold_m : float
        Exponential moving average residual threshold (meters) to catch sustained
        moderate divergence.
    ema_alpha : float
        Smoothing factor in (0, 1] for the residual EMA.
    position_gain : float
        Filter gain in (0, 1] blending trusted observation into the state when
        the row is NOT alerted (higher = faster tracking of normal curves/noise).
    velocity_gain : float
        Filter gain in (0, 1] updating trusted speed/heading on normal rows.
    alt_gain : float
        Filter gain in (0, 1] updating trusted altitude on normal rows.
    reacquire_after_steps : int
        If > 0, re-anchor the trusted state after this many consecutive alerted
        steps whose own step-to-step movement is internally plausible (avoids
        permanent lock-in after an extended legitimate outage/reroute).
        Set to 0 to disable automatic re-anchoring.
    max_plausible_reacquire_step_m : float
        Maximum step distance (meters) between consecutive alerted observations
        to count toward legitimate re-acquisition.
    max_alert_drift_growth_mps : float
        Uncertainty growth rate (m/s) added to the residual tolerance while
        coasting purely on dead reckoning during an alert window.
    """

    jump_threshold_m: float = 80.0
    alt_jump_threshold_m: float = 50.0
    persistent_ema_threshold_m: float = 35.0
    ema_alpha: float = 0.25
    position_gain: float = 0.55
    velocity_gain: float = 0.65
    alt_gain: float = 0.35
    reacquire_after_steps: int = 0
    max_plausible_reacquire_step_m: float = 45.0
    max_alert_drift_growth_mps: float = 0.0


def _meters_to_lat_lon_delta(
    north_m: float, east_m: float, reference_lat_deg: float
) -> tuple[float, float]:
    """Convert north/east displacements in meters to latitude/longitude degree deltas."""
    d_lat = (north_m / EARTH_RADIUS_METERS) * (180.0 / np.pi)
    cos_lat = max(float(np.cos(np.radians(reference_lat_deg))), 1e-6)
    d_lon = (east_m / (EARTH_RADIUS_METERS * cos_lat)) * (180.0 / np.pi)
    return float(d_lat), float(d_lon)


def _wrap_angle_360(angle_deg: float) -> float:
    return float(angle_deg % 360.0)


def _shortest_angle_diff_deg(target_deg: float, current_deg: float) -> float:
    return float((target_deg - current_deg + 180.0) % 360.0 - 180.0)


def _compute_dt_seconds(df: pd.DataFrame) -> np.ndarray:
    """Compute strictly causal elapsed time in seconds between consecutive rows."""
    n = len(df)
    if "time_diff_s" in df.columns:
        dt = pd.to_numeric(df["time_diff_s"], errors="coerce").fillna(0.0).to_numpy(dtype=float, copy=True)
        if n > 0:
            dt[0] = 0.0
        return dt

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        dt = ts.diff().dt.total_seconds().fillna(0.0).to_numpy(dtype=float, copy=True)
        if n > 0:
            dt[0] = 0.0
        return dt

    return np.zeros(n, dtype=float)


def detect_stateful_trajectory(
    df: pd.DataFrame,
    thresholds: StatefulThresholds | None = None,
) -> pd.DataFrame:
    """
    Run strictly causal stateful trajectory anomaly detection on telemetry.

    Reads ONLY kinematics (``timestamp`` / ``time_diff_s``, ``latitude``,
    ``longitude``, ``altitude``, ``speed``, ``heading``) and optional IMU
    (``accel_x``, ``gyro_z``). Never reads labels or future observations.

    Added columns:
    - ``stateful_scored`` (bool)
    - ``stateful_alert`` (nullable boolean)
    - ``stateful_score`` (float, 0–100 anomaly severity, NOT probability/accuracy)
    - ``stateful_residual_m`` (float, horizontal innovation residual in meters)
    - ``stateful_alt_residual_m`` (float, vertical innovation residual in meters)
    - ``stateful_ema_residual_m`` (float, smoothed horizontal residual in meters)
    - ``stateful_reasons`` (str)
    """
    if df.empty:
        raise ValueError("Cannot run stateful trajectory detection on an empty DataFrame.")

    for req_col in ("latitude", "longitude", "speed", "heading"):
        if req_col not in df.columns:
            raise ValueError(f"Missing required column for stateful detection: '{req_col}'.")

    cfg = thresholds or StatefulThresholds()
    n = len(df)
    dt_arr = _compute_dt_seconds(df)

    lat_arr = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(dtype=float)
    lon_arr = pd.to_numeric(df["longitude"], errors="coerce").to_numpy(dtype=float)
    speed_arr = pd.to_numeric(df["speed"], errors="coerce").to_numpy(dtype=float)
    heading_arr = pd.to_numeric(df["heading"], errors="coerce").to_numpy(dtype=float)
    has_alt = "altitude" in df.columns
    alt_arr = (
        pd.to_numeric(df["altitude"], errors="coerce").to_numpy(dtype=float)
        if has_alt
        else np.zeros(n, dtype=float)
    )

    has_imu_accel = "accel_x" in df.columns
    has_imu_gyro = "gyro_z" in df.columns
    accel_x_arr = (
        pd.to_numeric(df["accel_x"], errors="coerce").to_numpy(dtype=float)
        if has_imu_accel
        else None
    )
    gyro_z_arr = (
        pd.to_numeric(df["gyro_z"], errors="coerce").to_numpy(dtype=float)
        if has_imu_gyro
        else None
    )

    # Output buffers
    scored_out = np.zeros(n, dtype=bool)
    alert_out: list[Any] = [pd.NA] * n
    score_out = np.full(n, np.nan, dtype=float)
    residual_out = np.full(n, np.nan, dtype=float)
    alt_residual_out = np.full(n, np.nan, dtype=float)
    ema_out = np.full(n, np.nan, dtype=float)
    reasons_out: list[str] = ["Unscored (no previous GPS fix)"] * n

    # Trusted state variables (initialized from first valid observation)
    initialized = False
    est_lat = 0.0
    est_lon = 0.0
    est_alt = 0.0
    est_speed = 0.0
    est_heading = 0.0
    ema_residual = 0.0
    consecutive_alert_steps = 0
    consecutive_plausible_obs_steps = 0
    prev_obs_lat: float | None = None
    prev_obs_lon: float | None = None

    for i in range(n):
        obs_lat = float(lat_arr[i])
        obs_lon = float(lon_arr[i])
        obs_speed = float(speed_arr[i])
        obs_heading = float(heading_arr[i])
        obs_alt = float(alt_arr[i])
        dt = float(dt_arr[i])

        obs_finite = (
            np.isfinite(obs_lat)
            and np.isfinite(obs_lon)
            and np.isfinite(obs_speed)
            and np.isfinite(obs_heading)
            and (not has_alt or np.isfinite(obs_alt))
        )

        if not obs_finite:
            reasons_out[i] = "Unscored (non-finite GPS observation)"
            continue

        if not initialized:
            est_lat = obs_lat
            est_lon = obs_lon
            est_alt = obs_alt if has_alt else 0.0
            est_speed = max(0.0, obs_speed)
            est_heading = _wrap_angle_360(obs_heading)
            prev_obs_lat = obs_lat
            prev_obs_lon = obs_lon
            initialized = True
            reasons_out[i] = "Unscored (initial GPS fix)"
            continue

        if dt <= 0.0 or not np.isfinite(dt):
            reasons_out[i] = "Unscored (zero or invalid time delta)"
            continue

        # --- STRICTLY CAUSAL PREDICTION STEP ---
        pred_speed = est_speed
        if accel_x_arr is not None and np.isfinite(accel_x_arr[i]):
            pred_speed = max(0.0, est_speed + float(accel_x_arr[i]) * dt)

        pred_heading = est_heading
        if gyro_z_arr is not None and np.isfinite(gyro_z_arr[i]):
            pred_heading = _wrap_angle_360(est_heading + float(gyro_z_arr[i]) * dt)

        avg_heading_rad = np.radians(
            _wrap_angle_360(est_heading + 0.5 * _shortest_angle_diff_deg(pred_heading, est_heading))
        )
        avg_speed = 0.5 * (est_speed + pred_speed)
        north_m = avg_speed * float(np.cos(avg_heading_rad)) * dt
        east_m = avg_speed * float(np.sin(avg_heading_rad)) * dt
        d_lat, d_lon = _meters_to_lat_lon_delta(north_m, east_m, est_lat)
        pred_lat = est_lat + d_lat
        pred_lon = est_lon + d_lon
        pred_alt = est_alt

        # --- INNOVATION RESIDUALS ---
        residual_m = float(haversine_distance_m(pred_lat, pred_lon, obs_lat, obs_lon))
        alt_residual_m = float(abs(obs_alt - pred_alt)) if has_alt else 0.0

        # Smooth horizontal residual with EMA to catch persistent drift
        ema_residual = cfg.ema_alpha * residual_m + (1.0 - cfg.ema_alpha) * ema_residual

        # Adaptive drift allowance while coasting during extended alert
        effective_jump_thresh = cfg.jump_threshold_m + (
            cfg.max_alert_drift_growth_mps * consecutive_alert_steps * dt
            if consecutive_alert_steps > 0
            else 0.0
        )

        reasons: list[str] = []
        if residual_m > effective_jump_thresh:
            if consecutive_alert_steps == 0:
                reasons.append(f"Position jump residual ({residual_m:.1f} m > {effective_jump_thresh:.1f} m)")
            else:
                reasons.append(
                    f"Persistent position offset ({residual_m:.1f} m > {effective_jump_thresh:.1f} m)"
                )
        if has_alt and alt_residual_m > cfg.alt_jump_threshold_m:
            reasons.append(f"Altitude deviation ({alt_residual_m:.1f} m > {cfg.alt_jump_threshold_m:.1f} m)")
        if ema_residual > cfg.persistent_ema_threshold_m and residual_m > (0.5 * cfg.persistent_ema_threshold_m):
            reasons.append(
                f"Sustained trajectory drift EMA ({ema_residual:.1f} m > {cfg.persistent_ema_threshold_m:.1f} m)"
            )

        is_alert = len(reasons) > 0

        # Normalized 0-100 severity score (NOT probability or accuracy)
        pos_ratio = residual_m / max(effective_jump_thresh, 1e-6)
        alt_ratio = alt_residual_m / max(cfg.alt_jump_threshold_m, 1e-6)
        ema_ratio = ema_residual / max(cfg.persistent_ema_threshold_m, 1e-6)
        max_ratio = max(pos_ratio, alt_ratio, ema_ratio)
        severity_score = float(np.clip(max_ratio * 50.0, 0.0, 100.0))

        # --- STATE UPDATE & RECOVERY ---
        if is_alert:
            consecutive_alert_steps += 1
            if prev_obs_lat is not None and prev_obs_lon is not None:
                obs_step_m = float(haversine_distance_m(prev_obs_lat, prev_obs_lon, obs_lat, obs_lon))
                if obs_step_m <= cfg.max_plausible_reacquire_step_m * max(dt, 1.0):
                    consecutive_plausible_obs_steps += 1
                else:
                    consecutive_plausible_obs_steps = 0

            # Optional re-acquisition to prevent permanent lock-in after legitimate outage
            if (
                cfg.reacquire_after_steps > 0
                and consecutive_plausible_obs_steps >= cfg.reacquire_after_steps
            ):
                est_lat = obs_lat
                est_lon = obs_lon
                est_alt = obs_alt if has_alt else 0.0
                est_speed = max(0.0, obs_speed)
                est_heading = _wrap_angle_360(obs_heading)
                ema_residual = 0.0
                consecutive_alert_steps = 0
                consecutive_plausible_obs_steps = 0
                reasons.append("State re-acquired after sustained plausible movement")
            else:
                # Gate out suspicious observation: coast along trusted prediction
                est_lat = pred_lat
                est_lon = pred_lon
                est_alt = pred_alt
                est_speed = pred_speed
                est_heading = pred_heading
        else:
            # Normal update: blend prediction with trusted observation
            est_lat = pred_lat + cfg.position_gain * (obs_lat - pred_lat)
            est_lon = pred_lon + cfg.position_gain * (obs_lon - pred_lon)
            if has_alt:
                est_alt = pred_alt + cfg.alt_gain * (obs_alt - pred_alt)
            est_speed = max(0.0, pred_speed + cfg.velocity_gain * (obs_speed - pred_speed))
            est_heading = _wrap_angle_360(
                pred_heading + cfg.velocity_gain * _shortest_angle_diff_deg(obs_heading, pred_heading)
            )
            consecutive_alert_steps = 0
            consecutive_plausible_obs_steps = 0

        prev_obs_lat = obs_lat
        prev_obs_lon = obs_lon

        scored_out[i] = True
        alert_out[i] = is_alert
        score_out[i] = round(severity_score, 2)
        residual_out[i] = round(residual_m, 2)
        alt_residual_out[i] = round(alt_residual_m, 2)
        ema_out[i] = round(ema_residual, 2)
        reasons_out[i] = "; ".join(reasons) if reasons else "None"

    result = df.copy()
    result["stateful_scored"] = scored_out
    result["stateful_alert"] = pd.Series(alert_out, index=result.index, dtype="boolean")
    result["stateful_score"] = score_out
    result["stateful_residual_m"] = residual_out
    result["stateful_alt_residual_m"] = alt_residual_out
    result["stateful_ema_residual_m"] = ema_out
    result["stateful_reasons"] = reasons_out
    return result


def combine_with_stateful(
    detected_df: pd.DataFrame,
    thresholds: StatefulThresholds | None = None,
) -> pd.DataFrame:
    """
    Create an experimental hybrid combining existing Rule-Based + Isolation Forest
    outputs with the causal stateful trajectory detector.

    Does NOT modify existing columns in place—returns a copy with ``stateful_*``
    columns plus ``hybrid_alert``, ``hybrid_score``, and ``hybrid_risk_level``.
    """
    out = detect_stateful_trajectory(detected_df, thresholds=thresholds)
    n = len(out)

    hybrid_alert_list: list[Any] = [pd.NA] * n
    hybrid_score = np.full(n, np.nan, dtype=float)
    hybrid_risk: list[str] = ["UNSCORED"] * n

    for i in range(n):
        base_scored = bool(out["is_scored"].iloc[i]) if "is_scored" in out.columns else True
        st_scored = bool(out["stateful_scored"].iloc[i])
        if not (base_scored and st_scored):
            continue

        r_flag = bool(out["rule_alert"].iloc[i]) if "rule_alert" in out.columns else False
        m_flag = bool(out["ml_anomaly"].iloc[i]) if "ml_anomaly" in out.columns else False
        s_flag = bool(out["stateful_alert"].iloc[i])

        r_score = float(out["rule_risk_score"].iloc[i]) if "rule_risk_score" in out.columns else 0.0
        m_score = float(out["ml_anomaly_score"].iloc[i]) if "ml_anomaly_score" in out.columns else 0.0
        s_score = float(out["stateful_score"].iloc[i])

        votes = int(r_flag) + int(m_flag) + int(s_flag)
        hybrid_alert_list[i] = votes >= 1
        hybrid_score[i] = round(float(np.clip(max(r_score, m_score, s_score), 0.0, 100.0)), 2)

        if votes >= 2 or s_score >= 80.0 or r_score >= 60.0:
            hybrid_risk[i] = "HIGH"
        elif votes == 1:
            hybrid_risk[i] = "MEDIUM"
        else:
            hybrid_risk[i] = "LOW"

    out["hybrid_alert"] = pd.Series(hybrid_alert_list, index=out.index, dtype="boolean")
    out["hybrid_score"] = hybrid_score
    out["hybrid_risk_level"] = hybrid_risk
    return out


def stateful_thresholds_to_dict(thresholds: StatefulThresholds | None = None) -> dict[str, Any]:
    """Return StatefulThresholds parameters as a plain dictionary."""
    return asdict(thresholds or StatefulThresholds())
