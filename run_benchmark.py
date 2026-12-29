"""
Reproducible multi-seed experimental benchmark for GPS Guardian AI (Phase 4).

Evaluates five frozen detectors across 30 FRESH, independent synthetic trajectory
seeds per scenario (4 scenarios x 30 seeds = 120 traces) strictly disjoint from
training, validation, legacy demo, and previously inspected Phase 3 test seeds.

EVENT-GROUPING DEFINITION:
- Attack event: a maximal contiguous run of scored rows where ``is_spoofed == 1``.
- False-positive row (fp): a single scored row where ``is_spoofed == 0`` and ``y_pred == 1``.
- Distinct false-alarm event (fp_event): a maximal contiguous run of scored rows
  where ``is_spoofed == 0`` and ``y_pred == 1`` (consecutive FP rows form one event).

IMPORTANT DISCLAIMERS:
- All data generated here is purely SYNTHETIC (SIMULATED) telemetry.
- Results do NOT validate real-world GNSS spoofing detection.
- Detector thresholds and the saved Isolation Forest bundle are FROZEN; no
  hyperparameter or threshold tuning is performed on the final benchmark seeds.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data_generator import VALID_SCENARIOS, generate_gps_data
from src.data_splits import (
    LEGACY_SAMPLE_SEED,
    TEST_SEEDS as PREVIOUS_PHASE3_TEST_SEEDS,
    TRAIN_NORMAL_SEED,
    VALIDATION_SEEDS,
    dataframe_sha256,
)
from src.detector import (
    DEFAULT_MODEL_PATH,
    RuleThresholds,
    combine_detections,
    load_isolation_forest_bundle,
    thresholds_to_dict,
)
from src.evaluation import (
    compute_binary_metrics,
    compute_event_metrics,
    format_display_metrics,
)
from src.preprocessing import preprocess_gps_data
from src.stateful_detector import (
    StatefulThresholds,
    combine_with_stateful,
    stateful_thresholds_to_dict,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "research_results" / "phase4_benchmark"

# Fresh final benchmark test seed registry (30 independent seeds, disjoint from all prior seeds)
FRESH_TEST_SEEDS: tuple[int, ...] = tuple(range(1001, 1031))
BOOTSTRAP_SEED = 2026
BOOTSTRAP_RESAMPLES = 2000

# Frozen stateful configuration selected strictly on VALIDATION_SEEDS (201..205) in Phase 3
FROZEN_STATEFUL_THRESHOLDS = StatefulThresholds(
    jump_threshold_m=40.0,
    alt_jump_threshold_m=25.0,
    persistent_ema_threshold_m=20.0,
    ema_alpha=0.25,
    position_gain=0.55,
    velocity_gain=0.65,
    alt_gain=0.35,
    reacquire_after_steps=0,
    max_plausible_reacquire_step_m=45.0,
    max_alert_drift_growth_mps=0.0,
)

DETECTOR_SPECS: tuple[tuple[str, str, str | None], ...] = (
    ("Rule-Based", "rule_alert", "rule_risk_score"),
    ("Isolation Forest", "ml_anomaly", "ml_anomaly_score"),
    ("Existing Combined", "risk_level", None),
    ("Stateful", "stateful_alert", "stateful_score"),
    ("Experimental Hybrid", "hybrid_alert", "hybrid_score"),
)


def assert_fresh_benchmark_isolation(
    fresh_seeds: tuple[int, ...] = FRESH_TEST_SEEDS,
) -> None:
    """Verify the fresh benchmark seed registry shares zero seeds with any prior split."""
    excluded = (
        {TRAIN_NORMAL_SEED, LEGACY_SAMPLE_SEED}
        | set(VALIDATION_SEEDS)
        | set(PREVIOUS_PHASE3_TEST_SEEDS)
    )
    overlap = set(fresh_seeds) & excluded
    if overlap:
        raise ValueError(
            f"Seed leakage detected: fresh benchmark seeds overlap with prior splits: {sorted(overlap)}"
        )


def count_distinct_false_alarm_events(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    """
    Count maximal contiguous runs of scored rows where ``y_true == 0`` and ``y_pred == 1``.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    fp_mask = (y_t == 0) & (y_p == 1)
    events = 0
    in_event = False
    for flag in fp_mask:
        if flag and not in_event:
            events += 1
            in_event = True
        elif not flag:
            in_event = False
    return int(events)


def _normal_duration_hours(df: pd.DataFrame, y_true: np.ndarray) -> float | None:
    """Total duration in hours across scored normal rows."""
    normal_mask = y_true == 0
    if not np.any(normal_mask):
        return None
    dt = pd.to_numeric(df["time_diff_s"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    total_s = float(np.sum(np.clip(dt[normal_mask], 0.0, None)))
    return total_s / 3600.0 if total_s > 0.0 else None


def _extract_det_arrays(
    sc: pd.DataFrame, pred_col: str, score_col: str | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract binary prediction array and optional continuous score array."""
    if pred_col == "risk_level":
        y_pred = sc["risk_level"].astype(str).isin(["MEDIUM", "HIGH"]).to_numpy(dtype=int)
        r = pd.to_numeric(sc["rule_risk_score"], errors="coerce").to_numpy(dtype=float)
        m = pd.to_numeric(sc["ml_anomaly_score"], errors="coerce").to_numpy(dtype=float)
        y_score = 0.5 * r + 0.5 * m
    else:
        y_pred = sc[pred_col].to_numpy(dtype=bool).astype(int)
        y_score = (
            pd.to_numeric(sc[score_col], errors="coerce").to_numpy(dtype=float)
            if score_col is not None
            else None
        )
    return y_pred, y_score


def bootstrap_mean_ci(
    values: list[float] | np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float | None, float | None, float | None, float | None]:
    """
    Compute trace-level ``(mean, std, ci_low, ci_high)`` using percentile bootstrap.

    Ignores None/NaN entries; returns all ``None`` if no finite values exist.
    """
    arr = np.array(
        [float(v) for v in values if v is not None and np.isfinite(float(v))],
        dtype=float,
    )
    if len(arr) == 0:
        return None, None, None, None
    mean_val = round(float(np.mean(arr)), 4)
    std_val = round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        return mean_val, std_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=float)
    n = len(arr)
    for b in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot_means[b] = float(np.mean(sample))

    lo = round(float(np.quantile(boot_means, alpha / 2.0)), 4)
    hi = round(float(np.quantile(boot_means, 1.0 - alpha / 2.0)), 4)
    return mean_val, std_val, lo, hi


def _evaluate_frame_for_detector(
    df: pd.DataFrame,
    det_name: str,
    pred_col: str,
    score_col: str | None,
    scenario_label: str,
    seed_label: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute row-level and event-level metrics for one detector on one DataFrame."""
    scored_mask = (
        df["is_scored"].fillna(False).to_numpy(dtype=bool)
        & df["stateful_scored"].fillna(False).to_numpy(dtype=bool)
    )
    unscored = int((~scored_mask).sum())
    sc = df.loc[scored_mask]
    y_true = sc["is_spoofed"].to_numpy(dtype=int)
    y_pred, y_score = _extract_det_arrays(sc, pred_col, score_col)
    norm_h = _normal_duration_hours(sc, y_true)

    row_m = compute_binary_metrics(
        y_true=y_true,
        y_pred=y_pred,
        detector_name=det_name,
        scenario_name=scenario_label,
        unscored_rows=unscored,
        y_score=y_score,
        normal_duration_hours=norm_h,
    )
    fp_events = count_distinct_false_alarm_events(y_true, y_pred)
    fp_events_per_hr = (
        round(float(fp_events / norm_h), 2)
        if (norm_h is not None and norm_h > 0.0)
        else None
    )
    row_m["seed"] = seed_label
    row_m["fp_rows_per_hour"] = row_m["false_alarms_per_hour"]
    row_m["fp_events"] = fp_events
    row_m["fp_events_per_hour"] = fp_events_per_hr

    ev_m = compute_event_metrics(
        scored_df=sc,
        y_true=y_true,
        y_pred=y_pred,
        detector_name=det_name,
        scenario_name=scenario_label,
    )
    ev_m["seed"] = seed_label
    ev_m["fp_events"] = fp_events
    ev_m["fp_events_per_hour"] = fp_events_per_hr
    return row_m, ev_m


def _summarize_trace_level_ci(
    records_df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Aggregate per-trace metric records into mean, std, and 95% bootstrap CI."""
    summary_rows: list[dict[str, Any]] = []
    for keys, group in records_df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        row["n_traces"] = int(len(group))
        for mc in metric_cols:
            vals = group[mc].tolist()
            mean_v, std_v, lo_v, hi_v = bootstrap_mean_ci(vals)
            row[f"{mc}_mean"] = mean_v
            row[f"{mc}_std"] = std_v
            row[f"{mc}_ci95_low"] = lo_v
            row[f"{mc}_ci95_high"] = hi_v
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def run_benchmark(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    num_points: int = 150,
    seeds: tuple[int, ...] = FRESH_TEST_SEEDS,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Execute the full frozen multi-seed benchmark and save all reproducible artifacts."""
    assert_fresh_benchmark_isolation(seeds)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    m_path = Path(model_path)
    model_sha256 = hashlib.sha256(m_path.read_bytes()).hexdigest()
    bundle = load_isolation_forest_bundle(m_path)
    rule_cfg = RuleThresholds()
    stateful_cfg = FROZEN_STATEFUL_THRESHOLDS

    # Generate and score every trace once (strictly frozen configurations)
    traces_by_scenario: dict[str, list[pd.DataFrame]] = {s: [] for s in VALID_SCENARIOS}
    traces_by_seed: dict[int, list[pd.DataFrame]] = {sd: [] for sd in seeds}
    per_trace_rows: list[dict[str, Any]] = []
    per_trace_events: list[dict[str, Any]] = []
    trace_hashes: set[str] = set()

    for seed in seeds:
        for scenario in VALID_SCENARIOS:
            raw_df = generate_gps_data(num_points=num_points, scenario=scenario, seed=seed)
            trace_hashes.add(dataframe_sha256(raw_df))
            proc_df = preprocess_gps_data(raw_df)
            base_df = combine_detections(proc_df, bundle=bundle, thresholds=rule_cfg)
            full_df = combine_with_stateful(base_df, thresholds=stateful_cfg)

            traces_by_scenario[scenario].append(full_df)
            traces_by_seed[seed].append(full_df)

            for det_name, pred_col, score_col in DETECTOR_SPECS:
                rm, em = _evaluate_frame_for_detector(
                    full_df, det_name, pred_col, score_col, scenario, seed
                )
                per_trace_rows.append(rm)
                per_trace_events.append(em)

    # Confirm zero overlap with the training trace hash
    train_raw = generate_gps_data(num_points=500, scenario="normal", seed=TRAIN_NORMAL_SEED)
    train_hash = dataframe_sha256(train_raw)
    if train_hash in trace_hashes:
        raise ValueError("Hash overlap detected between training trace and fresh benchmark traces!")

    per_trace_df = pd.DataFrame(per_trace_rows)
    per_trace_ev_df = pd.DataFrame(per_trace_events)

    # Pooled overall across all seeds x all 4 scenarios (and per-seed 4-scenario blocks for CIs)
    all_pooled_df = pd.concat(
        [df for sd in seeds for df in traces_by_seed[sd]], ignore_index=True
    )
    overall_pooled_rows: list[dict[str, Any]] = []
    seed_block_rows: list[dict[str, Any]] = []
    for det_name, pred_col, score_col in DETECTOR_SPECS:
        rm_all, _ = _evaluate_frame_for_detector(
            all_pooled_df, det_name, pred_col, score_col, "Overall (All 4 Scenarios)", "ALL"
        )
        # Sum distinct false-alarm events per trace rather than merging across trace boundaries
        sub_ev = per_trace_df[per_trace_df["detector"] == det_name]
        total_fp_events = int(sub_ev["fp_events"].sum())
        norm_h_total = _normal_duration_hours(
            all_pooled_df.loc[
                all_pooled_df["is_scored"].fillna(False)
                & all_pooled_df["stateful_scored"].fillna(False)
            ],
            all_pooled_df.loc[
                all_pooled_df["is_scored"].fillna(False)
                & all_pooled_df["stateful_scored"].fillna(False),
                "is_spoofed",
            ].to_numpy(dtype=int),
        )
        rm_all["fp_events"] = total_fp_events
        rm_all["fp_events_per_hour"] = (
            round(float(total_fp_events / norm_h_total), 2)
            if (norm_h_total is not None and norm_h_total > 0.0)
            else None
        )
        overall_pooled_rows.append(rm_all)

        # Per-seed pooled 4-scenario block for trace-level CI across the 30 independent seeds
        for sd in seeds:
            blk_df = pd.concat(traces_by_seed[sd], ignore_index=True)
            blk_m, _ = _evaluate_frame_for_detector(
                blk_df, det_name, pred_col, score_col, "Overall (4-Scenario Seed Block)", sd
            )
            sd_ev = per_trace_df[
                (per_trace_df["detector"] == det_name) & (per_trace_df["seed"] == sd)
            ]
            blk_m["fp_events"] = int(sd_ev["fp_events"].sum())
            seed_block_rows.append(blk_m)

    overall_pooled_df = pd.DataFrame(overall_pooled_rows)
    seed_block_df = pd.DataFrame(seed_block_rows)

    metric_cols = (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "fp_rate",
        "fp_rows_per_hour",
        "fp_events_per_hour",
        "roc_auc",
        "pr_auc",
    )
    overall_ci_df = _summarize_trace_level_ci(seed_block_df, ["detector"], metric_cols)
    scenario_ci_df = _summarize_trace_level_ci(
        per_trace_df, ["scenario", "detector"], metric_cols
    )

    # Pooled per-scenario metrics
    scen_pooled_rows: list[dict[str, Any]] = []
    for scenario in VALID_SCENARIOS:
        scen_all = pd.concat(traces_by_scenario[scenario], ignore_index=True)
        for det_name, pred_col, score_col in DETECTOR_SPECS:
            rm_s, _ = _evaluate_frame_for_detector(
                scen_all, det_name, pred_col, score_col, scenario, "ALL"
            )
            sub_s = per_trace_df[
                (per_trace_df["scenario"] == scenario) & (per_trace_df["detector"] == det_name)
            ]
            total_s_ev = int(sub_s["fp_events"].sum())
            sc_mask = scen_all["is_scored"].fillna(False) & scen_all["stateful_scored"].fillna(False)
            nh = _normal_duration_hours(
                scen_all.loc[sc_mask], scen_all.loc[sc_mask, "is_spoofed"].to_numpy(dtype=int)
            )
            rm_s["fp_events"] = total_s_ev
            rm_s["fp_events_per_hour"] = (
                round(float(total_s_ev / nh), 2) if (nh is not None and nh > 0.0) else None
            )
            scen_pooled_rows.append(rm_s)
    scenario_pooled_df = pd.DataFrame(scen_pooled_rows)

    # Event-level summary across all attack traces (3 attack scenarios x len(seeds))
    ev_summary_rows: list[dict[str, Any]] = []
    for det_name, _, _ in DETECTOR_SPECS:
        attack_ev = per_trace_ev_df[
            (per_trace_ev_df["detector"] == det_name)
            & (per_trace_ev_df["scenario"] != "normal")
        ]
        total_events = int(attack_ev["total_attack_events"].sum())
        detected_events = int(attack_ev["detected_attack_events"].sum())
        lat_mean, lat_std, lat_lo, lat_hi = bootstrap_mean_ci(
            attack_ev["detection_latency_s"].tolist()
        )
        ev_summary_rows.append(
            {
                "detector": det_name,
                "total_attack_events": total_events,
                "detected_attack_events": detected_events,
                "event_recall": round(detected_events / total_events, 4) if total_events else None,
                "latency_mean_s": lat_mean,
                "latency_std_s": lat_std,
                "latency_ci95_low_s": lat_lo,
                "latency_ci95_high_s": lat_hi,
                "latency_median_s": (
                    round(float(np.nanmedian(attack_ev["detection_latency_s"].to_numpy(dtype=float))), 2)
                    if attack_ev["detection_latency_s"].notna().any()
                    else None
                ),
            }
        )
    event_summary_df = pd.DataFrame(ev_summary_rows)

    # Save reproducible artifacts
    overall_pooled_df.to_csv(out_dir / "overall_pooled_metrics.csv", index=False)
    overall_ci_df.to_csv(out_dir / "overall_trace_level_ci.csv", index=False)
    scenario_pooled_df.to_csv(out_dir / "scenario_pooled_metrics.csv", index=False)
    scenario_ci_df.to_csv(out_dir / "scenario_trace_level_ci.csv", index=False)
    event_summary_df.to_csv(out_dir / "event_level_summary.csv", index=False)
    per_trace_df.to_csv(out_dir / "per_trace_metrics.csv", index=False)

    manifest = {
        "benchmark_name": "GPS Guardian AI — Phase 4 Multi-Seed Synthetic Benchmark",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": (
            "All telemetry is purely SYNTHETIC (SIMULATED). These results do NOT "
            "validate real-world GNSS spoofing detection."
        ),
        "event_grouping_definition": {
            "attack_event": "Maximal contiguous run of scored rows where is_spoofed == 1.",
            "false_positive_row": "Single scored row where is_spoofed == 0 and y_pred == 1.",
            "false_alarm_event": "Maximal contiguous run of scored rows where is_spoofed == 0 and y_pred == 1.",
        },
        "seed_registry": {
            "train_normal_seed": TRAIN_NORMAL_SEED,
            "validation_seeds_phase3": list(VALIDATION_SEEDS),
            "excluded_previous_test_seeds_phase3": list(PREVIOUS_PHASE3_TEST_SEEDS),
            "excluded_legacy_demo_seed": LEGACY_SAMPLE_SEED,
            "fresh_final_test_seeds": list(seeds),
            "num_points_per_trace": int(num_points),
            "total_traces": int(len(seeds) * len(VALID_SCENARIOS)),
        },
        "frozen_model": {
            "path": str(m_path.resolve()),
            "sha256": model_sha256,
            "model_type": str(bundle.get("model_type")),
            "contamination": float(bundle.get("contamination", 0.02)),
            "random_state": int(bundle.get("random_state", 42)),
            "feature_columns": list(bundle.get("feature_columns", [])),
        },
        "frozen_rule_thresholds": thresholds_to_dict(rule_cfg),
        "frozen_stateful_thresholds": stateful_thresholds_to_dict(stateful_cfg),
        "bootstrap_config": {
            "method": "percentile bootstrap over independent seed traces/blocks",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "output_dir": out_dir,
        "manifest": manifest,
        "overall_pooled": overall_pooled_df,
        "overall_ci": overall_ci_df,
        "scenario_pooled": scenario_pooled_df,
        "scenario_ci": scenario_ci_df,
        "event_summary": event_summary_df,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 4 reproducible 30-seed synthetic GPS anomaly benchmark."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-points", type=int, default=150)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    results = run_benchmark(output_dir=args.output_dir, num_points=args.num_points)
    print(f"Saved Phase 4 benchmark outputs to: {results['output_dir']}")
    print("\n=== OVERALL POOLED (30 fresh seeds x 4 scenarios = 120 traces) ===")
    print(
        format_display_metrics(results["overall_pooled"])[
            [
                "detector",
                "evaluated_rows",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "fp_rate",
                "fp_rows_per_hour",
                "fp_events",
                "fp_events_per_hour",
                "roc_auc",
                "pr_auc",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        ].to_string(index=False)
    )
    print("\n=== OVERALL TRACE-LEVEL 95% CI (N=30 independent 4-scenario seed blocks) ===")
    print(
        format_display_metrics(results["overall_ci"])[
            [
                "detector",
                "n_traces",
                "accuracy_mean",
                "accuracy_std",
                "f1_score_mean",
                "f1_score_std",
                "f1_score_ci95_low",
                "f1_score_ci95_high",
                "fp_rate_mean",
                "fp_rate_ci95_low",
                "fp_rate_ci95_high",
            ]
        ].to_string(index=False)
    )
    print("\n=== EVENT-LEVEL SUMMARY (90 synthetic attack events) ===")
    print(format_display_metrics(results["event_summary"]).to_string(index=False))
    print("\n=== SCENARIO POOLED ===")
    print(
        format_display_metrics(results["scenario_pooled"])[
            [
                "scenario",
                "detector",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "fp_rate",
                "fp",
                "fp_events",
                "fp_events_per_hour",
                "fn",
                "tp",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
