"""Unit tests for the Phase 4 multi-seed experimental benchmark (run_benchmark.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from run_benchmark import (
    FRESH_TEST_SEEDS,
    assert_fresh_benchmark_isolation,
    bootstrap_mean_ci,
    count_distinct_false_alarm_events,
    run_benchmark,
)
from src.data_splits import TEST_SEEDS, TRAIN_NORMAL_SEED, VALIDATION_SEEDS


def test_fresh_benchmark_seeds_disjoint_from_all_prior_splits() -> None:
    """Fresh benchmark seeds must contain >=30 seeds and zero overlap with prior splits."""
    assert len(FRESH_TEST_SEEDS) >= 30
    assert_fresh_benchmark_isolation(FRESH_TEST_SEEDS)

    with pytest.raises(ValueError, match="Seed leakage"):
        assert_fresh_benchmark_isolation((TRAIN_NORMAL_SEED, 2001))
    with pytest.raises(ValueError, match="Seed leakage"):
        assert_fresh_benchmark_isolation((VALIDATION_SEEDS[0], 2001))
    with pytest.raises(ValueError, match="Seed leakage"):
        assert_fresh_benchmark_isolation((TEST_SEEDS[0], 2001))


def test_count_distinct_false_alarm_events() -> None:
    """Contiguous FP rows collapse into one distinct alarm event; gaps split events."""
    # Indices 1-2: event 1 (2 FP rows); index 4: attack (ignored for FP); indices 6-8: event 2 (3 FP rows)
    y_true = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0])
    y_pred = np.array([0, 1, 1, 0, 1, 0, 1, 1, 1])
    assert count_distinct_false_alarm_events(y_true, y_pred) == 2

    # Zero FP rows -> 0 events
    assert count_distinct_false_alarm_events(y_true, np.array([0, 0, 0, 0, 1, 0, 0, 0, 0])) == 0


def test_bootstrap_mean_ci_deterministic_and_handles_missing() -> None:
    """Bootstrap CI returns valid ordered bounds and ignores None/NaN values."""
    m, s, lo, hi = bootstrap_mean_ci([0.8, 0.85, 0.9, 0.82, None, float("nan")], seed=42)
    assert m is not None and s is not None and lo is not None and hi is not None
    assert lo <= m <= hi
    assert s > 0.0

    assert bootstrap_mean_ci([None, float("nan")]) == (None, None, None, None)


def test_run_benchmark_saves_complete_artifacts(tmp_path) -> None:
    """Lightweight 2-seed run produces all CSVs and manifest JSON cleanly."""
    res = run_benchmark(output_dir=tmp_path, num_points=40, seeds=(9001, 9002))
    expected_files = (
        "manifest.json",
        "overall_pooled_metrics.csv",
        "overall_trace_level_ci.csv",
        "scenario_pooled_metrics.csv",
        "scenario_trace_level_ci.csv",
        "event_level_summary.csv",
        "per_trace_metrics.csv",
    )
    for fname in expected_files:
        assert (tmp_path / fname).exists(), f"Missing artifact: {fname}"

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed_registry"]["total_traces"] == 8
    assert "sha256" in manifest["frozen_model"]
    assert len(res["overall_pooled"]) == 5
