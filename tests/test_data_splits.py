"""Unit tests for deterministic train/validation/test splits and fallback leakage prevention."""

from __future__ import annotations

import pytest

import app as streamlit_app
import web_server
from src.data_splits import (
    LEGACY_SAMPLE_SEED,
    TEST_SEEDS,
    TRAIN_NORMAL_SEED,
    VALIDATION_SEEDS,
    assert_disjoint_splits,
    build_research_splits,
    dataframe_sha256,
    select_rule_thresholds_on_validation,
)
from src.detector import RuleThresholds


def test_research_splits_are_disjoint_and_deterministic() -> None:
    """Train, validation, and test splits share zero seeds and zero DataFrame hashes."""
    s1 = build_research_splits(train_num_points=80, eval_num_points=40)
    s2 = build_research_splits(train_num_points=80, eval_num_points=40)

    # Determinism check
    assert dataframe_sha256(s1["train"]) == dataframe_sha256(s2["train"])
    assert (s1["train"]["is_spoofed"] == 0).all()

    train_hashes = {dataframe_sha256(s1["train"])}
    val_hashes = {dataframe_sha256(df) for df in s1["validation"].values()}
    test_hashes = {dataframe_sha256(df) for df in s1["test"].values()}

    assert_disjoint_splits(
        [TRAIN_NORMAL_SEED],
        list(VALIDATION_SEEDS),
        list(TEST_SEEDS),
        train_hashes=train_hashes,
        val_hashes=val_hashes,
        test_hashes=test_hashes,
    )
    assert TRAIN_NORMAL_SEED != LEGACY_SAMPLE_SEED
    assert LEGACY_SAMPLE_SEED not in VALIDATION_SEEDS
    assert LEGACY_SAMPLE_SEED not in TEST_SEEDS


def test_assert_disjoint_splits_catches_overlap() -> None:
    """Overlapping seeds or data hashes must raise ValueError immediately."""
    with pytest.raises(ValueError, match="Seed leakage"):
        assert_disjoint_splits([101], [101, 202], [301])

    with pytest.raises(ValueError, match="Seed leakage"):
        assert_disjoint_splits([101], [201, 202], [202, 301])

    with pytest.raises(ValueError, match="Data hash overlap"):
        assert_disjoint_splits(
            [101],
            [201],
            [301],
            train_hashes={"abc"},
            val_hashes={"def"},
            test_hashes={"abc"},
        )


def test_threshold_selection_rejects_test_split() -> None:
    """Threshold tuning must run strictly on validation data, never on the test set."""
    splits = build_research_splits(
        train_num_points=60,
        eval_num_points=40,
        val_seeds=(201,),
        test_seeds=(301,),
    )
    candidates = [
        RuleThresholds(max_step_distance_m=100.0, max_speed_mismatch_mps=6.0),
        RuleThresholds(max_step_distance_m=50.0, max_speed_mismatch_mps=4.0),
    ]

    with pytest.raises(ValueError, match="only permitted on the 'validation' split"):
        select_rule_thresholds_on_validation(
            splits["test"], candidates, split_name="test"
        )

    best_cfg, history = select_rule_thresholds_on_validation(
        splits["validation"], candidates, split_name="validation"
    )
    assert isinstance(best_cfg, RuleThresholds)
    assert len(history) == 2


def test_fallback_gps_only_models_do_not_reuse_evaluation_seed() -> None:
    """GPS-only fallback models in app.py and web_server.py must use TRAIN_NORMAL_SEED."""
    app_gps_bundle = streamlit_app.get_gps_only_model_bundle()
    web_gps_bundle = web_server._get_gps_only_model_bundle()

    assert app_gps_bundle["data_seed"] == TRAIN_NORMAL_SEED
    assert web_gps_bundle["data_seed"] == TRAIN_NORMAL_SEED
    assert app_gps_bundle["data_seed"] != LEGACY_SAMPLE_SEED
    assert web_gps_bundle["data_seed"] != LEGACY_SAMPLE_SEED
    assert app_gps_bundle["data_seed"] not in VALIDATION_SEEDS
    assert app_gps_bundle["data_seed"] not in TEST_SEEDS
