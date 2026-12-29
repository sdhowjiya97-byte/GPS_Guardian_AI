"""
Deterministic train / validation / held-out test split management for GPS Guardian AI.

Enforces strict isolation across splits:
- Training split: normal-only telemetry used exclusively for model fitting.
- Validation split: mixed normal + attack scenarios used for threshold /
  hyperparameter selection.
- Held-out test split: mixed normal + attack scenarios kept untouched until
  final evaluation.

No random seed or generated DataFrame SHA-256 hash is permitted to overlap
across splits.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd

from src.data_generator import VALID_SCENARIOS, generate_gps_data
from src.detector import RuleThresholds, detect_rule_based
from src.evaluation import evaluate_all_scenarios
from src.preprocessing import preprocess_gps_data

# Disjoint deterministic seed registries
TRAIN_NORMAL_SEED = 101
VALIDATION_SEEDS: tuple[int, ...] = (201, 202, 203, 204, 205)
TEST_SEEDS: tuple[int, ...] = (301, 302, 303, 304, 305)

# Keep track of legacy demo CSV seed so evaluation/fallback checks can flag reuse
LEGACY_SAMPLE_SEED = 42


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hex digest of a DataFrame's CSV contents."""
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def assert_disjoint_splits(
    train_seeds: tuple[int, ...] | list[int],
    val_seeds: tuple[int, ...] | list[int],
    test_seeds: tuple[int, ...] | list[int],
    *,
    train_hashes: set[str] | None = None,
    val_hashes: set[str] | None = None,
    test_hashes: set[str] | None = None,
) -> None:
    """
    Verify that train, validation, and test splits share zero seeds and zero data hashes.

    Raises
    ------
    ValueError
        If any overlap is detected between splits.
    """
    t_set, v_set, te_set = set(train_seeds), set(val_seeds), set(test_seeds)
    if t_set & v_set:
        raise ValueError(f"Seed leakage between train and validation splits: {sorted(t_set & v_set)}")
    if t_set & te_set:
        raise ValueError(f"Seed leakage between train and test splits: {sorted(t_set & te_set)}")
    if v_set & te_set:
        raise ValueError(f"Seed leakage between validation and test splits: {sorted(v_set & te_set)}")

    if train_hashes is not None and val_hashes is not None and (train_hashes & val_hashes):
        raise ValueError("Data hash overlap detected between train and validation splits.")
    if train_hashes is not None and test_hashes is not None and (train_hashes & test_hashes):
        raise ValueError("Data hash overlap detected between train and test splits.")
    if val_hashes is not None and test_hashes is not None and (val_hashes & test_hashes):
        raise ValueError("Data hash overlap detected between validation and test splits.")


def build_research_splits(
    *,
    train_num_points: int = 500,
    eval_num_points: int = 150,
    train_seed: int = TRAIN_NORMAL_SEED,
    val_seeds: tuple[int, ...] = VALIDATION_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
    scenarios: tuple[str, ...] = VALID_SCENARIOS,
) -> dict[str, Any]:
    """
    Generate isolated, deterministic train, validation, and held-out test splits.

    Returns a dictionary containing:
    - ``"train"``: raw normal-only training DataFrame.
    - ``"validation"``: dict mapping ``(scenario, seed)`` -> raw DataFrame.
    - ``"test"``: dict mapping ``(scenario, seed)`` -> raw DataFrame.
    - ``"manifest"``: audit metadata with seeds and SHA-256 digests.
    """
    assert_disjoint_splits([train_seed], list(val_seeds), list(test_seeds))

    train_df = generate_gps_data(
        num_points=train_num_points, scenario="normal", seed=train_seed
    )
    if (train_df["is_spoofed"] == 1).any():
        raise ValueError("Training split must contain ONLY normal rows.")

    val_data: dict[tuple[str, int], pd.DataFrame] = {}
    test_data: dict[tuple[str, int], pd.DataFrame] = {}

    train_hashes = {dataframe_sha256(train_df)}
    val_hashes: set[str] = set()
    test_hashes: set[str] = set()

    for seed in val_seeds:
        for scenario in scenarios:
            df = generate_gps_data(
                num_points=eval_num_points, scenario=scenario, seed=seed  # type: ignore[arg-type]
            )
            val_data[(scenario, seed)] = df
            val_hashes.add(dataframe_sha256(df))

    for seed in test_seeds:
        for scenario in scenarios:
            df = generate_gps_data(
                num_points=eval_num_points, scenario=scenario, seed=seed  # type: ignore[arg-type]
            )
            test_data[(scenario, seed)] = df
            test_hashes.add(dataframe_sha256(df))

    assert_disjoint_splits(
        [train_seed],
        list(val_seeds),
        list(test_seeds),
        train_hashes=train_hashes,
        val_hashes=val_hashes,
        test_hashes=test_hashes,
    )

    return {
        "train": train_df,
        "validation": val_data,
        "test": test_data,
        "manifest": {
            "is_simulated": True,
            "train_seed": int(train_seed),
            "train_num_points": int(train_num_points),
            "val_seeds": list(val_seeds),
            "test_seeds": list(test_seeds),
            "eval_num_points": int(eval_num_points),
            "scenarios": list(scenarios),
            "train_hashes": sorted(train_hashes),
            "val_hashes_count": len(val_hashes),
            "test_hashes_count": len(test_hashes),
        },
    }


def select_rule_thresholds_on_validation(
    validation_data: dict[tuple[str, int], pd.DataFrame],
    candidates: list[RuleThresholds],
    *,
    split_name: str = "validation",
) -> tuple[RuleThresholds, list[dict[str, Any]]]:
    """
    Evaluate candidate RuleThresholds strictly on the validation split and pick
    the highest pooled F1-score (breaking ties by lowest false-positive count).

    Raises ValueError if ``split_name`` indicates test data to prevent test-set tuning.
    """
    if split_name.strip().lower() != "validation":
        raise ValueError(
            f"Threshold tuning is only permitted on the 'validation' split, got '{split_name}'."
        )
    if not candidates:
        raise ValueError("candidates must contain at least one RuleThresholds instance.")

    preprocessed_val = {
        f"{scen}_s{seed}": preprocess_gps_data(df)
        for (scen, seed), df in validation_data.items()
    }

    history: list[dict[str, Any]] = []
    best_cfg = candidates[0]
    best_key = (-1.0, -10**9)

    for cfg in candidates:
        detected = {
            name: detect_rule_based(df, thresholds=cfg)
            for name, df in preprocessed_val.items()
        }
        eval_out = evaluate_all_scenarios(detected)
        overall = eval_out["overall_metrics"].iloc[0]
        f1_val = float(overall["f1_score"]) if overall["f1_score"] is not None else 0.0
        fp_val = int(overall["fp"])
        history.append(
            {
                "thresholds": cfg,
                "f1_score": f1_val,
                "fp": fp_val,
                "precision": overall["precision"],
                "recall": overall["recall"],
            }
        )
        score_key = (f1_val, -fp_val)
        if score_key > best_key:
            best_key = score_key
            best_cfg = cfg

    return best_cfg, history
