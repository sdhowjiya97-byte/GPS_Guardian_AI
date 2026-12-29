"""Unit tests for the reproducible Isolation Forest training pipeline (train_model.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from src.detector import (
    DEFAULT_MODEL_PATH,
    FORBIDDEN_LABEL_COLUMNS,
    load_isolation_forest_bundle,
    predict_isolation_forest,
)
from src.preprocessing import preprocess_gps_data
from train_model import (
    RAW_COORDINATE_COLUMNS,
    REQUIRED_PROVENANCE_KEYS,
    build_candidate_bundle,
    train_and_save_candidate,
    validate_model_bundle,
)


def test_deterministic_training_same_seeds() -> None:
    """Training twice with identical seeds produces identical model stats and predictions."""
    b1, df1 = build_candidate_bundle(num_points=120, data_seed=101, model_seed=42)
    b2, df2 = build_candidate_bundle(num_points=120, data_seed=101, model_seed=42)

    assert b1["provenance"]["data_sha256"] == b2["provenance"]["data_sha256"]
    assert np.allclose(b1["scaler"].mean_, b2["scaler"].mean_)
    assert np.allclose(b1["scaler"].scale_, b2["scaler"].scale_)
    assert b1["train_decision_min"] == b2["train_decision_min"]
    assert b1["train_decision_max"] == b2["train_decision_max"]

    pred1 = predict_isolation_forest(df1, b1)
    pred2 = predict_isolation_forest(df2, b2)
    pd.testing.assert_series_equal(pred1["ml_prediction"], pred2["ml_prediction"])
    pd.testing.assert_series_equal(pred1["ml_anomaly_score"], pred2["ml_anomaly_score"])


def test_provenance_metadata_complete_and_normal_scored_only() -> None:
    """Saved bundle records all required provenance keys and excludes Row 0 from training."""
    bundle, _ = build_candidate_bundle(num_points=100, data_seed=55, model_seed=7)
    prov = bundle["provenance"]

    for key in REQUIRED_PROVENANCE_KEYS:
        assert key in prov, f"Missing provenance key: {key}"

    assert prov["algorithm"] == "sklearn.ensemble.IsolationForest"
    assert prov["training_sample_count"]["total_rows"] == 100
    assert prov["training_sample_count"]["scored_rows"] == 99
    assert prov["training_sample_count"]["unscored_rows_excluded"] == 1
    assert prov["training_random_seed"]["model_seed"] == 7
    assert prov["training_random_seed"]["data_seed"] == 55
    assert prov["data_source"]["type"] == "SIMULATED"
    assert prov["data_source"]["is_simulated"] is True
    assert len(prov["data_sha256"]) == 64
    assert prov["trained_at_utc"].endswith("Z")

    env = prov["environment"]
    for lib in ("python", "numpy", "pandas", "scikit_learn", "joblib"):
        assert lib in env and env[lib]

    assert "preprocessing_config" in prov
    assert prov["preprocessing_config"]["feature_scaling"] == "sklearn.preprocessing.StandardScaler"


def test_forbidden_features_and_raw_coordinates_rejected() -> None:
    """Validate that label columns, metadata, and raw lat/lon are excluded and rejected."""
    bundle, _ = build_candidate_bundle(num_points=80, data_seed=10, model_seed=42)
    feat_set = set(bundle["feature_columns"])
    assert feat_set.isdisjoint(FORBIDDEN_LABEL_COLUMNS)
    assert feat_set.isdisjoint(RAW_COORDINATE_COLUMNS)

    # Injecting a forbidden label column must fail validation
    bad_bundle = dict(bundle)
    bad_bundle["feature_columns"] = list(bundle["feature_columns"]) + ["is_spoofed"]
    with pytest.raises(ValueError, match="Forbidden"):
        validate_model_bundle(bad_bundle)

    # Injecting a raw coordinate column must fail validation
    bad_coord_bundle = dict(bundle)
    bad_coord_bundle["feature_columns"] = list(bundle["feature_columns"]) + ["latitude"]
    with pytest.raises(ValueError, match="Forbidden"):
        validate_model_bundle(bad_coord_bundle)


def test_rejects_spoofed_csv_and_protects_original_model(tmp_path) -> None:
    """Refuse to overwrite the original model or train on spoofed CSV input."""
    with pytest.raises(ValueError, match="Refusing to overwrite protected original model"):
        train_and_save_candidate(output_path=DEFAULT_MODEL_PATH, num_points=40)

    spoofed_csv = tmp_path / "spoofed.csv"
    generate_gps_data(num_points=40, scenario="teleportation", seed=42).to_csv(
        spoofed_csv, index=False
    )
    with pytest.raises(ValueError, match="ONLY normal samples"):
        train_and_save_candidate(
            output_path=tmp_path / "should_not_exist.joblib",
            input_csv=spoofed_csv,
        )


def test_save_reload_and_predict_candidate_bundle(tmp_path) -> None:
    """Candidate bundle saves cleanly, reloads via detector API, and scores new data."""
    out_path = tmp_path / "candidate.joblib"
    saved_bundle, saved_path = train_and_save_candidate(
        output_path=out_path,
        num_points=100,
        data_seed=101,
        model_seed=42,
    )
    assert saved_path.exists()

    reloaded = load_isolation_forest_bundle(saved_path)
    assert reloaded["provenance"]["data_sha256"] == saved_bundle["provenance"]["data_sha256"]

    test_df = preprocess_gps_data(generate_gps_data(num_points=40, scenario="drift", seed=99))
    pred_df = predict_isolation_forest(test_df, reloaded)
    assert not pred_df.loc[0, "ml_scored"]
    assert pd.isna(pred_df.loc[0, "ml_anomaly"])
    assert pred_df.loc[pred_df["ml_scored"], "ml_anomaly_score"].notna().all()
