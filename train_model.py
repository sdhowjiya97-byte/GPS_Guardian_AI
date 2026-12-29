"""
Reproducible standalone training pipeline for the GPS Guardian AI Isolation Forest model.

This script trains an unsupervised Isolation Forest anomaly detector strictly on
normal, scored telemetry (excluding Row 0 / rows without a previous GPS fix),
attaches complete provenance metadata, validates the bundle before writing, and
saves it to ``models/isolation_forest_bundle_candidate.joblib`` by default.

SAFETY GUARANTEE:
    This pipeline NEVER overwrites the existing baseline model
    (``models/isolation_forest_bundle.joblib``).

Usage (from project root):
    python train_model.py
    python train_model.py --num-points 500 --data-seed 101 --model-seed 42
    python train_model.py --input-csv path/to/normal_telemetry.csv --output models/custom_candidate.joblib
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import platform
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data_generator import generate_gps_data
from src.detector import (
    DEFAULT_MODEL_PATH,
    FORBIDDEN_LABEL_COLUMNS,
    load_isolation_forest_bundle,
    predict_isolation_forest,
    save_isolation_forest_bundle,
    select_ml_feature_columns,
    train_isolation_forest,
)
from src.preprocessing import load_gps_csv, preprocess_gps_data

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CANDIDATE_MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest_bundle_candidate.joblib"

# Raw coordinate columns that must never be used as location-invariant ML inputs
RAW_COORDINATE_COLUMNS = frozenset({"latitude", "longitude"})

REQUIRED_BUNDLE_KEYS = (
    "model_type",
    "model",
    "scaler",
    "feature_columns",
    "fill_medians",
    "contamination",
    "random_state",
    "train_decision_min",
    "train_decision_max",
    "provenance",
)

REQUIRED_PROVENANCE_KEYS = (
    "algorithm",
    "hyperparameters",
    "feature_columns",
    "training_sample_count",
    "training_random_seed",
    "data_source",
    "data_sha256",
    "trained_at_utc",
    "environment",
    "preprocessing_config",
)


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hex digest of a DataFrame's UTF-8 CSV representation."""
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_preprocessing_config() -> dict[str, Any]:
    """Document the exact preprocessing configuration used during training."""
    return {
        "module": "src.preprocessing.preprocess_gps_data",
        "timestamp_parsing": "UTC ISO-8601 (errors='coerce')",
        "missing_numeric_strategy": "linear interpolation (limit_direction='both') + ffill + bfill",
        "note_causality": (
            "Bidirectional linear interpolation is non-causal; noted for offline/research transparency."
        ),
        "coordinate_bounds": {"latitude": [-90.0, 90.0], "longitude": [-180.0, 180.0]},
        "heading_wrapping": "[0, 360) degrees",
        "speed_clipping": ">= 0.0 m/s",
        "distance_formula": "Haversine (EARTH_RADIUS_METERS=6371000.0)",
        "unscored_row_rule": "has_previous_fix == (time_diff_s > 0.0); excluded from training",
        "feature_scaling": "sklearn.preprocessing.StandardScaler",
        "ml_imputation": "replace inf/-inf with NaN, fill with training-set column medians",
        "rolling_window_samples": 5,
    }


def get_environment_metadata() -> dict[str, str]:
    """Record exact runtime library versions for reproducibility."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "platform": platform.platform(),
    }


def validate_model_bundle(
    bundle: dict[str, Any],
    sample_scored_df: pd.DataFrame | None = None,
) -> None:
    """
    Validate bundle structure, feature hygiene, finite scaler stats, and provenance
    metadata before saving to disk.
    """
    missing_keys = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing_keys:
        raise ValueError(f"Model bundle missing required key(s): {missing_keys}")

    feature_cols = list(bundle["feature_columns"])
    if not feature_cols:
        raise ValueError("Model bundle 'feature_columns' cannot be empty.")

    forbidden_hit = set(feature_cols).intersection(FORBIDDEN_LABEL_COLUMNS | RAW_COORDINATE_COLUMNS)
    if forbidden_hit:
        raise ValueError(
            f"Forbidden label/metadata/coordinate column(s) found in ML features: {sorted(forbidden_hit)}"
        )

    provenance = bundle["provenance"]
    if not isinstance(provenance, dict):
        raise ValueError("Bundle 'provenance' must be a dictionary.")

    missing_prov = [k for k in REQUIRED_PROVENANCE_KEYS if k not in provenance]
    if missing_prov:
        raise ValueError(f"Bundle provenance missing required key(s): {missing_prov}")

    scaler = bundle["scaler"]
    if not np.all(np.isfinite(scaler.mean_)) or not np.all(np.isfinite(scaler.scale_)):
        raise ValueError("StandardScaler contains non-finite mean or scale values.")

    if sample_scored_df is not None and not sample_scored_df.empty:
        check_df = predict_isolation_forest(sample_scored_df.head(10), bundle)
        scored_check = check_df[check_df["ml_scored"]]
        if scored_check.empty:
            raise ValueError("Dry-run validation produced zero scored rows.")
        if scored_check["ml_anomaly_score"].isna().any():
            raise ValueError("Dry-run validation produced NaN anomaly scores on scored rows.")
        if not np.isfinite(scored_check["ml_anomaly_score"]).all():
            raise ValueError("Dry-run validation produced non-finite anomaly scores.")


def _assert_safe_output_path(output_path: Path) -> None:
    """Prevent accidental overwrite of the existing baseline model file."""
    resolved_out = output_path.resolve()
    resolved_orig = DEFAULT_MODEL_PATH.resolve()
    if resolved_out == resolved_orig:
        raise ValueError(
            f"Refusing to overwrite protected original model: {resolved_orig}. "
            f"Use a candidate path such as {DEFAULT_CANDIDATE_MODEL_PATH}."
        )


def build_candidate_bundle(
    *,
    num_points: int = 500,
    data_seed: int = 101,
    model_seed: int = 42,
    contamination: float = 0.02,
    n_estimators: int = 150,
    input_csv: Path | str | None = None,
    trained_at_utc: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Build and validate a reproducible Isolation Forest bundle with provenance metadata.

    Returns ``(bundle, preprocessed_training_df)``.
    """
    if input_csv is not None:
        csv_path = Path(input_csv)
        raw_df = load_gps_csv(csv_path)
        data_source_info = {
            "type": "CSV_FILE",
            "path": str(csv_path.resolve()),
            "is_simulated": bool(
                "is_simulated" in raw_df.columns and raw_df["is_simulated"].all()
            ),
            "scenario": (
                str(raw_df["simulation_scenario"].iloc[0])
                if "simulation_scenario" in raw_df.columns and not raw_df.empty
                else "external"
            ),
        }
        data_sha256 = compute_file_sha256(csv_path)
        effective_data_seed: int | None = None
    else:
        if num_points < 10:
            raise ValueError("num_points must be at least 10.")
        raw_df = generate_gps_data(num_points=num_points, scenario="normal", seed=data_seed)
        data_source_info = {
            "type": "SIMULATED",
            "generator": "src.data_generator.generate_gps_data",
            "is_simulated": True,
            "scenario": "normal",
            "num_points": int(num_points),
            "data_seed": int(data_seed),
        }
        data_sha256 = compute_dataframe_sha256(raw_df)
        effective_data_seed = int(data_seed)

    # Strict normal-only training check
    if "is_spoofed" in raw_df.columns and (raw_df["is_spoofed"] == 1).any():
        raise ValueError(
            "Training data must contain ONLY normal samples (found is_spoofed == 1)."
        )

    preprocessed_df = preprocess_gps_data(raw_df)
    scored_mask = preprocessed_df["has_previous_fix"].to_numpy(dtype=bool)
    scored_count = int(scored_mask.sum())
    unscored_count = int((~scored_mask).sum())

    if scored_count == 0:
        raise ValueError("No scored rows (with previous GPS fix) available for training.")

    feature_columns = select_ml_feature_columns(preprocessed_df.loc[scored_mask])
    forbidden_hit = set(feature_columns).intersection(
        FORBIDDEN_LABEL_COLUMNS | RAW_COORDINATE_COLUMNS
    )
    if forbidden_hit:
        raise ValueError(f"Forbidden columns selected as ML features: {sorted(forbidden_hit)}")

    bundle = train_isolation_forest(
        normal_df=preprocessed_df,
        feature_columns=feature_columns,
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=model_seed,
    )

    timestamp_utc = (
        trained_at_utc
        if trained_at_utc is not None
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    bundle["provenance"] = {
        "algorithm": "sklearn.ensemble.IsolationForest",
        "hyperparameters": bundle["model"].get_params(),
        "feature_columns": list(bundle["feature_columns"]),
        "training_sample_count": {
            "total_rows": int(len(preprocessed_df)),
            "scored_rows": scored_count,
            "unscored_rows_excluded": unscored_count,
        },
        "training_random_seed": {
            "model_seed": int(model_seed),
            "data_seed": effective_data_seed,
        },
        "data_source": data_source_info,
        "data_sha256": data_sha256,
        "trained_at_utc": timestamp_utc,
        "environment": get_environment_metadata(),
        "preprocessing_config": get_preprocessing_config(),
    }

    validate_model_bundle(bundle, sample_scored_df=preprocessed_df.loc[scored_mask])
    return bundle, preprocessed_df


def train_and_save_candidate(
    output_path: Path | str = DEFAULT_CANDIDATE_MODEL_PATH,
    *,
    num_points: int = 500,
    data_seed: int = 101,
    model_seed: int = 42,
    contamination: float = 0.02,
    n_estimators: int = 150,
    input_csv: Path | str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Build, validate, save, and reload-verify the candidate Isolation Forest bundle."""
    out_path = Path(output_path)
    _assert_safe_output_path(out_path)

    bundle, _ = build_candidate_bundle(
        num_points=num_points,
        data_seed=data_seed,
        model_seed=model_seed,
        contamination=contamination,
        n_estimators=n_estimators,
        input_csv=input_csv,
    )

    saved_path = save_isolation_forest_bundle(bundle, model_path=out_path)

    # Confirm reload integrity
    reloaded = load_isolation_forest_bundle(saved_path)
    validate_model_bundle(reloaded)
    return reloaded, saved_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducibly train and validate a candidate Isolation Forest model bundle."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CANDIDATE_MODEL_PATH,
        help=f"Output joblib path (default: {DEFAULT_CANDIDATE_MODEL_PATH}).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to a normal-only GPS/IMU CSV instead of synthetic generation.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=500,
        help="Number of normal simulated 1 Hz rows to generate (default: 500).",
    )
    parser.add_argument(
        "--data-seed",
        type=int,
        default=101,
        help="Random seed for simulated normal training data (default: 101).",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        default=42,
        help="Random seed for IsolationForest (default: 42).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.02,
        help="Expected outlier fraction in normal training baseline (default: 0.02).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=150,
        help="Number of trees in IsolationForest (default: 150).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bundle, saved_path = train_and_save_candidate(
        output_path=args.output,
        num_points=args.num_points,
        data_seed=args.data_seed,
        model_seed=args.model_seed,
        contamination=args.contamination,
        n_estimators=args.n_estimators,
        input_csv=args.input_csv,
    )
    prov = bundle["provenance"]
    print(f"Saved validated candidate model bundle: {saved_path}")
    print(f"Algorithm: {prov['algorithm']} | n_estimators={prov['hyperparameters']['n_estimators']} | contamination={prov['hyperparameters']['contamination']}")
    print(f"Seeds: model_seed={prov['training_random_seed']['model_seed']}, data_seed={prov['training_random_seed']['data_seed']}")
    print(f"Samples: {prov['training_sample_count']}")
    print(f"Features ({len(prov['feature_columns'])}): {prov['feature_columns']}")
    print(f"Data SHA-256: {prov['data_sha256']}")
    print(f"Trained at (UTC): {prov['trained_at_utc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
