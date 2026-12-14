"""Build, train, evaluate, and save the stacked ensemble regression model.

Owner: Member 4 — Ensemble & Stacking
Responsibilities:
    - Combine base models from 2a_train_base_models.py into a StackingRegressor.
    - Use a regularized linear meta-regressor (RidgeCV) for stable blending and
      exact Shapley linearity during explainability.
    - Evaluate ensemble performance on the held-out test set (RMSE, MAE, R^2).
    - Persist the trained ensemble model via joblib and export test predictions + metadata.
"""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold

import config


def build_stacking_ensemble(seed: int = config.RANDOM_SEED) -> StackingRegressor:
    """Construct the StackingRegressor combining all base model families.

    Args:
        seed: Deterministic random seed for base estimators and stacking CV folds.

    Returns:
        Unfitted StackingRegressor with a RidgeCV meta-regressor.
    """
    base_mod = config.load_stage_module("2a_train_base_models.py")
    base_models = base_mod.build_base_models(seed=seed)
    estimators = [(name, est) for name, est in base_models.items()]

    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    meta_learner = RidgeCV(alphas=np.logspace(-3, 3, 25))

    return StackingRegressor(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=cv,
        passthrough=False,
        n_jobs=1,  # Keep deterministic & avoid nested Windows multiprocessing overhead
    )


def ensure_clean_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train_clean.csv and test_clean.csv, running Stage 1 prep if missing."""
    if not config.CLEAN_TRAIN_PATH.exists() or not config.CLEAN_TEST_PATH.exists():
        prep_mod = config.load_stage_module("1_data_prep.py")
        prep_mod.run_data_prep()
    train_df = pd.read_csv(config.CLEAN_TRAIN_PATH, encoding="utf-8")
    test_df = pd.read_csv(config.CLEAN_TEST_PATH, encoding="utf-8")
    return train_df, test_df


def train_and_save_ensemble() -> tuple[StackingRegressor, dict[str, Any]]:
    """Train the stacking ensemble, evaluate on test data, and save artifacts.

    Returns:
        Tuple of (fitted StackingRegressor, metadata dictionary).
    """
    log = config.setup_logging("2b_train_ensemble")
    config.ensure_directories()

    train_df, test_df = ensure_clean_datasets()
    X_train = train_df[config.MODEL_FEATURES]
    y_train = train_df[config.TARGET]
    X_test = test_df[config.MODEL_FEATURES]
    y_test = test_df[config.TARGET]

    log.info(
        "Training StackingRegressor on %d training rows (%d features)...",
        len(X_train),
        X_train.shape[1],
    )
    start = time.perf_counter()
    ensemble = build_stacking_ensemble(seed=config.RANDOM_SEED)
    ensemble.fit(X_train, y_train)
    elapsed_sec = time.perf_counter() - start

    # Evaluate on held-out test set
    y_pred = ensemble.predict(X_test)
    test_rmse = float(root_mean_squared_error(y_test, y_pred))
    test_mae = float(mean_absolute_error(y_test, y_pred))
    test_r2 = float(r2_score(y_test, y_pred))

    # Extract meta-learner weights
    meta = ensemble.final_estimator_
    base_names = [name for name, _ in ensemble.estimators]
    meta_weights = {
        name: round(float(weight), 4)
        for name, weight in zip(base_names, np.ravel(meta.coef_))
    }
    meta_intercept = round(float(meta.intercept_), 4)
    chosen_alpha = round(float(meta.alpha_), 6)

    log.info(
        "Ensemble training complete in %.2fs | Test RMSE: %.4f t/ha | MAE: %.4f t/ha | R2: %.4f",
        elapsed_sec,
        test_rmse,
        test_mae,
        test_r2,
    )
    log.info("RidgeCV alpha=%.6f | Intercept=%.4f | Base model weights: %s", chosen_alpha, meta_intercept, meta_weights)

    # Save ensemble artifact using binary stream (Windows Unicode-path safe)
    with config.ENSEMBLE_MODEL_PATH.open("wb") as fh:
        joblib.dump(ensemble, fh)

    # Save test prediction details
    pred_df = pd.DataFrame(
        {
            "Actual_Yield": y_test.to_numpy(dtype=float),
            "Predicted_Yield": np.asarray(y_pred, dtype=float),
            "Residual": y_test.to_numpy(dtype=float) - np.asarray(y_pred, dtype=float),
        }
    )
    pred_df.to_csv(config.TEST_PREDICTIONS_PATH, index=False, encoding="utf-8")

    metadata: dict[str, Any] = {
        "model_type": "StackingRegressor",
        "meta_learner": "RidgeCV",
        "meta_alpha": chosen_alpha,
        "meta_intercept": meta_intercept,
        "meta_weights": meta_weights,
        "base_models": base_names,
        "raw_features": config.FEATURES,
        "engineered_features": config.ENGINEERED_FEATURES,
        "model_features": config.MODEL_FEATURES,
        "target": config.TARGET,
        "random_seed": config.RANDOM_SEED,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "training_seconds": round(elapsed_sec, 2),
        "test_metrics": {
            "RMSE": round(test_rmse, 4),
            "MAE": round(test_mae, 4),
            "R2": round(test_r2, 4),
        },
    }
    config.save_json(metadata, config.MODEL_METADATA_PATH)

    log.info("Saved ensemble model to %s.", config.ENSEMBLE_MODEL_PATH)
    log.info("Saved test predictions to %s.", config.TEST_PREDICTIONS_PATH)
    log.info("Saved model metadata to %s.", config.MODEL_METADATA_PATH)
    return ensemble, metadata


if __name__ == "__main__":
    train_and_save_ensemble()
