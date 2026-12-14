"""Train diverse base regression models with K-fold cross-validation.

Owner: Member 3 — Base Models
Responsibilities:
    - Define distinct model families (RandomForest, HistGradientBoosting, LightGBM, XGBoost).
    - Run deterministic K-fold cross-validation to benchmark RMSE, MAE, and R^2.
    - Fit each base model on the full cleaned training set and persist via joblib.
    - Save a cross-validation leaderboard CSV for comparison and ensemble planning.
"""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

import config


def build_base_models(seed: int = config.RANDOM_SEED) -> dict[str, RegressorMixin]:
    """Instantiate all base regression models with deterministic hyperparameters.

    Args:
        seed: Random seed applied across all stochastic estimators.

    Returns:
        Mapping of model_name -> unfitted scikit-learn compatible regressor.
    """
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=15,
            l2_regularization=0.1,
            random_state=seed,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=0.5,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
        "xgboost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def evaluate_model_cv(
    model: RegressorMixin,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
) -> dict[str, float]:
    """Evaluate a regressor using K-fold cross-validation.

    Args:
        model: Unfitted regressor to clone and evaluate across folds.
        X: Feature DataFrame.
        y: Target Series.
        cv: KFold splitter.

    Returns:
        Dictionary with mean and std of RMSE, MAE, and R^2 across folds.
    """
    fold_rmse: list[float] = []
    fold_mae: list[float] = []
    fold_r2: list[float] = []

    for train_idx, val_idx in cv.split(X):
        est = clone(model)
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = est.predict(X.iloc[val_idx])
        y_val = y.iloc[val_idx]

        fold_rmse.append(float(root_mean_squared_error(y_val, preds)))
        fold_mae.append(float(mean_absolute_error(y_val, preds)))
        fold_r2.append(float(r2_score(y_val, preds)))

    return {
        "cv_rmse_mean": float(np.mean(fold_rmse)),
        "cv_rmse_std": float(np.std(fold_rmse)),
        "cv_mae_mean": float(np.mean(fold_mae)),
        "cv_mae_std": float(np.std(fold_mae)),
        "cv_r2_mean": float(np.mean(fold_r2)),
        "cv_r2_std": float(np.std(fold_r2)),
    }


def load_clean_training_data() -> pd.DataFrame:
    """Load train_clean.csv, automatically running Stage 1 prep if absent."""
    if not config.CLEAN_TRAIN_PATH.exists():
        prep_mod = config.load_stage_module("1_data_prep.py")
        prep_mod.run_data_prep()
    return pd.read_csv(config.CLEAN_TRAIN_PATH, encoding="utf-8")


def train_and_save_base_models() -> pd.DataFrame:
    """Run K-fold CV and fit/save all base regression models.

    Returns:
        Leaderboard DataFrame sorted by ascending CV RMSE.
    """
    log = config.setup_logging("2a_train_base_models")
    config.ensure_directories()

    train_df = load_clean_training_data()
    X_train = train_df[config.MODEL_FEATURES]
    y_train = train_df[config.TARGET]

    cv = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    models = build_base_models(seed=config.RANDOM_SEED)
    results: list[dict[str, Any]] = []

    log.info(
        "Training %d base model families on %d rows x %d features (%d-fold CV).",
        len(models),
        X_train.shape[0],
        X_train.shape[1],
        config.CV_FOLDS,
    )

    for name, model in models.items():
        start = time.perf_counter()
        cv_scores = evaluate_model_cv(model, X_train, y_train, cv=cv)

        fitted_model = clone(model)
        fitted_model.fit(X_train, y_train)
        elapsed_sec = time.perf_counter() - start

        model_path = config.BASE_MODELS_DIR / f"{name}.joblib"
        # Use binary file handle to avoid non-ASCII path issues on Windows
        with model_path.open("wb") as fh:
            joblib.dump(fitted_model, fh)

        row = {
            "model_name": name,
            **{k: round(v, 4) for k, v in cv_scores.items()},
            "fit_and_cv_seconds": round(elapsed_sec, 2),
            "artifact_path": str(model_path.relative_to(config.BASE_DIR)),
        }
        results.append(row)
        log.info(
            "%-24s | CV RMSE: %.4f (+/- %.4f) | CV MAE: %.4f | CV R2: %.4f | %.2fs",
            name,
            cv_scores["cv_rmse_mean"],
            cv_scores["cv_rmse_std"],
            cv_scores["cv_mae_mean"],
            cv_scores["cv_r2_mean"],
            elapsed_sec,
        )

    leaderboard = pd.DataFrame(results).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    leaderboard.to_csv(config.BASE_CV_METRICS_PATH, index=False, encoding="utf-8")
    log.info("Saved base model CV leaderboard to %s.", config.BASE_CV_METRICS_PATH)
    return leaderboard


if __name__ == "__main__":
    train_and_save_base_models()
