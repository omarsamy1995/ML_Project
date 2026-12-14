"""Evaluate the trained ensemble model and export agronomic & ML metrics.

Owner: Member 5 — Evaluation Metrics
Responsibilities:
    - Load the saved StackingRegressor model and cleaned test dataset.
    - Compute RMSE, MAE, R^2, Relative Bias (RB%), and Willmott's index of agreement (d).
    - Benchmark individual base models on the same test split when artifacts exist.
    - Export summary metrics cleanly to JSON and CSV (UTF-8 encoded).
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import config


def compute_relative_bias_pct(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Relative Bias (RB%) = 100 * sum(y_pred - y_true) / sum(y_true).

    Positive values indicate systematic over-prediction; negative values indicate
    under-prediction.
    """
    denom = float(np.sum(y_true))
    if np.isclose(denom, 0.0):
        return 0.0
    return float(100.0 * np.sum(y_pred - y_true) / denom)


def compute_willmott_d(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Willmott's Index of Agreement (d), bounded in [0, 1].

    Formula:
        d = 1 - sum((y_pred - y_true)^2) / sum((|y_pred - mean(y_true)| + |y_true - mean(y_true)|)^2)
    """
    y_mean = float(np.mean(y_true))
    numerator = float(np.sum(np.square(y_pred - y_true)))
    denominator = float(np.sum(np.square(np.abs(y_pred - y_mean) + np.abs(y_true - y_mean))))
    if np.isclose(denominator, 0.0):
        return 1.0
    return float(1.0 - (numerator / denominator))


def compute_all_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute RMSE, MAE, R^2, RB%, and Willmott d for regression predictions.

    Args:
        y_true: Observed target values (Yield in t/ha).
        y_pred: Model-predicted target values (Yield in t/ha).

    Returns:
        Dictionary of metric names to float values.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "RMSE": float(root_mean_squared_error(yt, yp)),
        "MAE": float(mean_absolute_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        "RB_pct": compute_relative_bias_pct(yt, yp),
        "Willmott_d": compute_willmott_d(yt, yp),
    }


def load_ensemble_and_test_data() -> tuple[Any, pd.DataFrame]:
    """Load the saved ensemble model and clean test dataset, training first if absent."""
    if not config.ENSEMBLE_MODEL_PATH.exists() or not config.CLEAN_TEST_PATH.exists():
        ens_mod = config.load_stage_module("2b_train_ensemble.py")
        ens_mod.train_and_save_ensemble()

    with config.ENSEMBLE_MODEL_PATH.open("rb") as fh:
        model = joblib.load(fh)
    test_df = pd.read_csv(config.CLEAN_TEST_PATH, encoding="utf-8")
    return model, test_df


def run_evaluation() -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate the saved ensemble (and available base models) on the test split.

    Returns:
        Tuple of (ensemble metrics JSON payload, comparison DataFrame).
    """
    log = config.setup_logging("3a_evaluate_metrics")
    config.ensure_directories()

    ensemble, test_df = load_ensemble_and_test_data()
    X_test = test_df[config.MODEL_FEATURES]
    y_test = test_df[config.TARGET].to_numpy(dtype=float)

    y_pred = np.asarray(ensemble.predict(X_test), dtype=float)
    ensemble_metrics = compute_all_metrics(y_test, y_pred)

    # Refresh test predictions CSV for downstream visualization
    pred_df = pd.DataFrame(
        {
            "Actual_Yield": y_test,
            "Predicted_Yield": y_pred,
            "Residual": y_test - y_pred,
        }
    )
    pred_df.to_csv(config.TEST_PREDICTIONS_PATH, index=False, encoding="utf-8")

    # Build comparison table including individual base models if saved
    rows: list[dict[str, Any]] = [
        {
            "model_name": "stacking_ensemble",
            **{k: round(v, 4) for k, v in ensemble_metrics.items()},
            "n_test_samples": int(len(y_test)),
        }
    ]
    if config.BASE_MODELS_DIR.exists():
        for model_file in sorted(config.BASE_MODELS_DIR.glob("*.joblib")):
            with model_file.open("rb") as fh:
                base_model = joblib.load(fh)
            base_pred = np.asarray(base_model.predict(X_test), dtype=float)
            base_metrics = compute_all_metrics(y_test, base_pred)
            rows.append(
                {
                    "model_name": model_file.stem,
                    **{k: round(v, 4) for k, v in base_metrics.items()},
                    "n_test_samples": int(len(y_test)),
                }
            )

    summary_df = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    summary_df.to_csv(config.EVAL_METRICS_CSV_PATH, index=False, encoding="utf-8")

    json_payload: dict[str, Any] = {
        "ensemble_metrics": {k: round(v, 4) for k, v in ensemble_metrics.items()},
        "units": {
            "RMSE": "t/ha",
            "MAE": "t/ha",
            "R2": "unitless",
            "RB_pct": "%",
            "Willmott_d": "unitless [0, 1]",
        },
        "n_test_samples": int(len(y_test)),
        "observed_yield_mean_t_ha": round(float(np.mean(y_test)), 4),
        "predicted_yield_mean_t_ha": round(float(np.mean(y_pred)), 4),
        "model_comparison": rows,
    }
    config.save_json(json_payload, config.EVAL_METRICS_JSON_PATH)

    log.info("=== Ensemble Test Evaluation (n=%d) ===", len(y_test))
    log.info("  RMSE       : %.4f t/ha", ensemble_metrics["RMSE"])
    log.info("  MAE        : %.4f t/ha", ensemble_metrics["MAE"])
    log.info("  R^2        : %.4f", ensemble_metrics["R2"])
    log.info("  RB%%        : %+.3f%%", ensemble_metrics["RB_pct"])
    log.info("  Willmott d : %.4f", ensemble_metrics["Willmott_d"])
    log.info("Saved metrics JSON to %s and CSV to %s.", config.EVAL_METRICS_JSON_PATH, config.EVAL_METRICS_CSV_PATH)
    return json_payload, summary_df


if __name__ == "__main__":
    run_evaluation()
