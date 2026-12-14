"""Compute SHAP explainability values, rank Yield drivers, and export plots.

Owner: Member 6 — SHAP Explainability
Responsibilities:
    - Load the saved StackingRegressor ensemble and test dataset.
    - Compute exact ensemble SHAP values by leveraging Shapley linearity across
      tree base models weighted by the linear RidgeCV meta-learner (with safe
      model-agnostic fallback if any estimator is non-tree).
    - Rank features by mean |SHAP| impact and save shap_feature_importance.csv.
    - Export clean SHAP beeswarm summary and horizontal bar plots (PNG).
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import StackingRegressor

import config

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _compute_single_estimator_shap(
    estimator: Any,
    X_explain: pd.DataFrame,
    X_background: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[np.ndarray, float]:
    """Compute SHAP values and expected value for a single base estimator.

    Prefers fast, exact TreeExplainer; gracefully falls back to model-agnostic
    shap.Explainer if the estimator is unsupported by TreeExplainer.
    """
    try:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(X_explain, check_additivity=False)
        expected = explainer.expected_value
        base_val = float(np.asarray(expected).ravel()[0])
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr, base_val
    except Exception as exc:
        logger.warning(
            "TreeExplainer unavailable for %s (%s). Falling back to Permutation/Generic Explainer.",
            type(estimator).__name__,
            exc,
        )
        explainer = shap.Explainer(estimator.predict, X_background)
        explanation = explainer(X_explain)
        arr = np.asarray(explanation.values, dtype=float)
        base_val = float(np.mean(np.asarray(explanation.base_values, dtype=float)))
        return arr, base_val


def compute_ensemble_shap(
    model: Any,
    X_eval: pd.DataFrame,
    max_samples: int = 200,
    seed: int = config.RANDOM_SEED,
    logger: logging.Logger | None = None,
) -> tuple[shap.Explanation, pd.DataFrame]:
    """Compute SHAP values and feature importance rankings for the yield model.

    For a StackingRegressor with a linear meta-learner (e.g., RidgeCV), uses the
    exact linearity property of Shapley values:
        phi_stack(x) = sum_k w_k * phi_k(x)
        E[f_stack]   = intercept + sum_k w_k * E[f_k]

    Args:
        model: Fitted StackingRegressor or compatible regressor.
        X_eval: Feature DataFrame with MODEL_FEATURES columns.
        max_samples: Maximum number of rows to explain (keeps runtime snappy on Windows).
        seed: Random seed for deterministic subsampling when len(X_eval) > max_samples.
        logger: Optional logger instance.

    Returns:
        Tuple of (shap.Explanation object, ranked importance DataFrame).
    """
    log = logger or config.setup_logging("3b_explain_shap")
    feature_names = list(X_eval.columns)

    if len(X_eval) > max_samples:
        X_sample = X_eval.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    else:
        X_sample = X_eval.reset_index(drop=True)

    bg_size = min(60, len(X_sample))
    X_background = X_sample.sample(n=bg_size, random_state=seed)

    if isinstance(model, StackingRegressor) and hasattr(model.final_estimator_, "coef_"):
        weights = np.ravel(model.final_estimator_.coef_).astype(float)
        intercept = float(model.final_estimator_.intercept_)
        total_shap = np.zeros((len(X_sample), len(feature_names)), dtype=float)
        total_base = intercept

        for (est_name, _), fitted_est, weight in zip(model.estimators, model.estimators_, weights):
            if np.isclose(weight, 0.0):
                continue
            est_shap, est_base = _compute_single_estimator_shap(
                fitted_est,
                X_explain=X_sample,
                X_background=X_background,
                logger=log,
            )
            total_shap += weight * est_shap
            total_base += weight * est_base
            log.info("Computed SHAP contribution for base model '%s' (meta weight=%.4f).", est_name, weight)

        base_values = np.full(len(X_sample), total_base, dtype=float)
    else:
        total_shap, total_base = _compute_single_estimator_shap(
            model,
            X_explain=X_sample,
            X_background=X_background,
            logger=log,
        )
        base_values = np.full(len(X_sample), total_base, dtype=float)

    explanation = shap.Explanation(
        values=total_shap,
        base_values=base_values,
        data=X_sample.to_numpy(dtype=float),
        feature_names=feature_names,
    )

    mean_abs = np.mean(np.abs(total_shap), axis=0)
    mean_signed = np.mean(total_shap, axis=0)
    total_abs_sum = float(np.sum(mean_abs)) or 1.0

    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.round(mean_abs, 5),
                "mean_signed_shap": np.round(mean_signed, 5),
                "importance_pct": np.round(100.0 * mean_abs / total_abs_sum, 2),
                "feature_group": [
                    "Engineered" if f in config.ENGINEERED_FEATURES else "Raw" for f in feature_names
                ],
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.insert(0, "rank", np.arange(1, len(importance_df) + 1))
    return explanation, importance_df


def create_shap_bar_figure(importance_df: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    """Build a clean horizontal bar chart of top SHAP Yield drivers."""
    top_df = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

    colors = ["#2b7a78" if grp == "Raw" else "#d97706" for grp in top_df["feature_group"]]
    bars = ax.barh(top_df["feature"], top_df["mean_abs_shap"], color=colors, edgecolor="none", height=0.72)

    max_val = float(top_df["mean_abs_shap"].max()) if len(top_df) else 1.0
    for bar, pct in zip(bars, top_df["importance_pct"]):
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.3f} t/ha ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#1f2937",
        )

    ax.set_xlim(0, max_val * 1.32)
    ax.set_xlabel("Mean |SHAP Value| (impact on predicted Yield, t/ha)", fontsize=10, fontweight="bold")
    ax.set_title(f"Top {len(top_df)} Crop Yield Drivers (Ensemble SHAP Importance)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact legend distinguishing raw vs engineered features
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2b7a78", label="Raw Feature"),
        Patch(facecolor="#d97706", label="Engineered Feature"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return fig


def create_shap_beeswarm_figure(explanation: shap.Explanation, max_display: int = 15) -> plt.Figure:
    """Build a SHAP beeswarm summary figure safely without blocking UI."""
    plt.close("all")
    fig = plt.figure(figsize=(9.5, 6.2), dpi=150)
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title("SHAP Summary (Direction & Magnitude of Yield Effects)", fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    return plt.gcf()


def run_shap_explainability(max_samples: int = 200) -> pd.DataFrame:
    """Execute Stage 3b SHAP analysis and export CSV + PNG visualizations.

    Args:
        max_samples: Number of evaluation rows used for SHAP computation.

    Returns:
        Ranked feature importance DataFrame.
    """
    log = config.setup_logging("3b_explain_shap")
    config.ensure_directories()

    if not config.ENSEMBLE_MODEL_PATH.exists() or not config.CLEAN_TEST_PATH.exists():
        ens_mod = config.load_stage_module("2b_train_ensemble.py")
        ens_mod.train_and_save_ensemble()

    with config.ENSEMBLE_MODEL_PATH.open("rb") as fh:
        model = joblib.load(fh)
    test_df = pd.read_csv(config.CLEAN_TEST_PATH, encoding="utf-8")
    X_test = test_df[config.MODEL_FEATURES]

    log.info("Running SHAP explainability on up to %d test observations...", min(max_samples, len(X_test)))
    explanation, importance_df = compute_ensemble_shap(
        model=model,
        X_eval=X_test,
        max_samples=max_samples,
        seed=config.RANDOM_SEED,
        logger=log,
    )

    importance_df.to_csv(config.SHAP_IMPORTANCE_CSV_PATH, index=False, encoding="utf-8")
    log.info("Top 10 Yield Drivers (by Mean |SHAP| in t/ha):")
    for _, row in importance_df.head(10).iterrows():
        log.info(
            "  #%2d %-24s | Mean |SHAP|: %.4f t/ha (%5.2f%%) | Group: %s",
            int(row["rank"]),
            row["feature"],
            float(row["mean_abs_shap"]),
            float(row["importance_pct"]),
            row["feature_group"],
        )

    bar_fig = create_shap_bar_figure(importance_df, top_n=15)
    bar_fig.savefig(config.SHAP_BAR_PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(bar_fig)

    beeswarm_fig = create_shap_beeswarm_figure(explanation, max_display=15)
    beeswarm_fig.savefig(config.SHAP_SUMMARY_PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(beeswarm_fig)

    log.info("Saved SHAP importance CSV to %s.", config.SHAP_IMPORTANCE_CSV_PATH)
    log.info("Saved SHAP bar plot to %s.", config.SHAP_BAR_PLOT_PATH)
    log.info("Saved SHAP beeswarm plot to %s.", config.SHAP_SUMMARY_PLOT_PATH)
    return importance_df


if __name__ == "__main__":
    run_shap_explainability()
