"""Interactive Streamlit dashboard for Crop Yield prediction, SHAP, and Climate Simulation.

Launch (Windows PowerShell inside venv):
    streamlit run app_streamlit.py
    # Or, if venv path contains non-ASCII characters:
    python -m streamlit run app_streamlit.py
"""

from __future__ import annotations

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config

st.set_page_config(
    page_title="Crop Yield ML & Climate Simulator",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached Loaders & Computations
# ---------------------------------------------------------------------------
def _ensure_pipeline_artifacts() -> None:
    """Ensure preprocessed data and trained ensemble model exist before rendering."""
    config.ensure_directories()
    if not config.CLEAN_TRAIN_PATH.exists() or not config.CLEAN_TEST_PATH.exists():
        prep_mod = config.load_stage_module("1_data_prep.py")
        prep_mod.run_data_prep()
    if not config.ENSEMBLE_MODEL_PATH.exists():
        ens_mod = config.load_stage_module("2b_train_ensemble.py")
        ens_mod.train_and_save_ensemble()
    if not config.EVAL_METRICS_JSON_PATH.exists() or not config.TEST_PREDICTIONS_PATH.exists():
        eval_mod = config.load_stage_module("3a_evaluate_metrics.py")
        eval_mod.run_evaluation()
    if not config.SCENARIO_SUMMARY_CSV_PATH.exists():
        scen_mod = config.load_stage_module("4a_climate_scenarios.py")
        scen_mod.run_climate_scenarios()
        chart_mod = config.load_stage_module("4b_scenario_charts.py")
        chart_mod.run_scenario_reporting()


@st.cache_resource(show_spinner="Loading trained ensemble model...")
def load_ensemble_model() -> Any:
    """Load the persisted StackingRegressor model from artifacts/."""
    _ensure_pipeline_artifacts()
    with config.ENSEMBLE_MODEL_PATH.open("rb") as fh:
        return joblib.load(fh)


@st.cache_data(show_spinner="Loading datasets and evaluation artifacts...")
def load_project_data() -> dict[str, Any]:
    """Load cleaned train/test data, evaluation metrics, metadata, and scenario tables."""
    _ensure_pipeline_artifacts()
    train_df = pd.read_csv(config.CLEAN_TRAIN_PATH, encoding="utf-8")
    test_df = pd.read_csv(config.CLEAN_TEST_PATH, encoding="utf-8")
    test_preds_df = pd.read_csv(config.TEST_PREDICTIONS_PATH, encoding="utf-8")
    eval_metrics_json = config.load_json(config.EVAL_METRICS_JSON_PATH)
    eval_metrics_csv = pd.read_csv(config.EVAL_METRICS_CSV_PATH, encoding="utf-8")
    scenario_summary = pd.read_csv(config.SCENARIO_SUMMARY_CSV_PATH, encoding="utf-8")
    metadata = config.load_json(config.MODEL_METADATA_PATH) if config.MODEL_METADATA_PATH.exists() else {}
    cv_leaderboard = (
        pd.read_csv(config.BASE_CV_METRICS_PATH, encoding="utf-8")
        if config.BASE_CV_METRICS_PATH.exists()
        else pd.DataFrame()
    )
    return {
        "train_df": train_df,
        "test_df": test_df,
        "test_preds_df": test_preds_df,
        "eval_metrics_json": eval_metrics_json,
        "eval_metrics_csv": eval_metrics_csv,
        "scenario_summary": scenario_summary,
        "metadata": metadata,
        "cv_leaderboard": cv_leaderboard,
    }


@st.cache_data(show_spinner="Computing SHAP values for the selected sample size...")
def get_cached_shap(sample_size: int) -> tuple[Any, pd.DataFrame]:
    """Compute and cache ensemble SHAP values for interactive exploration."""
    model = load_ensemble_model()
    data = load_project_data()
    X_test = data["test_df"][config.MODEL_FEATURES]
    shap_mod = config.load_stage_module("3b_explain_shap.py")
    explanation, importance_df = shap_mod.compute_ensemble_shap(
        model=model,
        X_eval=X_test,
        max_samples=sample_size,
        seed=config.RANDOM_SEED,
    )
    return explanation, importance_df


@st.cache_data(show_spinner=False)
def run_custom_climate_simulation(
    delta_tmax: float,
    delta_tmin: float,
    rain_pct: float,
    solar_pct: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run baseline and custom climate scenario Yield predictions on the test dataset."""
    model = load_ensemble_model()
    data = load_project_data()
    test_df = data["test_df"]
    scen_mod = config.load_stage_module("4a_climate_scenarios.py")

    baseline_spec = config.ClimateScenario(name="Baseline", description="Observed climate")
    custom_spec = config.ClimateScenario(
        name="Custom_Scenario",
        description=(
            f"dTmax={delta_tmax:+.1f} C, dTmin={delta_tmin:+.1f} C, "
            f"Rain={rain_pct:+.0f}%, Solar={solar_pct:+.0f}%"
        ),
        delta_tmax_c=delta_tmax,
        delta_tmin_c=delta_tmin,
        rainfall_pct_change=rain_pct,
        solar_pct_change=solar_pct,
    )
    base_preds = scen_mod.predict_scenario_yield(model, test_df, baseline_spec)
    sim_preds = scen_mod.predict_scenario_yield(model, test_df, custom_spec)
    return base_preds, sim_preds


# ---------------------------------------------------------------------------
# Plot Builders
# ---------------------------------------------------------------------------
def build_actual_vs_predicted_fig(preds_df: pd.DataFrame, metrics: dict[str, float]) -> plt.Figure:
    """Create an Actual vs. Predicted Yield scatter plot with 1:1 reference line."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
    y_true = preds_df["Actual_Yield"].to_numpy(dtype=float)
    y_pred = preds_df["Predicted_Yield"].to_numpy(dtype=float)

    ax.scatter(y_true, y_pred, alpha=0.65, s=34, color="#0f766e", edgecolors="white", linewidth=0.4)
    lo = min(float(y_true.min()), float(y_pred.min())) * 0.95
    hi = max(float(y_true.max()), float(y_pred.max())) * 1.05
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#dc2626", linewidth=1.4, label="1:1 Perfect Fit")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Predicted Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_title("Actual vs. Predicted Crop Yield", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    annot = (
        f"RMSE = {metrics['RMSE']:.3f} t/ha\n"
        f"MAE  = {metrics['MAE']:.3f} t/ha\n"
        f"R²   = {metrics['R2']:.3f}\n"
        f"d    = {metrics['Willmott_d']:.3f}"
    )
    ax.text(
        0.05,
        0.95,
        annot,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    return fig


def build_residuals_fig(preds_df: pd.DataFrame) -> plt.Figure:
    """Create a Residuals vs. Predicted Yield diagnostic scatter plot."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=140)
    y_pred = preds_df["Predicted_Yield"].to_numpy(dtype=float)
    residuals = preds_df["Residual"].to_numpy(dtype=float)

    ax.scatter(y_pred, residuals, alpha=0.65, s=34, color="#2563eb", edgecolors="white", linewidth=0.4)
    ax.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Zero Error")
    std_res = float(np.std(residuals))
    ax.axhline(2.0 * std_res, color="#94a3b8", linestyle=":", linewidth=1.0, label="±2 SD Band")
    ax.axhline(-2.0 * std_res, color="#94a3b8", linestyle=":", linewidth=1.0)

    ax.set_xlabel("Predicted Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Residual (Observed - Predicted, t/ha)", fontsize=10, fontweight="bold")
    ax.set_title("Residual Diagnostics", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


def build_yield_distribution_fig(train_df: pd.DataFrame, test_df: pd.DataFrame) -> plt.Figure:
    """Plot Yield distribution across train and test datasets."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=140)
    ax.hist(train_df[config.TARGET], bins=25, alpha=0.65, label=f"Train (n={len(train_df)})", color="#0f766e")
    ax.hist(test_df[config.TARGET], bins=25, alpha=0.65, label=f"Test (n={len(test_df)})", color="#f59e0b")
    ax.set_xlabel("Crop Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Field Count", fontsize=10, fontweight="bold")
    ax.set_title("Observed Yield Distribution (Train vs. Test)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


def build_simulator_overlay_fig(base_preds: np.ndarray, sim_preds: np.ndarray) -> plt.Figure:
    """Compare baseline vs. custom simulated Yield distributions."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    bins = np.linspace(
        min(float(base_preds.min()), float(sim_preds.min())),
        max(float(base_preds.max()), float(sim_preds.max())),
        24,
    )
    ax.hist(base_preds, bins=bins, alpha=0.55, color="#334155", label=f"Baseline (mean={base_preds.mean():.2f} t/ha)")
    ax.hist(sim_preds, bins=bins, alpha=0.55, color="#0284c7", label=f"Simulated (mean={sim_preds.mean():.2f} t/ha)")
    ax.axvline(float(base_preds.mean()), color="#0f172a", linestyle="--", linewidth=1.6)
    ax.axvline(float(sim_preds.mean()), color="#0369a1", linestyle="-", linewidth=1.8)
    ax.set_xlabel("Predicted Crop Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Field Count", fontsize=10, fontweight="bold")
    ax.set_title("Yield Distribution Shift: Baseline vs. Custom Climate Scenario", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main Application Layout
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the interactive Streamlit application."""
    st.title("Agricultural Crop Yield Prediction & Climate Impact Dashboard")
    st.caption(
        "Pure-Python ML Stack (scikit-learn, LightGBM, XGBoost, SHAP, Streamlit) — Zero h2o / Zero Java"
    )

    data = load_project_data()
    train_df: pd.DataFrame = data["train_df"]
    test_df: pd.DataFrame = data["test_df"]
    test_preds_df: pd.DataFrame = data["test_preds_df"]
    eval_metrics: dict[str, float] = data["eval_metrics_json"]["ensemble_metrics"]
    eval_table: pd.DataFrame = data["eval_metrics_csv"]
    scenario_summary: pd.DataFrame = data["scenario_summary"]
    metadata: dict[str, Any] = data["metadata"]
    cv_leaderboard: pd.DataFrame = data["cv_leaderboard"]

    # Sidebar: Interactive Climate Simulator Controls
    st.sidebar.header("Interactive Climate Simulator")
    st.sidebar.markdown("Adjust climate shifts to run real-time Yield predictions against Baseline:")

    preset_names = ["Custom Sliders"] + [s.name for s in config.DEFAULT_CLIMATE_SCENARIOS]
    selected_preset = st.sidebar.selectbox("Load Scenario Preset", options=preset_names, index=0)

    default_tmax, default_tmin, default_rain, default_solar = 1.5, 1.5, -10.0, 0.0
    if selected_preset != "Custom Sliders":
        matched = next(s for s in config.DEFAULT_CLIMATE_SCENARIOS if s.name == selected_preset)
        default_tmax = float(matched.delta_tmax_c)
        default_tmin = float(matched.delta_tmin_c)
        default_rain = float(matched.rainfall_pct_change)
        default_solar = float(matched.solar_pct_change)

    delta_tmax = st.sidebar.slider("ΔTmax (°C)", min_value=-4.0, max_value=6.0, value=default_tmax, step=0.5)
    delta_tmin = st.sidebar.slider("ΔTmin (°C)", min_value=-4.0, max_value=6.0, value=default_tmin, step=0.5)
    rain_pct = st.sidebar.slider("Rainfall (% change)", min_value=-50.0, max_value=50.0, value=default_rain, step=5.0)
    solar_pct = st.sidebar.slider("Solar_Radiation (% change)", min_value=-30.0, max_value=30.0, value=default_solar, step=2.0)

    st.sidebar.divider()
    st.sidebar.markdown("**Model Stack Info**")
    st.sidebar.write(f"Model: `{metadata.get('model_type', 'StackingRegressor')}`")
    st.sidebar.write(f"Meta-learner: `{metadata.get('meta_learner', 'RidgeCV')}`")
    st.sidebar.write(f"Features: `{len(config.FEATURES)}` raw + `{len(config.ENGINEERED_FEATURES)}` engineered")
    st.sidebar.write(f"Random Seed: `{config.RANDOM_SEED}`")

    tab_overview, tab_perf, tab_shap, tab_climate = st.tabs(
        [
            "Overview & Data",
            "Model Performance",
            "SHAP & Feature Importance",
            "Interactive Climate Simulator",
        ]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Overview & Data
    # -----------------------------------------------------------------------
    with tab_overview:
        st.subheader("Dataset Overview & Summary Statistics")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Train Samples", f"{len(train_df):,}")
        c2.metric("Test Samples", f"{len(test_df):,}")
        c3.metric("Raw Features", f"{len(config.FEATURES)}")
        c4.metric("Engineered Features", f"{len(config.ENGINEERED_FEATURES)}")
        c5.metric(
            "Mean Yield (Test)",
            f"{test_df[config.TARGET].mean():.2f} t/ha",
            delta=f"SD {test_df[config.TARGET].std():.2f}",
            delta_color="off",
        )

        col_left, col_right = st.columns([1.2, 1.0])
        with col_left:
            split_choice = st.radio("Preview Dataset Split", ["Test Set (Cleaned)", "Train Set (Cleaned)"], horizontal=True)
            preview_df = test_df if split_choice.startswith("Test") else train_df
            st.dataframe(preview_df.head(20), width="stretch", height=340)
        with col_right:
            dist_fig = build_yield_distribution_fig(train_df, test_df)
            st.pyplot(dist_fig, clear_figure=True)

        st.markdown("#### Feature & Target Summary Statistics (Cleaned Test Set)")
        stats_df = test_df[config.MODEL_FEATURES + [config.TARGET]].describe().T[
            ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        ]
        st.dataframe(stats_df.round(3), width="stretch")

    # -----------------------------------------------------------------------
    # Tab 2: Model Performance
    # -----------------------------------------------------------------------
    with tab_perf:
        st.subheader("Ensemble Evaluation Metrics (Held-Out Test Set)")
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("RMSE", f"{eval_metrics['RMSE']:.4f} t/ha")
        k2.metric("MAE", f"{eval_metrics['MAE']:.4f} t/ha")
        k3.metric("R²", f"{eval_metrics['R2']:.4f}")
        k4.metric("Relative Bias (RB%)", f"{eval_metrics['RB_pct']:+.3f}%")
        k5.metric("Willmott d", f"{eval_metrics['Willmott_d']:.4f}")

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            avp_fig = build_actual_vs_predicted_fig(test_preds_df, eval_metrics)
            st.pyplot(avp_fig, clear_figure=True)
        with p_col2:
            res_fig = build_residuals_fig(test_preds_df)
            st.pyplot(res_fig, clear_figure=True)

        st.markdown("#### Test-Set Comparison: Stacking Ensemble vs. Base Models")
        st.dataframe(eval_table, width="stretch", hide_index=True)

        if metadata.get("meta_weights"):
            st.markdown("#### Stacking Meta-Regressor Weights (RidgeCV)")
            weights_df = pd.DataFrame(
                [
                    {"Base Model": name, "Meta Weight": weight}
                    for name, weight in metadata["meta_weights"].items()
                ]
            )
            st.dataframe(weights_df, width="stretch", hide_index=True)

        if not cv_leaderboard.empty:
            with st.expander("Base Models 5-Fold Cross-Validation Leaderboard"):
                st.dataframe(cv_leaderboard, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Tab 3: SHAP & Feature Importance
    # -----------------------------------------------------------------------
    with tab_shap:
        st.subheader("SHAP Explainability & Top Drivers of Crop Yield")
        max_avail = min(len(test_df), 240)
        default_shap_n = min(100, max_avail)
        sample_size = st.slider(
            "SHAP Evaluation Sample Size (lower = faster interactive response on Windows)",
            min_value=min(25, max_avail),
            max_value=max_avail,
            value=default_shap_n,
            step=25 if max_avail >= 50 else 5,
        )

        explanation, importance_df = get_cached_shap(sample_size)
        shap_mod = config.load_stage_module("3b_explain_shap.py")

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            bar_fig = shap_mod.create_shap_bar_figure(importance_df, top_n=15)
            st.pyplot(bar_fig, clear_figure=True)
        with s_col2:
            beeswarm_fig = shap_mod.create_shap_beeswarm_figure(explanation, max_display=15)
            st.pyplot(beeswarm_fig, clear_figure=True)

        st.markdown(f"#### Ranked Feature Importance Table (n={sample_size} test observations)")
        st.dataframe(importance_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Tab 4: Interactive Climate Simulator
    # -----------------------------------------------------------------------
    with tab_climate:
        st.subheader("Real-Time Climate Change Scenario Simulator")
        st.info(
            f"Active Simulation: ΔTmax = {delta_tmax:+.1f} °C | ΔTmin = {delta_tmin:+.1f} °C | "
            f"Rainfall = {rain_pct:+.0f}% | Solar Radiation = {solar_pct:+.0f}%"
        )

        base_preds, sim_preds = run_custom_climate_simulation(delta_tmax, delta_tmin, rain_pct, solar_pct)
        base_mean = float(np.mean(base_preds))
        sim_mean = float(np.mean(sim_preds))
        diff_t_ha = sim_mean - base_mean
        pct_diff = 100.0 * diff_t_ha / base_mean if not np.isclose(base_mean, 0.0) else 0.0
        declining_pct = float(100.0 * np.mean((sim_preds - base_preds) < -1e-6))

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Baseline Yield", f"{base_mean:.3f} t/ha")
        m2.metric("Simulated Yield", f"{sim_mean:.3f} t/ha", delta=f"{diff_t_ha:+.3f} t/ha")
        m3.metric("Relative Change", f"{pct_diff:+.2f}%")
        m4.metric("Simulated Median", f"{float(np.median(sim_preds)):.3f} t/ha")
        m5.metric("Fields Declining", f"{declining_pct:.1f}%")

        # Append custom scenario to predefined summary for side-by-side comparison
        custom_row = pd.DataFrame(
            [
                {
                    "scenario": "Custom_Interactive",
                    "description": (
                        f"Interactive: dTmax={delta_tmax:+.1f} C, dTmin={delta_tmin:+.1f} C, "
                        f"Rain={rain_pct:+.0f}%, Solar={solar_pct:+.0f}%"
                    ),
                    "delta_tmax_c": delta_tmax,
                    "delta_tmin_c": delta_tmin,
                    "rainfall_pct_change": rain_pct,
                    "solar_pct_change": solar_pct,
                    "mean_yield_t_ha": round(sim_mean, 4),
                    "std_yield_t_ha": round(float(np.std(sim_preds, ddof=1)), 4),
                    "median_yield_t_ha": round(float(np.median(sim_preds)), 4),
                    "p10_yield_t_ha": round(float(np.quantile(sim_preds, 0.10)), 4),
                    "p90_yield_t_ha": round(float(np.quantile(sim_preds, 0.90)), 4),
                    "diff_vs_baseline_t_ha": round(diff_t_ha, 4),
                    "pct_change_vs_baseline": round(pct_diff, 2),
                    "fields_declining_pct": round(declining_pct, 1),
                }
            ]
        )
        combined_summary = pd.concat([scenario_summary, custom_row], ignore_index=True)

        chart_mod = config.load_stage_module("4b_scenario_charts.py")
        c_left, c_right = st.columns(2)
        with c_left:
            overlay_fig = build_simulator_overlay_fig(base_preds, sim_preds)
            st.pyplot(overlay_fig, clear_figure=True)
        with c_right:
            pct_fig = chart_mod.create_percent_change_figure(combined_summary)
            st.pyplot(pct_fig, clear_figure=True)

        st.markdown("#### Mean Yield Comparison Across All Scenarios (Including Custom)")
        yield_bar_fig = chart_mod.create_yield_comparison_figure(combined_summary)
        st.pyplot(yield_bar_fig, clear_figure=True)

        st.markdown("#### Scenario Impact Summary Table")
        display_cols = [
            "scenario",
            "delta_tmax_c",
            "delta_tmin_c",
            "rainfall_pct_change",
            "solar_pct_change",
            "mean_yield_t_ha",
            "diff_vs_baseline_t_ha",
            "pct_change_vs_baseline",
            "fields_declining_pct",
        ]
        st.dataframe(combined_summary[display_cols], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
