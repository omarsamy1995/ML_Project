"""Simulate climate change scenarios and predict crop Yield impacts.

Owner: Member 7 — Climate Scenarios
Responsibilities:
    - Apply climate perturbations (delta Tmax, delta Tmin, % Rainfall, % Solar_Radiation)
      to the evaluation dataset while enforcing physical bounds.
    - Recompute weather-dependent engineered features consistently via 1_data_prep.py.
    - Predict crop Yield (t/ha) under each scenario using the saved ensemble model.
    - Save per-observation scenario predictions CSV for downstream reporting & charts.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd

import config


def apply_climate_scenario(
    df: pd.DataFrame,
    scenario: config.ClimateScenario,
) -> pd.DataFrame:
    """Apply a ClimateScenario perturbation and recompute derived features.

    Args:
        df: DataFrame containing at least the 18 canonical config.FEATURES.
        scenario: ClimateScenario specifying shifts to Tmax, Tmin, Rainfall, Solar_Radiation.

    Returns:
        Perturbed DataFrame with updated MODEL_FEATURES ready for model inference.
    """
    prep_mod = config.load_stage_module("1_data_prep.py")
    perturbed = df[config.FEATURES].copy()

    # Apply additive temperature shifts (degrees C)
    perturbed["Tmax"] = perturbed["Tmax"] + float(scenario.delta_tmax_c)
    perturbed["Tmin"] = perturbed["Tmin"] + float(scenario.delta_tmin_c)

    # Apply multiplicative percentage shifts to rainfall and solar radiation
    rain_mult = max(0.0, 1.0 + float(scenario.rainfall_pct_change) / 100.0)
    solar_mult = max(0.0, 1.0 + float(scenario.solar_pct_change) / 100.0)
    perturbed["Rainfall"] = perturbed["Rainfall"] * rain_mult
    perturbed["Solar_Radiation"] = perturbed["Solar_Radiation"] * solar_mult

    # Clip perturbed climate variables to physical bounds
    for col in ("Tmax", "Tmin", "Rainfall", "Solar_Radiation"):
        low, high = config.FEATURE_BOUNDS[col]
        perturbed[col] = perturbed[col].clip(lower=low, upper=high)

    # Preserve physical ordering Tmin <= Tmax - 0.5
    perturbed["Tmin"] = np.minimum(perturbed["Tmin"], perturbed["Tmax"] - 0.5)

    # Recompute engineered features (Tmean, Diurnal_Temp_Range, Moisture_Thermal_Index, etc.)
    perturbed_full = prep_mod.add_domain_features(perturbed)
    return perturbed_full[config.MODEL_FEATURES]


def predict_scenario_yield(
    model: Any,
    df: pd.DataFrame,
    scenario: config.ClimateScenario,
) -> np.ndarray:
    """Predict crop Yield (t/ha) under a single climate scenario.

    Args:
        model: Trained ensemble regressor.
        df: Evaluation DataFrame containing canonical FEATURES.
        scenario: ClimateScenario to simulate.

    Returns:
        1D NumPy array of predicted Yields (t/ha).
    """
    X_scen = apply_climate_scenario(df, scenario)
    preds = np.asarray(model.predict(X_scen), dtype=float)
    return np.clip(preds, 0.0, None)


def run_climate_scenarios(
    scenarios: list[config.ClimateScenario] | None = None,
) -> pd.DataFrame:
    """Simulate all climate scenarios against baseline and save prediction table.

    Args:
        scenarios: Optional list of ClimateScenario objects (defaults to config.DEFAULT_CLIMATE_SCENARIOS).

    Returns:
        Long-format DataFrame of per-observation scenario Yield predictions and deltas.
    """
    log = config.setup_logging("4a_climate_scenarios")
    config.ensure_directories()

    if not config.ENSEMBLE_MODEL_PATH.exists() or not config.CLEAN_TEST_PATH.exists():
        ens_mod = config.load_stage_module("2b_train_ensemble.py")
        ens_mod.train_and_save_ensemble()

    with config.ENSEMBLE_MODEL_PATH.open("rb") as fh:
        model = joblib.load(fh)
    eval_df = pd.read_csv(config.CLEAN_TEST_PATH, encoding="utf-8")

    active_scenarios = scenarios or config.DEFAULT_CLIMATE_SCENARIOS
    baseline_spec = config.ClimateScenario(
        name="Baseline",
        description="Historical observed climate conditions (no perturbation).",
    )
    baseline_preds = predict_scenario_yield(model, eval_df, baseline_spec)
    safe_baseline = np.where(np.isclose(baseline_preds, 0.0), 1e-6, baseline_preds)

    frames: list[pd.DataFrame] = []
    log.info("Simulating %d climate scenarios across %d field observations...", len(active_scenarios), len(eval_df))

    for scen in active_scenarios:
        preds = baseline_preds if scen.name == "Baseline" else predict_scenario_yield(model, eval_df, scen)
        diff = preds - baseline_preds
        pct = 100.0 * diff / safe_baseline

        scen_df = pd.DataFrame(
            {
                "row_id": np.arange(len(eval_df)),
                "scenario": scen.name,
                "description": scen.description,
                "delta_tmax_c": scen.delta_tmax_c,
                "delta_tmin_c": scen.delta_tmin_c,
                "rainfall_pct_change": scen.rainfall_pct_change,
                "solar_pct_change": scen.solar_pct_change,
                "baseline_yield_t_ha": np.round(baseline_preds, 4),
                "predicted_yield_t_ha": np.round(preds, 4),
                "diff_vs_baseline_t_ha": np.round(diff, 4),
                "pct_change_vs_baseline": np.round(pct, 3),
            }
        )
        frames.append(scen_df)
        log.info(
            "  %-24s | Mean Yield: %.3f t/ha | Delta: %+.3f t/ha (%+.2f%%)",
            scen.name,
            float(np.mean(preds)),
            float(np.mean(diff)),
            float(100.0 * (np.mean(preds) - np.mean(baseline_preds)) / np.mean(safe_baseline)),
        )

    all_preds = pd.concat(frames, ignore_index=True)
    all_preds.to_csv(config.SCENARIO_PREDICTIONS_CSV_PATH, index=False, encoding="utf-8")
    log.info("Saved scenario prediction table to %s (%d rows).", config.SCENARIO_PREDICTIONS_CSV_PATH, len(all_preds))
    return all_preds


if __name__ == "__main__":
    run_climate_scenarios()
