# Agricultural Crop Yield Prediction, SHAP Explainability & Climate Scenario Simulator

A modular, production-style machine learning repository for predicting crop **Yield (t/ha)** from multispectral vegetation indices, soil properties, topography, and seasonal climate features—built with **100% pure Python** (**zero `h2o` and zero Java/JVM dependencies**).

Designed for an **8-person team** working in parallel with clear module ownership, shared configuration (`config.py`), deterministic seeds, Windows/PowerShell `venv` compatibility (`pathlib.Path` + explicit UTF-8 I/O), and an interactive **Streamlit** results dashboard.

---

## Project Structure

```text
Advanced_Machine_Learning/
├── config.py                     # Member 1: Paths, schema, seeds, scenarios, synthetic fallback
├── 1_data_prep.py                # Member 2: Validation, imputation, outlier clipping, feature engineering
├── 2a_train_base_models.py       # Member 3: CV training for RF, HistGBR, LightGBM, XGBoost
├── 2b_train_ensemble.py          # Member 4: StackingRegressor (RidgeCV meta-learner) + joblib export
├── 3a_evaluate_metrics.py        # Member 5: RMSE, MAE, R², RB%, Willmott d + JSON/CSV reports
├── 3b_explain_shap.py            # Member 6: Ensemble SHAP values, rankings, beeswarm & bar plots
├── 4a_climate_scenarios.py       # Member 7: Climate perturbation engine & scenario Yield predictions
├── 4b_scenario_charts.py         # Member 8: Baseline comparison tables & publication-ready charts
├── app_streamlit.py              # Interactive Streamlit dashboard (4 tabs + live climate simulator)
├── requirements.txt              # Pure-Python ML & visualization dependencies
├── data/                         # train.csv, test.csv, train_clean.csv, test_clean.csv
├── artifacts/                    # Saved joblib models, preprocessing report, model metadata
└── outputs/                      # Metrics (CSV/JSON), SHAP plots, climate tables & comparison charts
```

---

## Input Features & Target

- **Canonical Input Features (`FEATURES`, 18 columns)**:
  `NDVI`, `EVI`, `GNDVI`, `GCVI`, `WDRVI`, `Sand`, `Silt`, `Clay`, `OM`, `pH`, `BD`, `DEM`, `Slope`, `Aspect`, `Tmax`, `Tmin`, `Solar_Radiation`, `Rainfall`
- **Engineered Agronomic Features (`ENGINEERED_FEATURES`, 5 columns)**:
  `Tmean`, `Diurnal_Temp_Range`, `Moisture_Thermal_Index`, `Vigor_Composite`, `Soil_Fertility_Ratio`
- **Target (`TARGET`)**: `Yield` (tonnes per hectare, `t/ha`)

> **Automatic Fallback Data:** If `train.csv` and `test.csv` are not found in the project root or `data/`, `config.py` automatically generates a realistic synthetic agronomic dataset (1,200 rows, 80/20 split) so every module runs end-to-end immediately. To use your own data, simply place `train.csv` and `test.csv` (with the 18 `FEATURES` + `Yield`) in the project root folder or inside `data/`.

---

## Windows PowerShell (`venv`) Setup

Open PowerShell in the project folder and run:

```powershell
# 1. Create virtual environment (skip if venv already exists)
python -m venv venv

# 2. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 3. Upgrade pip and install all pure-Python dependencies
# Using `python -m pip` avoids launcher issues if the folder path contains non-ASCII characters
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Execution Policy Note:** If PowerShell blocks `Activate.ps1`, run:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> or invoke the interpreter directly via `.\venv\Scripts\python.exe`.

---

## Execution Order (End-to-End Pipeline)

Run each stage sequentially from PowerShell inside the activated `venv`:

```powershell
python config.py
python 1_data_prep.py
python 2a_train_base_models.py
python 2b_train_ensemble.py
python 3a_evaluate_metrics.py
python 3b_explain_shap.py
python 4a_climate_scenarios.py
python 4b_scenario_charts.py
```

---

## Launch the Interactive Streamlit Dashboard

```powershell
streamlit run app_streamlit.py
```

*(If your folder path contains non-ASCII characters and the `streamlit.exe` shim fails, use the module form instead:)*

```powershell
python -m streamlit run app_streamlit.py
```

The dashboard provides four interactive tabs:
1. **Overview & Data**: Dataset shapes, feature/target summary statistics, interactive table preview, and Yield distribution histogram.
2. **Model Performance**: KPI cards (`RMSE`, `MAE`, `R²`, `RB%`, `Willmott d`), actual vs. predicted scatter plot, residual diagnostics, and base-model comparison table.
3. **SHAP & Feature Importance**: Interactive sample-size slider, ranked SHAP table, horizontal importance bar chart, and beeswarm summary plot.
4. **Interactive Climate Simulator**: Sidebar sliders for `ΔTmax (°C)`, `ΔTmin (°C)`, `Rainfall (% change)`, and `Solar_Radiation (% change)` driving real-time Yield predictions and comparison charts against Baseline and predefined climate scenarios.

---

## 8-Person Team Ownership & Integration Map

| Member | Role | Owned Module | Key Inputs | Key Outputs / Integration Contract |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | Config & Data Setup | `config.py` | Raw `train.csv` / `test.csv` (or none) | Shared paths (`BASE_DIR`, `DATA_DIR`, `ARTIFACTS_DIR`, `OUTPUTS_DIR`), `FEATURES`, `TARGET`, `RANDOM_SEED`, `DEFAULT_CLIMATE_SCENARIOS`, synthetic fallback generator |
| **Member 2** | Data Preprocessing | `1_data_prep.py` | `data/train.csv`, `data/test.csv` | `data/train_clean.csv`, `data/test_clean.csv`, `artifacts/data_prep_report.json`, reusable `add_domain_features()` |
| **Member 3** | Base Models | `2a_train_base_models.py` | `data/train_clean.csv` | `artifacts/base_models/*.joblib` (RF, HistGBR, LightGBM, XGBoost), `outputs/base_models_cv_metrics.csv`, reusable `build_base_models()` |
| **Member 4** | Ensemble & Stacking | `2b_train_ensemble.py` | `data/train_clean.csv`, `data/test_clean.csv`, base specs | `artifacts/ensemble_stacking_model.joblib`, `artifacts/model_metadata.json`, `outputs/ensemble_test_predictions.csv` |
| **Member 5** | Evaluation Metrics | `3a_evaluate_metrics.py` | `ensemble_stacking_model.joblib`, `data/test_clean.csv` | `outputs/evaluation_metrics.json`, `outputs/evaluation_metrics.csv` (`RMSE`, `MAE`, `R²`, `RB%`, `Willmott d`) |
| **Member 6** | SHAP Explainability | `3b_explain_shap.py` | `ensemble_stacking_model.joblib`, `data/test_clean.csv` | `outputs/shap_feature_importance.csv`, `outputs/shap_summary_beeswarm.png`, `outputs/shap_feature_importance_bar.png` |
| **Member 7** | Climate Scenarios | `4a_climate_scenarios.py` | `ensemble_stacking_model.joblib`, `data/test_clean.csv`, scenarios | `outputs/climate_scenario_predictions.csv`, reusable `apply_climate_scenario()` & `predict_scenario_yield()` |
| **Member 8** | Scenario Comparison & Charts | `4b_scenario_charts.py` | `outputs/climate_scenario_predictions.csv` | `outputs/climate_scenario_summary.csv`, `outputs/climate_scenario_summary.json`, `outputs/scenario_yield_comparison.png`, `outputs/scenario_percent_change.png` |
| **Shared / Integration** | Interactive App | `app_streamlit.py` | All saved artifacts & stage functions | Live 4-tab Streamlit dashboard + real-time climate scenario simulator |

### Parallel Development Workflow
1. **Member 1** locks `config.py` first so all file paths, `FEATURES`, `TARGET`, and `ClimateScenario` dataclasses are stable contracts.
2. **Member 2** implements cleaning & feature engineering (`1_data_prep.py`) and publishes `train_clean.csv` / `test_clean.csv`.
3. **Members 3 & 4** develop base models and stacking in parallel using `build_base_models()` as the interface.
4. **Members 5, 6, 7 & 8** develop evaluation, SHAP explainability, climate simulation, and comparison charts independently against the `ensemble_stacking_model.joblib` and CSV contracts.
5. **All modules** reuse canonical functions without code duplication via `config.load_stage_module(...)` and integrate automatically into `app_streamlit.py`.
