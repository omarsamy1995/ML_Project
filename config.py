"""Shared configuration, paths, schema definitions, logging, and fallback data generator.

Owner: Member 1 — Config & Data Setup
Responsibilities:
    - Centralize project directory paths using pathlib.Path (Windows-safe).
    - Define canonical input FEATURES, ENGINEERED_FEATURES, MODEL_FEATURES, and TARGET.
    - Provide deterministic RANDOM_SEED and standardized UTF-8 logging/IO helpers.
    - Define default climate change scenarios for downstream simulation and reporting.
    - Generate a realistic synthetic agricultural dataset if train.csv/test.csv are missing.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project Directory Paths (Windows & non-ASCII path safe via pathlib.Path)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
BASE_MODELS_DIR: Path = ARTIFACTS_DIR / "base_models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Canonical raw & processed dataset file locations
RAW_TRAIN_PATH: Path = DATA_DIR / "train.csv"
RAW_TEST_PATH: Path = DATA_DIR / "test.csv"
CLEAN_TRAIN_PATH: Path = DATA_DIR / "train_clean.csv"
CLEAN_TEST_PATH: Path = DATA_DIR / "test_clean.csv"

# Artifact & output file locations
DATA_PREP_REPORT_PATH: Path = ARTIFACTS_DIR / "data_prep_report.json"
ENSEMBLE_MODEL_PATH: Path = ARTIFACTS_DIR / "ensemble_stacking_model.joblib"
MODEL_METADATA_PATH: Path = ARTIFACTS_DIR / "model_metadata.json"

BASE_CV_METRICS_PATH: Path = OUTPUTS_DIR / "base_models_cv_metrics.csv"
TEST_PREDICTIONS_PATH: Path = OUTPUTS_DIR / "ensemble_test_predictions.csv"
EVAL_METRICS_JSON_PATH: Path = OUTPUTS_DIR / "evaluation_metrics.json"
EVAL_METRICS_CSV_PATH: Path = OUTPUTS_DIR / "evaluation_metrics.csv"

SHAP_IMPORTANCE_CSV_PATH: Path = OUTPUTS_DIR / "shap_feature_importance.csv"
SHAP_SUMMARY_PLOT_PATH: Path = OUTPUTS_DIR / "shap_summary_beeswarm.png"
SHAP_BAR_PLOT_PATH: Path = OUTPUTS_DIR / "shap_feature_importance_bar.png"

SCENARIO_PREDICTIONS_CSV_PATH: Path = OUTPUTS_DIR / "climate_scenario_predictions.csv"
SCENARIO_SUMMARY_CSV_PATH: Path = OUTPUTS_DIR / "climate_scenario_summary.csv"
SCENARIO_SUMMARY_JSON_PATH: Path = OUTPUTS_DIR / "climate_scenario_summary.json"
SCENARIO_YIELD_CHART_PATH: Path = OUTPUTS_DIR / "scenario_yield_comparison.png"
SCENARIO_PCT_CHART_PATH: Path = OUTPUTS_DIR / "scenario_percent_change.png"

# ---------------------------------------------------------------------------
# Feature Schema & Determinism
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
CV_FOLDS: int = 5
TARGET: str = "Yield"  # Crop yield in tonnes per hectare (t/ha)

FEATURES: list[str] = [
    "NDVI",
    "EVI",
    "GNDVI",
    "GCVI",
    "WDRVI",
    "Sand",
    "Silt",
    "Clay",
    "OM",
    "pH",
    "BD",
    "DEM",
    "Slope",
    "Aspect",
    "Tmax",
    "Tmin",
    "Solar_Radiation",
    "Rainfall",
]

ENGINEERED_FEATURES: list[str] = [
    "Tmean",
    "Diurnal_Temp_Range",
    "Moisture_Thermal_Index",
    "Vigor_Composite",
    "Soil_Fertility_Ratio",
]

MODEL_FEATURES: list[str] = FEATURES + ENGINEERED_FEATURES

# Physical clipping bounds used for safe data cleaning & climate perturbation
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "NDVI": (-1.0, 1.0),
    "EVI": (-1.0, 1.0),
    "GNDVI": (-1.0, 1.0),
    "GCVI": (0.0, 15.0),
    "WDRVI": (-1.0, 1.0),
    "Sand": (0.0, 100.0),
    "Silt": (0.0, 100.0),
    "Clay": (0.0, 100.0),
    "OM": (0.0, 20.0),
    "pH": (3.5, 10.0),
    "BD": (0.7, 2.1),
    "DEM": (-100.0, 5000.0),
    "Slope": (0.0, 60.0),
    "Aspect": (0.0, 360.0),
    "Tmax": (-5.0, 55.0),
    "Tmin": (-20.0, 40.0),
    "Solar_Radiation": (2.0, 40.0),
    "Rainfall": (0.0, 3000.0),
}


# ---------------------------------------------------------------------------
# Climate Scenario Definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClimateScenario:
    """Immutable specification of a climate perturbation scenario.

    Attributes:
        name: Human-readable scenario name.
        description: Agronomic summary of the scenario.
        delta_tmax_c: Additive shift to Tmax in degrees Celsius.
        delta_tmin_c: Additive shift to Tmin in degrees Celsius.
        rainfall_pct_change: Multiplicative percent shift to Rainfall (e.g., -20.0 for -20%).
        solar_pct_change: Multiplicative percent shift to Solar_Radiation (e.g., +5.0 for +5%).
    """

    name: str
    description: str
    delta_tmax_c: float = 0.0
    delta_tmin_c: float = 0.0
    rainfall_pct_change: float = 0.0
    solar_pct_change: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario specification to a plain dictionary."""
        return asdict(self)


DEFAULT_CLIMATE_SCENARIOS: list[ClimateScenario] = [
    ClimateScenario(
        name="Baseline",
        description="Historical observed climate conditions (no perturbation).",
        delta_tmax_c=0.0,
        delta_tmin_c=0.0,
        rainfall_pct_change=0.0,
        solar_pct_change=0.0,
    ),
    ClimateScenario(
        name="Moderate_Warming_RCP45",
        description="Moderate warming (+1.5 C Tmax, +1.5 C Tmin, -10% Rainfall, +3% Solar).",
        delta_tmax_c=1.5,
        delta_tmin_c=1.5,
        rainfall_pct_change=-10.0,
        solar_pct_change=3.0,
    ),
    ClimateScenario(
        name="Severe_Warming_RCP85",
        description="Severe warming & drying (+3.0 C Tmax, +2.5 C Tmin, -20% Rainfall, +6% Solar).",
        delta_tmax_c=3.0,
        delta_tmin_c=2.5,
        rainfall_pct_change=-20.0,
        solar_pct_change=6.0,
    ),
    ClimateScenario(
        name="Severe_Drought",
        description="Acute drought stress (+2.0 C Tmax, +1.0 C Tmin, -35% Rainfall, +8% Solar).",
        delta_tmax_c=2.0,
        delta_tmin_c=1.0,
        rainfall_pct_change=-35.0,
        solar_pct_change=8.0,
    ),
    ClimateScenario(
        name="Warm_and_Wet",
        description="Warmer wetter season (+1.5 C Tmax, +1.5 C Tmin, +20% Rainfall, -4% Solar).",
        delta_tmax_c=1.5,
        delta_tmin_c=1.5,
        rainfall_pct_change=20.0,
        solar_pct_change=-4.0,
    ),
    ClimateScenario(
        name="Cool_and_Humid",
        description="Cooler cloudier season (-1.0 C Tmax, -0.5 C Tmin, +15% Rainfall, -8% Solar).",
        delta_tmax_c=-1.0,
        delta_tmin_c=-0.5,
        rainfall_pct_change=15.0,
        solar_pct_change=-8.0,
    ),
]


# ---------------------------------------------------------------------------
# Directory, Logging, JSON & Module Loading Helpers
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    """Create all project data, artifact, and output directories if absent."""
    for directory in (DATA_DIR, ARTIFACTS_DIR, BASE_MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure a clean UTF-8-safe logger for CLI scripts and modules.

    Args:
        name: Logger name (typically __name__ or module label).
        level: Logging severity level.

    Returns:
        Configured logging.Logger instance.
    """
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def save_json(data: dict[str, Any] | list[Any], path: Path) -> None:
    """Write JSON data to disk using explicit UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    """Read JSON data from disk using explicit UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_stage_module(filename: str) -> ModuleType:
    """Dynamically import a numbered pipeline script (e.g., '1_data_prep.py').

    Python syntax does not allow `import 1_data_prep`, so this helper lets
    downstream scripts and Streamlit reuse canonical functions owned by other
    team members without duplicating code.

    Args:
        filename: Python filename relative to BASE_DIR.

    Returns:
        Loaded module object.
    """
    module_path = BASE_DIR / filename
    if not module_path.exists():
        raise FileNotFoundError(f"Pipeline module not found: {module_path}")
    module_name = f"stage_{module_path.stem}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic Agronomic Fallback Dataset Generator
# ---------------------------------------------------------------------------
def generate_synthetic_crop_dataset(
    n_samples: int = 1200,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic synthetic agricultural crop yield dataset.

    Models physically grounded relationships between multispectral vegetation
    indices, soil texture/chemistry, topography, seasonal weather, and crop
    Yield (t/ha), including nonlinear heat-stress and moisture-response curves.

    Args:
        n_samples: Total number of field observations to synthesize.
        seed: Random seed for reproducible generation.

    Returns:
        DataFrame containing FEATURES + [TARGET].
    """
    rng = np.random.default_rng(seed)

    # Soil texture (Sand + Silt + Clay = 100%)
    raw_soil = rng.dirichlet(alpha=[3.2, 3.8, 2.5], size=n_samples) * 100.0
    sand = np.clip(raw_soil[:, 0], 10.0, 78.0)
    silt = np.clip(raw_soil[:, 1], 10.0, 68.0)
    clay = np.clip(raw_soil[:, 2], 8.0, 60.0)
    total_soil = sand + silt + clay
    sand = (sand / total_soil) * 100.0
    silt = (silt / total_soil) * 100.0
    clay = 100.0 - sand - silt

    # Soil chemistry and physical structure
    om = np.clip(rng.normal(loc=3.1, scale=1.1, size=n_samples), 0.7, 6.8)
    ph = np.clip(rng.normal(loc=6.6, scale=0.65, size=n_samples), 4.9, 8.3)
    bd = np.clip(1.48 - 0.06 * om + rng.normal(0.0, 0.08, size=n_samples), 1.02, 1.72)

    # Topography
    dem = np.clip(rng.gamma(shape=3.0, scale=120.0, size=n_samples) + 40.0, 40.0, 1450.0)
    slope = np.clip(rng.exponential(scale=3.2, size=n_samples), 0.0, 22.0)
    aspect = rng.uniform(0.0, 360.0, size=n_samples)

    # Seasonal climate
    tmax = np.clip(
        29.5 - 0.0045 * dem + rng.normal(0.0, 2.8, size=n_samples),
        19.0,
        39.5,
    )
    dtr = np.clip(rng.normal(loc=11.5, scale=2.1, size=n_samples), 5.5, 18.5)
    tmin = np.clip(tmax - dtr, 5.0, 25.0)
    solar_rad = np.clip(
        18.5 + 0.28 * (tmax - 28.0) + rng.normal(0.0, 2.4, size=n_samples),
        11.0,
        27.5,
    )
    rainfall = np.clip(
        rng.normal(loc=580.0, scale=145.0, size=n_samples) + 0.08 * dem,
        210.0,
        1050.0,
    )

    # Latent canopy vigor influenced by soil, moisture, and temperature
    moisture_factor = 1.0 - np.abs(rainfall - 610.0) / 700.0
    heat_penalty = np.maximum(0.0, tmax - 31.0) * 0.035
    vigor_latent = (
        0.58
        + 0.045 * (om - 3.0)
        - 0.12 * (bd - 1.30)
        + 0.14 * moisture_factor
        - heat_penalty
        + rng.normal(0.0, 0.075, size=n_samples)
    )

    # Multispectral vegetation indices
    ndvi = np.clip(vigor_latent, 0.22, 0.91)
    evi = np.clip(0.82 * ndvi - 0.04 + rng.normal(0.0, 0.04, size=n_samples), 0.14, 0.79)
    gndvi = np.clip(0.88 * ndvi + 0.03 + rng.normal(0.0, 0.035, size=n_samples), 0.20, 0.87)
    gcvi = np.clip(
        (gndvi / np.maximum(1.0 - gndvi, 0.12)) * 1.15 + rng.normal(0.0, 0.35, size=n_samples),
        0.8,
        8.5,
    )
    # WDRVI approximation with alpha = 0.2
    alpha = 0.2
    nir_red_ratio = (1.0 + ndvi) / np.maximum(1.0 - ndvi, 0.08)
    wdrvi = np.clip(
        (alpha * nir_red_ratio - 1.0) / (alpha * nir_red_ratio + 1.0)
        + rng.normal(0.0, 0.03, size=n_samples),
        -0.55,
        0.65,
    )

    # Nonlinear agronomic yield model (t/ha)
    canopy_term = 5.4 * ndvi + 2.4 * evi + 1.1 * gndvi + 0.18 * gcvi + 0.55 * wdrvi
    soil_term = (
        0.42 * om
        - 0.55 * np.square(ph - 6.7)
        - 1.35 * (bd - 1.25)
        + 0.015 * silt
        - 0.008 * np.maximum(0.0, sand - 55.0)
    )
    topo_term = -0.055 * slope - 0.0007 * dem + 0.08 * np.cos(np.deg2rad(aspect - 180.0))

    # Climate response: heat stress above 30 C, warm-night respiration, optimal rainfall ~620 mm
    heat_stress = -0.34 * np.maximum(0.0, tmax - 30.0) - 0.045 * np.square(
        np.maximum(0.0, tmax - 30.0)
    )
    night_stress = -0.14 * np.maximum(0.0, tmin - 17.5)
    rain_effect = (
        1.45 * np.exp(-0.5 * np.square((rainfall - 620.0) / 215.0))
        - 0.0065 * np.maximum(0.0, 420.0 - rainfall)
    )
    radiation_effect = 0.11 * (solar_rad - 18.0) * np.clip(rainfall / 500.0, 0.45, 1.15)

    noise = rng.normal(0.0, 0.32, size=n_samples)
    crop_yield = np.clip(
        1.15 + canopy_term + soil_term + topo_term + heat_stress + night_stress + rain_effect + radiation_effect + noise,
        1.2,
        14.5,
    )

    df = pd.DataFrame(
        {
            "NDVI": np.round(ndvi, 4),
            "EVI": np.round(evi, 4),
            "GNDVI": np.round(gndvi, 4),
            "GCVI": np.round(gcvi, 4),
            "WDRVI": np.round(wdrvi, 4),
            "Sand": np.round(sand, 2),
            "Silt": np.round(silt, 2),
            "Clay": np.round(clay, 2),
            "OM": np.round(om, 3),
            "pH": np.round(ph, 2),
            "BD": np.round(bd, 3),
            "DEM": np.round(dem, 1),
            "Slope": np.round(slope, 2),
            "Aspect": np.round(aspect, 1),
            "Tmax": np.round(tmax, 2),
            "Tmin": np.round(tmin, 2),
            "Solar_Radiation": np.round(solar_rad, 2),
            "Rainfall": np.round(rainfall, 1),
            TARGET: np.round(crop_yield, 3),
        }
    )
    return df


def resolve_or_create_raw_datasets(
    n_samples: int = 1200,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
    logger: logging.Logger | None = None,
) -> tuple[Path, Path]:
    """Locate train.csv and test.csv, or generate synthetic fallback data automatically.

    Search order:
        1. Project root directory (`BASE_DIR / 'train.csv'`, `BASE_DIR / 'test.csv'`).
        2. Data directory (`DATA_DIR / 'train.csv'`, `DATA_DIR / 'test.csv'`).
        3. Automatic synthetic fallback written to `DATA_DIR / 'train.csv'` and `DATA_DIR / 'test.csv'`.

    Args:
        n_samples: Total synthetic rows to create if fallback is triggered.
        test_size: Fraction of synthetic rows assigned to test.csv.
        seed: Deterministic random seed for data generation and splitting.
        logger: Optional logger for status messages.

    Returns:
        Tuple of (train_csv_path, test_csv_path).
    """
    ensure_directories()
    log = logger or setup_logging("config")

    root_train = BASE_DIR / "train.csv"
    root_test = BASE_DIR / "test.csv"
    if root_train.exists() and root_test.exists():
        log.info("Using user datasets from project root: %s and %s", root_train.name, root_test.name)
        return root_train, root_test

    if RAW_TRAIN_PATH.exists() and RAW_TEST_PATH.exists():
        log.info("Using datasets from data directory: %s", DATA_DIR)
        return RAW_TRAIN_PATH, RAW_TEST_PATH

    log.warning(
        "train.csv or test.csv not found in project root or %s. "
        "Generating realistic synthetic fallback dataset (%d rows, seed=%d).",
        DATA_DIR,
        n_samples,
        seed,
    )
    df = generate_synthetic_crop_dataset(n_samples=n_samples, seed=seed)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))
    split_idx = int(len(df) * (1.0 - test_size))
    train_df = df.iloc[indices[:split_idx]].reset_index(drop=True)
    test_df = df.iloc[indices[split_idx:]].reset_index(drop=True)

    train_df.to_csv(RAW_TRAIN_PATH, index=False, encoding="utf-8")
    test_df.to_csv(RAW_TEST_PATH, index=False, encoding="utf-8")
    log.info(
        "Saved synthetic fallback datasets: train=%s (%d rows), test=%s (%d rows).",
        RAW_TRAIN_PATH,
        len(train_df),
        RAW_TEST_PATH,
        len(test_df),
    )
    return RAW_TRAIN_PATH, RAW_TEST_PATH


if __name__ == "__main__":
    log = setup_logging("config")
    ensure_directories()
    train_path, test_path = resolve_or_create_raw_datasets(logger=log)
    log.info("Config initialized successfully. Raw data ready: %s | %s", train_path, test_path)
