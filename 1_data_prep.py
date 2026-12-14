"""Data validation, cleaning, outlier handling, and agronomic feature engineering.

Owner: Member 2 — Data Preprocessing
Responsibilities:
    - Load train.csv and test.csv (or trigger synthetic fallback via config.py).
    - Validate schema (FEATURES + TARGET) and coerce numeric types safely.
    - Impute missing values using train-only medians (zero data leakage).
    - Clip extreme outliers using physical bounds and train-fitted quantile caps.
    - Add domain-relevant vegetation, climate, and soil ratio features.
    - Save cleaned datasets (train_clean.csv, test_clean.csv) and prep report JSON.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

import config


def validate_schema(
    df: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str,
) -> None:
    """Ensure all required columns are present in a DataFrame.

    Args:
        df: Input DataFrame to validate.
        required_columns: Expected column names.
        dataset_name: Label used in error messages (e.g., 'train' or 'test').

    Raises:
        ValueError: If any required column is missing.
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset '{dataset_name}' is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-relevant agronomic features from raw FEATURES.

    Keeps all 18 canonical FEATURES unchanged and appends ENGINEERED_FEATURES:
        - Tmean: Mean growing-season temperature ((Tmax + Tmin) / 2).
        - Diurnal_Temp_Range: Daily thermal amplitude (Tmax - Tmin).
        - Moisture_Thermal_Index: De Martonne-style moisture ratio (Rainfall / (Tmean + 10)).
        - Vigor_Composite: Mean canopy greenness ((NDVI + EVI + GNDVI) / 3).
        - Soil_Fertility_Ratio: Organic matter relative to soil compaction (OM / BD).

    Args:
        df: DataFrame containing at least the 18 canonical config.FEATURES.

    Returns:
        Copy of df containing canonical FEATURES plus ENGINEERED_FEATURES.
    """
    validate_schema(df, config.FEATURES, dataset_name="feature_engineering_input")
    out = df.copy()

    tmean = (out["Tmax"] + out["Tmin"]) / 2.0
    out["Tmean"] = tmean
    out["Diurnal_Temp_Range"] = np.maximum(out["Tmax"] - out["Tmin"], 0.5)
    out["Moisture_Thermal_Index"] = out["Rainfall"] / np.maximum(tmean + 10.0, 1.0)
    out["Vigor_Composite"] = (out["NDVI"] + out["EVI"] + out["GNDVI"]) / 3.0
    out["Soil_Fertility_Ratio"] = out["OM"] / np.maximum(out["BD"], 0.1)
    return out


def clean_and_engineer(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    logger: logging.Logger | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean train/test datasets safely without leakage and add engineered features.

    Args:
        train_raw: Raw training DataFrame.
        test_raw: Raw test DataFrame.
        logger: Optional logger instance.

    Returns:
        Tuple of (train_clean, test_clean, prep_report_dict).
    """
    log = logger or config.setup_logging("1_data_prep")
    required = config.FEATURES + [config.TARGET]
    validate_schema(train_raw, required, dataset_name="train")
    validate_schema(test_raw, required, dataset_name="test")

    train_df = train_raw[required].copy()
    test_df = test_raw[required].copy()

    # Coerce all columns to numeric cleanly
    for col in required:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce")

    missing_before_train = {col: int(train_df[col].isna().sum()) for col in required}
    missing_before_test = {col: int(test_df[col].isna().sum()) for col in required}

    # Drop rows with missing or non-finite target values
    train_valid_mask = np.isfinite(train_df[config.TARGET].to_numpy(dtype=float))
    test_valid_mask = np.isfinite(test_df[config.TARGET].to_numpy(dtype=float))
    dropped_train = int((~train_valid_mask).sum())
    dropped_test = int((~test_valid_mask).sum())
    if dropped_train > 0 or dropped_test > 0:
        log.warning(
            "Dropped rows with invalid target '%s': train=%d, test=%d.",
            config.TARGET,
            dropped_train,
            dropped_test,
        )
    train_df = train_df.loc[train_valid_mask].reset_index(drop=True)
    test_df = test_df.loc[test_valid_mask].reset_index(drop=True)

    # Fit train-only medians and quantile bounds for leakage-free imputation & clipping
    imputation_medians: dict[str, float] = {}
    clip_bounds: dict[str, list[float]] = {}
    clipped_counts_train: dict[str, int] = {}
    clipped_counts_test: dict[str, int] = {}

    for col in config.FEATURES:
        median_val = float(train_df[col].median())
        if not np.isfinite(median_val):
            raise ValueError(f"Feature '{col}' contains no finite values in train dataset.")
        imputation_medians[col] = round(median_val, 6)

        train_df[col] = train_df[col].replace([np.inf, -np.inf], np.nan).fillna(median_val)
        test_df[col] = test_df[col].replace([np.inf, -np.inf], np.nan).fillna(median_val)

        phys_low, phys_high = config.FEATURE_BOUNDS[col]
        q_low = float(train_df[col].quantile(0.002))
        q_high = float(train_df[col].quantile(0.998))
        lower = max(phys_low, q_low)
        upper = min(phys_high, q_high)
        if lower >= upper:
            lower, upper = phys_low, phys_high

        clipped_counts_train[col] = int(((train_df[col] < lower) | (train_df[col] > upper)).sum())
        clipped_counts_test[col] = int(((test_df[col] < lower) | (test_df[col] > upper)).sum())
        clip_bounds[col] = [round(lower, 4), round(upper, 4)]

        train_df[col] = train_df[col].clip(lower=lower, upper=upper)
        test_df[col] = test_df[col].clip(lower=lower, upper=upper)

    # Enforce physical temperature ordering (Tmin <= Tmax - 0.5)
    train_df["Tmin"] = np.minimum(train_df["Tmin"], train_df["Tmax"] - 0.5)
    test_df["Tmin"] = np.minimum(test_df["Tmin"], test_df["Tmax"] - 0.5)

    # Ensure non-negative yield target
    train_df[config.TARGET] = train_df[config.TARGET].clip(lower=0.0)
    test_df[config.TARGET] = test_df[config.TARGET].clip(lower=0.0)

    # Append domain-relevant engineered features
    train_clean = add_domain_features(train_df)
    test_clean = add_domain_features(test_df)

    # Order columns consistently: FEATURES + ENGINEERED_FEATURES + [TARGET]
    ordered_cols = config.MODEL_FEATURES + [config.TARGET]
    train_clean = train_clean[ordered_cols]
    test_clean = test_clean[ordered_cols]

    report: dict[str, Any] = {
        "train_rows_raw": int(len(train_raw)),
        "test_rows_raw": int(len(test_raw)),
        "train_rows_clean": int(len(train_clean)),
        "test_rows_clean": int(len(test_clean)),
        "dropped_invalid_target_train": dropped_train,
        "dropped_invalid_target_test": dropped_test,
        "raw_features": config.FEATURES,
        "engineered_features": config.ENGINEERED_FEATURES,
        "model_features": config.MODEL_FEATURES,
        "target": config.TARGET,
        "missing_before_train": missing_before_train,
        "missing_before_test": missing_before_test,
        "imputation_medians": imputation_medians,
        "clip_bounds": clip_bounds,
        "clipped_counts_train": clipped_counts_train,
        "clipped_counts_test": clipped_counts_test,
    }
    return train_clean, test_clean, report


def run_data_prep() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full Stage 1 data preparation workflow.

    Returns:
        Tuple of (train_clean, test_clean) DataFrames.
    """
    log = config.setup_logging("1_data_prep")
    config.ensure_directories()

    train_path, test_path = config.resolve_or_create_raw_datasets(logger=log)
    log.info("Loading raw train (%s) and test (%s) datasets.", train_path, test_path)
    train_raw = pd.read_csv(train_path, encoding="utf-8")
    test_raw = pd.read_csv(test_path, encoding="utf-8")

    train_clean, test_clean, report = clean_and_engineer(train_raw, test_raw, logger=log)

    train_clean.to_csv(config.CLEAN_TRAIN_PATH, index=False, encoding="utf-8")
    test_clean.to_csv(config.CLEAN_TEST_PATH, index=False, encoding="utf-8")
    config.save_json(report, config.DATA_PREP_REPORT_PATH)

    log.info(
        "Data prep complete. Train: %s, Test: %s, Features: %d raw + %d engineered = %d total.",
        train_clean.shape,
        test_clean.shape,
        len(config.FEATURES),
        len(config.ENGINEERED_FEATURES),
        len(config.MODEL_FEATURES),
    )
    log.info("Saved cleaned datasets to %s and %s.", config.CLEAN_TRAIN_PATH, config.CLEAN_TEST_PATH)
    log.info("Saved preprocessing report to %s.", config.DATA_PREP_REPORT_PATH)
    return train_clean, test_clean


if __name__ == "__main__":
    run_data_prep()
