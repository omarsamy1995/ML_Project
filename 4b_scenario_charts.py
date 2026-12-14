"""Compare climate scenario Yield impacts against baseline and generate charts.

Owner: Member 8 — Scenario Comparison & Charts
Responsibilities:
    - Aggregate per-observation scenario predictions from 4a_climate_scenarios.py.
    - Compute mean/median/spread Yield (t/ha), t/ha difference, and % change vs. Baseline.
    - Export summary comparison tables to CSV and JSON (UTF-8).
    - Generate clean, publication-ready matplotlib charts comparing all scenarios.
"""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
import pandas as pd

import config

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize_scenarios(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate scenario predictions into a comparison summary table vs. Baseline.

    Args:
        predictions_df: Long-format predictions produced by 4a_climate_scenarios.py.

    Returns:
        Scenario summary DataFrame preserving scenario order (Baseline first).
    """
    scenario_order = list(dict.fromkeys(predictions_df["scenario"].tolist()))
    baseline_rows = predictions_df.loc[predictions_df["scenario"] == "Baseline"]
    baseline_mean = float(baseline_rows["predicted_yield_t_ha"].mean()) if len(baseline_rows) else 1.0

    rows: list[dict[str, Any]] = []
    for name in scenario_order:
        sub = predictions_df.loc[predictions_df["scenario"] == name]
        mean_y = float(sub["predicted_yield_t_ha"].mean())
        std_y = float(sub["predicted_yield_t_ha"].std(ddof=1)) if len(sub) > 1 else 0.0
        median_y = float(sub["predicted_yield_t_ha"].median())
        p10_y = float(sub["predicted_yield_t_ha"].quantile(0.10))
        p90_y = float(sub["predicted_yield_t_ha"].quantile(0.90))

        diff_mean = mean_y - baseline_mean
        pct_change = 100.0 * diff_mean / baseline_mean if not np.isclose(baseline_mean, 0.0) else 0.0
        declining_pct = float(100.0 * (sub["diff_vs_baseline_t_ha"] < -1e-6).mean())

        first = sub.iloc[0]
        rows.append(
            {
                "scenario": name,
                "description": str(first["description"]),
                "delta_tmax_c": float(first["delta_tmax_c"]),
                "delta_tmin_c": float(first["delta_tmin_c"]),
                "rainfall_pct_change": float(first["rainfall_pct_change"]),
                "solar_pct_change": float(first["solar_pct_change"]),
                "mean_yield_t_ha": round(mean_y, 4),
                "std_yield_t_ha": round(std_y, 4),
                "median_yield_t_ha": round(median_y, 4),
                "p10_yield_t_ha": round(p10_y, 4),
                "p90_yield_t_ha": round(p90_y, 4),
                "diff_vs_baseline_t_ha": round(diff_mean, 4),
                "pct_change_vs_baseline": round(pct_change, 2),
                "fields_declining_pct": round(declining_pct, 1),
            }
        )

    return pd.DataFrame(rows)


def create_yield_comparison_figure(summary_df: pd.DataFrame) -> plt.Figure:
    """Create a publication-ready bar chart of mean predicted Yield across scenarios."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)

    labels = [s.replace("_", "\n") for s in summary_df["scenario"]]
    means = summary_df["mean_yield_t_ha"].to_numpy(dtype=float)
    stds = summary_df["std_yield_t_ha"].to_numpy(dtype=float)
    diffs = summary_df["diff_vs_baseline_t_ha"].to_numpy(dtype=float)

    baseline_val = float(
        summary_df.loc[summary_df["scenario"] == "Baseline", "mean_yield_t_ha"].iloc[0]
    )

    colors = []
    for name, diff in zip(summary_df["scenario"], diffs):
        if name == "Baseline":
            colors.append("#334155")
        elif diff >= 0.0:
            colors.append("#16a34a")
        else:
            colors.append("#dc2626")

    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        alpha=0.9,
        width=0.62,
        error_kw={"ecolor": "#475569", "elinewidth": 1.1},
    )
    ax.axhline(baseline_val, color="#0f172a", linestyle="--", linewidth=1.3, label=f"Baseline ({baseline_val:.2f} t/ha)")

    y_top = float(np.max(means + stds))
    for bar, mean_v in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_v + 0.12,
            f"{mean_v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, y_top * 1.18)
    ax.set_ylabel("Predicted Crop Yield (t/ha)", fontsize=10, fontweight="bold")
    ax.set_title("Climate Scenario Comparison: Mean Predicted Yield (+/- 1 SD)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    return fig


def create_percent_change_figure(summary_df: pd.DataFrame) -> plt.Figure:
    """Create a diverging horizontal bar chart of Yield % change vs. Baseline."""
    plot_df = summary_df.loc[summary_df["scenario"] != "Baseline"].copy()
    plot_df = plot_df.sort_values("pct_change_vs_baseline", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    labels = [s.replace("_", " ") for s in plot_df["scenario"]]
    pcts = plot_df["pct_change_vs_baseline"].to_numpy(dtype=float)
    diffs = plot_df["diff_vs_baseline_t_ha"].to_numpy(dtype=float)
    colors = ["#16a34a" if val >= 0 else "#dc2626" for val in pcts]

    bars = ax.barh(labels, pcts, color=colors, alpha=0.9, height=0.6)
    ax.axvline(0.0, color="#0f172a", linewidth=1.2)

    max_abs = max(float(np.max(np.abs(pcts))) if len(pcts) else 5.0, 2.0)
    for bar, pct, diff in zip(bars, pcts, diffs):
        offset = max_abs * 0.035
        ha = "left" if pct >= 0 else "right"
        x_pos = pct + offset if pct >= 0 else pct - offset
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:+.2f}% ({diff:+.2f} t/ha)",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
            color="#111827",
        )

    ax.set_xlim(-max_abs * 1.42, max_abs * 1.42)
    ax.set_xlabel("Yield Change Relative to Baseline (%)", fontsize=10, fontweight="bold")
    ax.set_title("Projected Climate Impact on Crop Yield vs. Baseline", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def run_scenario_reporting() -> pd.DataFrame:
    """Execute Stage 4b reporting and save summary tables and PNG comparison charts.

    Returns:
        Scenario comparison summary DataFrame.
    """
    log = config.setup_logging("4b_scenario_charts")
    config.ensure_directories()

    if not config.SCENARIO_PREDICTIONS_CSV_PATH.exists():
        scen_mod = config.load_stage_module("4a_climate_scenarios.py")
        scen_mod.run_climate_scenarios()

    preds_df = pd.read_csv(config.SCENARIO_PREDICTIONS_CSV_PATH, encoding="utf-8")
    summary_df = summarize_scenarios(preds_df)

    summary_df.to_csv(config.SCENARIO_SUMMARY_CSV_PATH, index=False, encoding="utf-8")
    config.save_json(summary_df.to_dict(orient="records"), config.SCENARIO_SUMMARY_JSON_PATH)

    yield_fig = create_yield_comparison_figure(summary_df)
    yield_fig.savefig(config.SCENARIO_YIELD_CHART_PATH, dpi=180, bbox_inches="tight")
    plt.close(yield_fig)

    pct_fig = create_percent_change_figure(summary_df)
    pct_fig.savefig(config.SCENARIO_PCT_CHART_PATH, dpi=180, bbox_inches="tight")
    plt.close(pct_fig)

    log.info("=== Climate Scenario Summary ===")
    for _, row in summary_df.iterrows():
        log.info(
            "  %-24s | Mean: %6.3f t/ha | Diff: %+6.3f t/ha | Change: %+6.2f%%",
            row["scenario"],
            float(row["mean_yield_t_ha"]),
            float(row["diff_vs_baseline_t_ha"]),
            float(row["pct_change_vs_baseline"]),
        )
    log.info("Saved summary CSV to %s and JSON to %s.", config.SCENARIO_SUMMARY_CSV_PATH, config.SCENARIO_SUMMARY_JSON_PATH)
    log.info("Saved charts to %s and %s.", config.SCENARIO_YIELD_CHART_PATH, config.SCENARIO_PCT_CHART_PATH)
    return summary_df


if __name__ == "__main__":
    run_scenario_reporting()
