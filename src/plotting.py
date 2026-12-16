"""Publication-ready OOS, fixed-effect and SHAP plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_charts(
    predictions: pd.DataFrame,
    state_effects: pd.DataFrame,
    shap_values: pd.DataFrame,
    shap_features: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    ax.plot(predictions["Date"], predictions["SDL_Spread_bps"],
            color="#333333", linewidth=1.0, alpha=0.65, label="Realized")
    ax.plot(predictions["Date"], predictions["Two_Way_FE"], linewidth=1.1,
            color="#1f77b4", alpha=0.9, label="Two-way FE")
    ax.plot(predictions["Date"], predictions["LightGBM"], linewidth=1.1,
            color="#e67e22", alpha=0.9, label="LightGBM")
    ax.set(title="Chronological out-of-sample SDL spreads",
           ylabel="Spread (basis points)", xlabel="Auction date")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(output / "oos_actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    ordered = state_effects.sort_values("fixed_effect_bps")
    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    y = np.arange(len(ordered))
    errors = np.vstack([
        ordered["fixed_effect_bps"] - ordered["ci95_lower_bps"],
        ordered["ci95_upper_bps"] - ordered["fixed_effect_bps"],
    ])
    ax.errorbar(ordered["fixed_effect_bps"], y, xerr=errors, fmt="o",
                color="#19647e", ecolor="#8da9b5", capsize=2)
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_yticks(y, ordered["State"])
    ax.set(title="State fixed effects (reference-state deviations)",
           xlabel="Estimated effect (bps), 95% State-clustered CI")
    fig.savefig(output / "state_fixed_effects.png", dpi=180)
    plt.close(fig)

    importance_order = shap_values.abs().mean().sort_values(ascending=False).head(12).index.tolist()
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    last_scatter = None
    for row, feature in enumerate(importance_order):
        values = shap_values[feature].to_numpy(dtype=float)
        feature_values = shap_features[feature].to_numpy(dtype=float)
        low, high = np.nanpercentile(feature_values, [2, 98])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = float(np.nanmin(feature_values)), float(np.nanmax(feature_values) + 1e-9)
        colors = np.clip((feature_values - low) / (high - low), 0, 1)
        jitter = rng.uniform(-0.28, 0.28, size=len(values))
        last_scatter = ax.scatter(values, row + jitter, c=colors, cmap="coolwarm",
                                  s=13, alpha=0.72, vmin=0, vmax=1, linewidths=0)
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_yticks(np.arange(len(importance_order)), importance_order)
    ax.invert_yaxis()
    ax.set(title="OOS LightGBM SHAP summary",
           xlabel="SHAP value (contribution to predicted spread, bps)")
    if last_scatter is not None:
        colorbar = fig.colorbar(last_scatter, ax=ax, pad=0.02)
        colorbar.set_ticks([0, 1], labels=["Low", "High"])
        colorbar.set_label("Feature value")
    fig.savefig(output / "shap_summary.png", dpi=180)
    plt.close(fig)
