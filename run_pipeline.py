"""Run the complete chronological SDL spread champion-challenger pipeline."""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import load_and_split
from src.econometrics import diebold_mariano, fit_econometric_models
from src.ml_challenger import fit_lightgbm, regression_metrics
from src.plotting import make_charts

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "SDL_Cleaned_Data.csv"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def run() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    prepared = load_and_split(DATA)
    df, train, test, audit = prepared.frame, prepared.train, prepared.test, prepared.audit

    print("INDIAN SDL CREDIT SPREADS | CHRONOLOGICAL CHAMPION-CHALLENGER")
    print(f"Source: {DATA.name}")
    print(f"Raw auctions: {audit['raw_rows']:,}; exact duplicates removed: "
          f"{audit['exact_duplicates_removed']}; clean auctions: {audit['clean_rows']:,}")
    print("Chronological date-blocked split: {:,} train / {:,} test; nearest feasible boundary to ideal {:,} / {:,}".format(audit["train_rows"], audit["test_rows"], audit["ideal_train_rows"], audit["clean_rows"] - audit["ideal_train_rows"]))
    print(f"Train dates: {audit['train_start']} to {audit['train_end']}")
    print(f"OOS dates:   {audit['test_start']} to {audit['test_end']}")
    print(f"States: {audit['state_count']}; test states missing from train: "
          f"{audit['states_in_test_missing_from_train']}")
    print("Demand_Ratio_Proxy range: "
          f"{audit['demand_proxy_min']:.2f} to {audit['demand_proxy_max']:.2f}")
    print("Constant Devolvement removed: " + str(audit["devolvement_dropped"]))
    print("Fiscal columns constant within State: " + str(audit["fiscal_columns_constant_within_state"]))
    print("First-date rows without strictly prior spread history: "
          f"{audit['first_date_rows_without_prior_spread']}; these are excluded from model fitting.")
    pd.DataFrame([{
        k: (", ".join(v) if isinstance(v, list) else v) for k, v in audit.items()
    }]).to_csv(RESULTS / "data_audit.csv", index=False)

    econ = fit_econometric_models(train, test)
    lgb = fit_lightgbm(train, test)
    y = test["SDL_Spread_bps"].to_numpy(dtype=float)
    pred = pd.DataFrame({
        "Date": test["Date"].to_numpy(),
        "State": test["State"].to_numpy(),
        "FY": test["FY"].to_numpy(),
        "SDL_Spread_bps": y,
        "Trailing_Market_Spread_bps": test["Trailing_Market_Spread_bps"].to_numpy(),
        "Pooled_OLS": econ["pooled_predictions"],
        "Two_Way_FE": econ["twfe_predictions"],
        "LightGBM": lgb["predictions"],
    })
    metrics = []
    for name, values in [
        ("Pooled OLS (HC1)", econ["pooled_predictions"]),
        ("Two-Way FE (State + Year-Quarter; State-clustered)", econ["twfe_predictions"]),
        ("LightGBM (TimeSeriesSplit tuned)", lgb["predictions"]),
    ]:
        metrics.append({"model": name, **regression_metrics(y, values)})
    metric_frame = pd.DataFrame(metrics)
    metric_frame.to_csv(RESULTS / "oos_model_metrics.csv", index=False)
    pred.to_csv(RESULTS / "oos_predictions.csv", index=False)

    dm = diebold_mariano(y, econ["twfe_predictions"], lgb["predictions"], max_lag=5,
                         dates=test["Date"].to_numpy())
    pd.DataFrame([dm]).to_csv(RESULTS / "dm_test.csv", index=False)
    state_effects = econ["state_effects"]
    state_effects.to_csv(RESULTS / "state_fixed_effects.csv", index=False)
    lgb["shap_importance"].to_csv(RESULTS / "shap_importance.csv", index=False)
    lgb["signals"].to_csv(RESULTS / "relative_value_signals.csv", index=False)
    lgb["signal_summary"].to_csv(RESULTS / "relative_value_summary.csv", index=False)
    lgb["shap_values"].to_csv(RESULTS / "oos_shap_values.csv", index=False)

    # Save econometric coefficient estimates with the requested covariance choices.
    coef_rows = []
    for name, model in [("Pooled OLS (HC1)", econ["pooled_model"]),
                        ("Two-Way FE (State-clustered)", econ["twfe_model"])]:
        for term in model.params.index:
            coef_rows.append({
                "model": name, "term": term, "coefficient": float(model.params[term]),
                "standard_error": float(model.bse[term]), "p_value": float(model.pvalues[term]),
            })
    pd.DataFrame(coef_rows).to_csv(RESULTS / "econometric_coefficients.csv", index=False)

    make_charts(
        pred, state_effects, lgb["shap_values"],
        test[lgb["shap_values"].columns], RESULTS,
    )

    print("\nOUT-OF-SAMPLE MODEL COMPARISON (bps)")
    print(metric_frame.to_string(index=False, formatters={
        "oos_rmse_bps": "{:.3f}".format,
        "oos_mae_bps": "{:.3f}".format,
        "oos_r2": "{:.4f}".format,
    }))
    print("\nDIEBOLD-MARIANO TEST: Two-Way FE vs LightGBM")
    print(f"Mean squared-loss difference (FE - LGBM): "
          f"{dm['mean_squared_loss_difference_bps2']:.4f} bps^2")
    print(f"DM statistic: {dm['statistic']:.4f}; two-sided p-value: {dm['p_value_two_sided']:.4g}; "
          f"Newey-West max lag: {dm['hac_max_lag']}")
    print(f"DM observations: {dm['n_oos_dates']} auction dates / {dm['n_oos_auctions']} auctions")
    print(f"\nLightGBM best parameters: {lgb['best_params']}")
    print(f"Best date-blocked TimeSeriesSplit RMSE: {lgb['best_cv_rmse_bps']:.3f} bps")
    print(f"FE OOS uses trailing in-sample quarter effect: {econ['last_train_quarter']}")
    print(f"Rich/Fair/Cheap threshold: ±{lgb['residual_sigma_bps']:.3f} bps OOS residual SD")
    print(lgb["signal_summary"].to_string(index=False, formatters={
        "pct_oos": "{:.1f}%".format,
        "mean_realized_spread_bps": "{:.2f}".format,
        "mean_predicted_spread_bps": "{:.2f}".format,
        "mean_residual_bps": "{:.2f}".format,
    }))
    print("\nTop OOS SHAP features (mean absolute contribution)")
    print(lgb["shap_importance"].head(8).to_string(index=False, formatters={
        "mean_abs_shap": "{:.3f}".format,
    }))
    print(f"\nEconometric fit observations: Pooled OLS={econ['pooled_train_rows']}, "
          f"Two-Way FE={econ['twfe_train_rows']}; LightGBM={len(lgb['fit_train'])}.")
    print("Charts: oos_actual_vs_predicted.png, state_fixed_effects.png, shap_summary.png")


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "terminal_summary.txt").open("w", encoding="utf-8") as summary:
        original_stdout = sys.stdout
        with contextlib.redirect_stdout(Tee(original_stdout, summary)):
            run()
