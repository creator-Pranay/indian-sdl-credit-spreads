"""Pooled OLS and State + Year-Quarter fixed-effects models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices, dmatrix
from scipy import stats

from .data_prep import REGRESSION_FEATURES, TARGET

_rhs = " + ".join(REGRESSION_FEATURES)
POOLED_FORMULA = f"{TARGET} ~ {_rhs}"
# Fiscal ratios are constant within State in the supplied file, so State FE absorbs them.
# Keep them in pooled OLS; omit them from TWFE because separate effects are unidentified.
TWFE_FEATURES = [
    "log_Bid_Cover",
    "Trailing_Market_Spread_bps",
    "log_Notified_Amount",
    "GSec_10Y_Yield",
    "Rate_Supply_Interaction",
]
TWFE_FORMULA = f"{TARGET} ~ C(State) + C(Year_Quarter) + " + " + ".join(TWFE_FEATURES)


def fit_econometric_models(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    # The first auction date has no strictly prior market spread in this dataset.
    # Exclude those rows consistently from all three model fits.
    fit_train = train.dropna(subset=["Trailing_Market_Spread_bps"]).copy()
    pooled = smf.ols(POOLED_FORMULA, data=fit_train, missing="raise").fit(cov_type="HC1")

    twfe_rhs = TWFE_FORMULA.split("~", 1)[1]
    twfe_design = dmatrix(twfe_rhs, data=fit_train, return_type="dataframe")
    twfe = sm.OLS(fit_train[TARGET], twfe_design, missing="raise").fit(
        cov_type="cluster", cov_kwds={"groups": fit_train["State"], "use_correction": True}
    )

    # Future quarter effects are not estimable before those quarters occur. For the
    # OOS projection, hold the fitted time effect at the last observed training quarter.
    last_train_quarter = str(fit_train.sort_values("Date")["Year_Quarter"].iloc[-1])
    projection = test.copy()
    projection["Year_Quarter"] = last_train_quarter
    design = build_design_matrices(
        [twfe_design.design_info], projection, return_type="dataframe"
    )[0]
    twfe_pred = np.asarray(design) @ np.asarray(twfe.params)
    pooled_pred = pooled.predict(test)

    params = twfe.params
    cov = twfe.cov_params()
    state_levels = sorted(train["State"].unique())
    state_rows = []
    for state in state_levels:
        param_name = f"C(State)[T.{state}]"
        effect = float(params.get(param_name, 0.0))
        se = float(np.sqrt(max(cov.loc[param_name, param_name], 0.0))) if param_name in cov.index else 0.0
        state_rows.append({
            "State": state,
            "fixed_effect_bps": effect,
            "cluster_se_bps": se,
            "ci95_lower_bps": effect - 1.96 * se,
            "ci95_upper_bps": effect + 1.96 * se,
            "reference_state": param_name not in cov.index,
        })
    return {
        "pooled_model": pooled,
        "twfe_model": twfe,
        "pooled_predictions": np.asarray(pooled_pred),
        "twfe_predictions": twfe_pred,
        "state_effects": pd.DataFrame(state_rows),
        "fit_train": fit_train,
        "last_train_quarter": last_train_quarter,
        "pooled_train_rows": int(pooled.nobs),
        "twfe_train_rows": int(twfe.nobs),
    }


def diebold_mariano(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, max_lag: int = 5, dates=None) -> dict:
    """DM test with squared-error differential and Newey-West HAC variance."""
    loss_diff = (y_true - pred_a) ** 2 - (y_true - pred_b) ** 2
    n_auctions = len(loss_diff)
    if dates is not None:
        by_date = pd.DataFrame({"Date": pd.to_datetime(dates), "loss_diff": loss_diff})
        loss_diff = by_date.groupby("Date", sort=True)["loss_diff"].mean().to_numpy()
    n = len(loss_diff)
    centered = loss_diff - loss_diff.mean()
    gamma0 = float(np.dot(centered, centered) / n)
    long_run_var = gamma0
    lag = min(max_lag, n - 1)
    for k in range(1, lag + 1):
        gamma = float(np.dot(centered[k:], centered[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        long_run_var += 2.0 * weight * gamma
    se_mean = np.sqrt(max(long_run_var, 0.0) / n)
    statistic = float(loss_diff.mean() / se_mean) if se_mean > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(statistic), df=n - 1))
    return {
        "loss_differential": "FE squared error minus LightGBM squared error",
        "mean_squared_loss_difference_bps2": float(loss_diff.mean()),
        "statistic": statistic,
        "p_value_two_sided": p_value,
        "hac_max_lag": lag,
        "n_oos_dates": n if dates is not None else None,
        "n_oos_auctions": n_auctions,
    }
