"""Chronological LightGBM challenger, SHAP explanation and relative-value buckets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from .data_prep import ML_FEATURES, TARGET


def _date_blocked_tscv(train: pd.DataFrame, n_splits: int = 5):
    """Apply TimeSeriesSplit to unique dates so a date never straddles a fold."""
    dates = np.array(sorted(train["Date"].unique()))
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train_dates, valid_dates in splitter.split(dates):
        fit_dates = dates[train_dates]
        val_dates = dates[valid_dates]
        fit_idx = np.flatnonzero(train["Date"].isin(fit_dates).to_numpy())
        val_idx = np.flatnonzero(train["Date"].isin(val_dates).to_numpy())
        yield fit_idx, val_idx


def fit_lightgbm(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    fit_train = train.dropna(subset=["Trailing_Market_Spread_bps"]).copy()
    X_train, y_train = fit_train[ML_FEATURES], fit_train[TARGET]
    X_test, y_test = test[ML_FEATURES], test[TARGET]
    cv = list(_date_blocked_tscv(fit_train, n_splits=5))
    base = LGBMRegressor(
        objective="regression", random_state=42, n_jobs=-1,
        subsample=0.9, colsample_bytree=0.9, verbosity=-1,
    )
    grid = {
        "num_leaves": [15, 31],
        "max_depth": [-1, 7],
        "learning_rate": [0.03, 0.07],
        "n_estimators": [150, 300],
        "min_child_samples": [20],
    }
    search = GridSearchCV(
        base, grid, scoring="neg_root_mean_squared_error", cv=cv,
        n_jobs=-1, refit=True, error_score="raise",
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(X_test)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap_array = np.asarray(shap_values)
    if shap_array.ndim == 3:
        shap_array = shap_array[..., 0]
    shap_frame = pd.DataFrame(shap_array, columns=ML_FEATURES, index=test.index)
    importance = (
        pd.DataFrame({"feature": ML_FEATURES, "mean_abs_shap": np.abs(shap_array).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    residuals = y_test.to_numpy(dtype=float) - predictions
    threshold = float(np.std(residuals, ddof=1))
    signal = np.where(residuals > threshold, "Cheap",
             np.where(residuals < -threshold, "Rich", "Fair"))
    signal_rows = test[["Date", "State", TARGET]].copy()
    signal_rows["predicted_spread_bps"] = predictions
    signal_rows["residual_bps"] = residuals
    signal_rows["signal"] = signal
    signal_summary = (
        signal_rows.groupby("signal", observed=False)
        .agg(count=("signal", "size"), mean_realized_spread_bps=(TARGET, "mean"),
             mean_predicted_spread_bps=("predicted_spread_bps", "mean"),
             mean_residual_bps=("residual_bps", "mean"))
        .reindex(["Cheap", "Fair", "Rich"])
        .fillna({"count": 0})
    )
    signal_summary["pct_oos"] = signal_summary["count"] / len(test) * 100
    return {
        "model": model,
        "best_params": search.best_params_,
        "best_cv_rmse_bps": float(-search.best_score_),
        "predictions": predictions,
        "shap_values": shap_frame,
        "shap_importance": importance,
        "signals": signal_rows,
        "signal_summary": signal_summary.reset_index(names="signal"),
        "residual_sigma_bps": threshold,
        "fit_train": fit_train,
    }


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "oos_rmse_bps": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "oos_mae_bps": float(mean_absolute_error(y_true, y_pred)),
        "oos_r2": float(r2_score(y_true, y_pred)),
    }
