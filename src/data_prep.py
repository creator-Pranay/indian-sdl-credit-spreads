"""Data loading, audit, causal market-spread feature and chronological split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TARGET = "SDL_Spread_bps"
REGRESSION_FEATURES = [
    "log_Bid_Cover",
    "Trailing_Market_Spread_bps",
    "log_Notified_Amount",
    "GSec_10Y_Yield",
    "Rate_Supply_Interaction",
    "Debt_GSDP",
    "FD_GSDP",
    "OTR_GSDP",
    "RE_GSDP",
    "Fiscal_Stress_Index",
]
ML_FEATURES = [
    "Demand_Ratio_Proxy",
    "Notified_Amount",
    "GSec_10Y_Yield",
    "Debt_GSDP",
    "FD_GSDP",
    "OTR_GSDP",
    "RE_GSDP",
    "log_Notified_Amount",
    "log_Bid_Cover",
    "Fiscal_Stress_Index",
    "Rate_Supply_Interaction",
    "Trailing_Market_Spread_bps",
]


@dataclass
class PreparedData:
    frame: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    audit: dict


def load_and_split(path: str | Path, train_fraction: float = 0.8) -> PreparedData:
    raw = pd.read_csv(path)
    raw_rows = len(raw)
    exact_duplicates = int(raw.duplicated().sum())
    required = {"Date", "State", "FY", TARGET, "Bid_Cover_Ratio", "Devolvement"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    # Exact duplicates are removed before the required strict chronological ordering.
    df = df.drop_duplicates().sort_values(["Date", "State"]).reset_index(drop=True)
    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values; no target rows are imputed.")
    devolvement_unique = int(df["Devolvement"].nunique(dropna=False))
    devolvement_dropped = devolvement_unique == 1
    if devolvement_dropped:
        df = df.drop(columns="Devolvement")
    df = df.rename(columns={"Bid_Cover_Ratio": "Demand_Ratio_Proxy"})

    # For each date, every auction gets the mean spread from strictly earlier dates.
    # Same-day auctions never enter one another's lagged market state.
    daily_spread = df.groupby("Date", sort=True)[TARGET].mean()
    prior_date_mean = daily_spread.shift(1).expanding(min_periods=1).mean()
    df["Trailing_Market_Spread_bps"] = df["Date"].map(prior_date_mean)
    df["Year_Quarter"] = df["Date"].dt.to_period("Q").astype(str)

    ideal_train_rows = int(len(df) * train_fraction)
    daily_counts = df.groupby("Date", sort=True).size()
    train_counts = daily_counts.cumsum().shift(1, fill_value=0)
    split_date = train_counts.sub(ideal_train_rows).abs().idxmin()
    train = df.loc[df["Date"] < split_date].copy()
    test = df.loc[df["Date"] >= split_date].copy()
    if set(test["State"].unique()) - set(train["State"].unique()):
        raise ValueError("A test state has no training observations; State FE is undefined.")
    if len(train) + len(test) != len(df) or train["Date"].max() >= test["Date"].min():
        raise AssertionError("Chronological split invariant failed.")

    # Causality invariant: one date's feature equals the mean of strictly earlier dates.
    check_dates = df["Date"].drop_duplicates().iloc[1::max(1, df["Date"].nunique() // 10)]
    for date in check_dates:
        expected = float(daily_spread.loc[daily_spread.index < date].mean())
        actual = float(df.loc[df["Date"].eq(date), "Trailing_Market_Spread_bps"].iloc[0])
        if abs(expected - actual) > 1e-10:
            raise AssertionError(f"Non-causal trailing feature detected at {date.date()}.")

    audit = {
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates,
        "clean_rows": len(df),
        "ideal_train_rows": ideal_train_rows,
        "split_date": split_date.date().isoformat(),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_start": train["Date"].min().date().isoformat(),
        "train_end": train["Date"].max().date().isoformat(),
        "test_start": test["Date"].min().date().isoformat(),
        "test_end": test["Date"].max().date().isoformat(),
        "state_count": int(df["State"].nunique()),
        "states_in_test_missing_from_train": 0,
        "boundary_date_shared": bool(train["Date"].max() >= test["Date"].min()),
        "devolvement_unique_values": devolvement_unique,
        "devolvement_dropped": devolvement_dropped,
        "demand_proxy_min": float(df["Demand_Ratio_Proxy"].min()),
        "demand_proxy_max": float(df["Demand_Ratio_Proxy"].max()),
        "first_date_rows_without_prior_spread": int(df["Trailing_Market_Spread_bps"].isna().sum()),
        "training_model_rows_with_prior_spread": int(train["Trailing_Market_Spread_bps"].notna().sum()),
        "fiscal_columns_constant_within_state": all(
            int(df.groupby("State")[col].nunique().max()) == 1
            for col in ["Debt_GSDP", "FD_GSDP", "OTR_GSDP", "RE_GSDP", "Fiscal_Stress_Index"]
        ),
        "feature_columns": ML_FEATURES,
    }
    return PreparedData(df, train, test, audit)
