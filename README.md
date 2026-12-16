# Indian SDL Credit Spreads — Champion / Challenger

An auction-level out-of-sample comparison of pooled OLS, State + Year-Quarter fixed
effects, and a tuned LightGBM model on the supplied SDL dataset.

## Data and design

The supplied `SDL_Cleaned_Data.csv` contains 2,738 rows dated 2022-08-18 to
2026-06-16. Five exact duplicate rows are removed before sorting, leaving 2,733
auctions. The clean panel is sorted strictly by `Date`, then `State`. The nearest 80/20 row split
would be 2,186 / 547, but its boundary falls inside an auction date. To prevent same-date
auctions appearing on both sides, the date-blocked split is **2,182 training / 551 OOS test
auctions** (target boundary 2,186 / 547; 2,190 / 548 is the raw-data split before
exact deduplication). The test period starts strictly after training,
and all 25 test states occur in training. The first auction date has no earlier market
spread from which to calculate the causal trailing feature; those four rows remain in the
audited split but are excluded from all three model fits, leaving 2,178 common training
observations.

The constant `Devolvement` field is dropped. `Bid_Cover_Ratio` is renamed
`Demand_Ratio_Proxy`; it ranges from **0.00 to 0.42**, so it is not interpreted as a
conventional 1+ bid-cover ratio. The trailing market-spread feature is the expanding mean
of date-level average spreads from dates strictly earlier than each auction date. It never
uses another auction from the same date. In the OOS period it updates as prior auction
outcomes become observable, which is a causal sequential forecast design.

## Champion models and challenger

Pooled OLS uses auction controls with HC1 standard errors. Two-way FE adds State and
Year-Quarter effects and reports State-clustered standard errors. Its future OOS predictions
use each state's fitted effect and structural covariates, while holding the quarter effect
at the latest in-sample quarter. Future quarter dummy coefficients cannot be estimated
before those quarters are observed.

LightGBM is tuned only on the chronological training sample with five date-blocked
TimeSeriesSplit folds. All models share the same OOS auctions. The Diebold–Mariano test
compares date-average squared forecast errors for Two-Way FE minus LightGBM, using a
Newey–West long-run variance estimate over auction dates (maximum lag 5).

| Model | OOS RMSE (bps) | OOS MAE (bps) | OOS R² |
|---|---:|---:|---:|
| Pooled OLS (HC1) | 26.668 | 23.421 | -0.3708 |
| Two-Way FE | **24.448** | **21.224** | **-0.1521** |
| LightGBM | 30.818 | 27.058 | -0.8306 |

The FE model has the lowest OOS error of these three. Its squared-error differential
against LightGBM is −415.39 bps² (FE minus LightGBM); on 26 auction dates the HAC
Diebold–Mariano statistic is −5.160, with two-sided p = 2.47e-05. LightGBM's best
date-blocked CV RMSE is 17.573 bps;
its 30.818 bps OOS RMSE shows that this tuning score did not carry forward to the final
holdout.

Relative-value buckets use the LightGBM OOS residual: Cheap above +1 OOS residual SD,
Rich below −1 SD, Fair otherwise. These are model-relative spread labels, not investment
recommendations. The OOS residual SD threshold is **21.309 bps**.

| Signal | Count | OOS share | Mean realized spread (bps) |
|---|---:|---:|---:|
| Cheap | 322 | 58.4% | 81.17 |
| Fair | 206 | 37.4% | 55.00 |
| Rich | 23 | 4.2% | 7.62 |

`results/relative_value_summary.csv` records bucket means and shares; OOS SHAP values and
feature importance are saved in `results`.

## Benchmark and timing limitations

In this file each fiscal field (`Debt_GSDP`, `FD_GSDP`, `OTR_GSDP`, `RE_GSDP`, and
`Fiscal_Stress_Index`) is constant within State across the full sample. These columns are
therefore absorbed by State FE and cannot have separate coefficients in the two-way model;
they are retained in pooled OLS. The FY label alone does not create fiscal variation.

The input provides `GSec_10Y_Yield` but no SDL security tenor or tenor-matched government
yield curve. The spread target therefore inherits a 10-year G-Sec benchmark that may not
match the tenor of each SDL auction; this benchmark basis cannot be repaired from the
supplied fields.

Fiscal rows carry `(State, FY)` labels, but the source does not provide their original release
or availability dates. The chronological auction split prevents random
train/test mixing, but cannot establish whether every fiscal value was publicly available
on each auction date. Fiscal-control coefficients and OOS performance should be read with
that timing limitation in mind.

## Reproduce

On macOS, install the OpenMP runtime for LightGBM with brew install libomp. Then
`python run_pipeline.py` writes model metrics, coefficients, predictions, state effects,
SHAP values, relative-value signals, three charts, and the complete console log to
`results/terminal_summary.txt`. See `requirements.txt` for dependencies.

![OOS realized and predicted SDL spreads](results/oos_actual_vs_predicted.png)

![State fixed effects](results/state_fixed_effects.png)

![OOS LightGBM SHAP summary](results/shap_summary.png)
