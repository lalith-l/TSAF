"""Airtight Multi-Regime Evaluation Harness for India Electricity Time-Series Models.
Features:
- Dual Targets: avg_daily_demand & calibrated monthly_peak_demand_mw
- Three Evaluation Regimes:
    1. Full Sample
    2. Masked Scoring (excluding COVID Apr-Jun 2020 & 2017 Blackout May-Sep 2017)
    3. Post-2021 Regime Only (post-COVID modern recovery)
- Metrics: MAE, RMSE, MAPE, MASE, 95% CI Coverage
- Diebold-Mariano tests with Harvey correction against BOTH Naive and Seasonal Naive
- Holm-Bonferroni correction across hypothesis tests
- 3 Horizon Tiers: Validated (<=6m), Indicative (7-24m), Scenario (>24m)
Run with: python eval_harness.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config

def load_target_series(target_col="avg_daily_demand"):
    df = pd.read_excel(config.FEATURES_FILE, sheet_name="features")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    series = df[target_col].dropna().asfreq("MS")
    covid_dummy = df["is_covid_shock"].reindex(series.index).fillna(0) if "is_covid_shock" in df.columns else None
    return series, covid_dummy

def mape_score(actual, pred):
    actual, pred = np.array(actual, dtype=float), np.array(pred, dtype=float)
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100)

def rmse_score(actual, pred):
    actual, pred = np.array(actual, dtype=float), np.array(pred, dtype=float)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))

def mae_score(actual, pred):
    actual, pred = np.array(actual, dtype=float), np.array(pred, dtype=float)
    return float(np.mean(np.abs(actual - pred)))

def mase_score(actual, pred, insample_train, m=12):
    if len(insample_train) <= m:
        scale = np.mean(np.abs(np.diff(insample_train)))
    else:
        diffs = np.abs(insample_train.values[m:] - insample_train.values[:-m])
        scale = np.mean(diffs)
    if scale == 0 or np.isnan(scale):
        return np.nan
    return float(mae_score(actual, pred) / scale)

def diebold_mariano_test(actual, pred_candidate, pred_baseline, h=1):
    actual = np.array(actual, dtype=float)
    p_cand = np.array(pred_candidate, dtype=float)
    p_base = np.array(pred_baseline, dtype=float)
    n = len(actual)
    if n < 5:
        return 0.0, 1.0

    e1 = actual - p_cand
    e2 = actual - p_base
    d = (e1 ** 2) - (e2 ** 2)

    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)
    for lag in range(1, h):
        if lag < n:
            gamma_lag = np.cov(d[lag:], d[:-lag])[0, 1]
            var_d += 2 * (1 - lag / h) * gamma_lag

    if var_d <= 0:
        return 0.0, 1.0

    dm_stat = mean_d / np.sqrt(var_d / n)
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    modified_dm = dm_stat * hln_factor
    p_value = 2 * (1 - stats.t.cdf(np.abs(modified_dm), df=n - 1))
    return float(modified_dm), float(p_value)

def holm_bonferroni_correction(p_values):
    """Applies Holm-Bonferroni step-down correction to an array of p-values."""
    p_vals = np.array(p_values)
    m = len(p_vals)
    sorted_indices = np.argsort(p_vals)
    sorted_p = p_vals[sorted_indices]
    adj_p = np.zeros(m)
    
    running_max = 0.0
    for k in range(m):
        rank = k + 1
        adj = sorted_p[k] * (m - rank + 1)
        adj = max(running_max, adj)
        running_max = adj
        adj_p[k] = min(adj, 1.0)
        
    out = np.zeros(m)
    out[sorted_indices] = adj_p
    return out

# Predictor wrappers
def predict_naive(train, h):
    last = train.iloc[-1]
    pt = np.repeat(last, h)
    std = np.std(train.diff().dropna()) or 1.0
    se = std * np.sqrt(np.arange(1, h + 1))
    return pt, pt - 1.96 * se, pt + 1.96 * se

def predict_seasonal_naive(train, h, m=12):
    pts = []
    for step in range(1, h + 1):
        idx = -m + ((step - 1) % m)
        pts.append(train.iloc[idx] if len(train) >= abs(idx) else train.iloc[-1])
    pts = np.array(pts)
    std = np.std(train.diff(m).dropna()) or 1.0
    k = np.ceil(np.arange(1, h + 1) / m)
    se = std * np.sqrt(k)
    return pts, pts - 1.96 * se, pts + 1.96 * se

def predict_ets(train, h):
    try:
        model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
        pred = model.forecast(h).values
        std = np.std(model.resid) or 1.0
        se = std * np.sqrt(np.arange(1, h + 1))
        return pred, pred - 1.96 * se, pred + 1.96 * se
    except Exception:
        return predict_seasonal_naive(train, h)

def predict_shipped_sarima(train, h):
    try:
        model = SARIMAX(
            train,
            order=config.SHIPPED_SARIMA_ORDER,
            seasonal_order=config.SHIPPED_SARIMA_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False, method="lbfgs")
        fc = model.get_forecast(h)
        ci = fc.conf_int(alpha=0.05)
        return fc.predicted_mean.values, ci.iloc[:, 0].values, ci.iloc[:, 1].values
    except Exception:
        return predict_seasonal_naive(train, h)

MODELS = {
    "Naive": predict_naive,
    "Seasonal Naive": predict_seasonal_naive,
    "Exponential Smoothing": predict_ets,
    "Shipped SARIMA(1,1,2)(0,1,1,12)": predict_shipped_sarima,
}

EXCLUDED_MASK_MONTHS = set(config.COVID_SHOCK_MONTHS + config.BLACKOUT_MONTHS_2017)

def run_evaluation_for_target(target_col="avg_daily_demand"):
    series, _ = load_target_series(target_col)
    n = len(series)
    max_h = max(config.EVAL_HORIZONS)
    min_train = config.MIN_TRAIN_SIZE
    origins = list(range(min_train, n))

    print(f"\nEvaluating target: '{target_col}' ({n} months, {len(origins)} rolling origins)...")

    # Raw collection of predictions
    raw_preds = {m: {h: [] for h in config.EVAL_HORIZONS} for m in MODELS}

    for origin_idx in origins:
        train = series.iloc[:origin_idx]
        available_h = n - origin_idx
        if available_h < 1:
            continue
        cur_h = min(max_h, available_h)
        origin_date = series.index[origin_idx - 1]

        for m_name, fn in MODELS.items():
            try:
                pt, lo, hi = fn(train, cur_h)
                for h in config.EVAL_HORIZONS:
                    if h <= cur_h:
                        target_dt = series.index[origin_idx + h - 1]
                        act = series.iloc[origin_idx + h - 1]
                        raw_preds[m_name][h].append({
                            "origin_date": origin_date,
                            "target_date": target_dt,
                            "target_ym": target_dt.strftime("%Y-%m"),
                            "actual": act,
                            "pred": pt[h - 1],
                            "lo": lo[h - 1],
                            "hi": hi[h - 1],
                        })
            except Exception:
                pass

    # Regimes to score
    regimes = {
        "Full Sample": lambda r: True,
        "Masked (No COVID / Blackout)": lambda r: r["target_ym"] not in EXCLUDED_MASK_MONTHS,
        "Post-2021 Only": lambda r: r["target_ym"] >= "2021-07",
    }

    all_regime_results = []

    for regime_name, filter_fn in regimes.items():
        shipped_name = "Shipped SARIMA(1,1,2)(0,1,1,12)"

        for h in config.EVAL_HORIZONS:
            sarima_filtered = [r for r in raw_preds[shipped_name][h] if filter_fn(r)]
            if not sarima_filtered:
                continue
            act_sarima = [r["actual"] for r in sarima_filtered]
            pred_sarima = [r["pred"] for r in sarima_filtered]

            # Collect raw p-values for Holm adjustment across baselines
            raw_p_naive = {}
            raw_p_snaive = {}

            for m_name in MODELS:
                filtered = [r for r in raw_preds[m_name][h] if filter_fn(r)]
                if not filtered:
                    continue
                acts = [r["actual"] for r in filtered]
                preds = [r["pred"] for r in filtered]
                los = [r["lo"] for r in filtered]
                his = [r["hi"] for r in filtered]

                cov = float(np.mean([(a >= l and a <= r) for a, l, r in zip(acts, los, his)]) * 100)
                mase = float(mase_score(acts, preds, series.iloc[:min_train]))

                # DM vs Naive & Seasonal Naive
                naive_filtered = [r for r in raw_preds["Naive"][h] if filter_fn(r)]
                snaive_filtered = [r for r in raw_preds["Seasonal Naive"][h] if filter_fn(r)]

                dm_stat_n, p_n = diebold_mariano_test(acts, preds, [r["pred"] for r in naive_filtered], h=h) if naive_filtered else (0.0, 1.0)
                dm_stat_s, p_s = diebold_mariano_test(acts, preds, [r["pred"] for r in snaive_filtered], h=h) if snaive_filtered else (0.0, 1.0)

                raw_p_naive[m_name] = p_n
                raw_p_snaive[m_name] = p_s

                # Tier label based on horizon
                if h <= 6:
                    tier = "Validated (<=6m)"
                elif h <= 24:
                    tier = "Indicative (7-24m)"
                else:
                    tier = "Scenario (>24m)"

                all_regime_results.append({
                    "Target": target_col,
                    "Regime": regime_name,
                    "Horizon (m)": h,
                    "Tier": tier,
                    "Model": m_name,
                    "MAE": mae_score(acts, preds),
                    "RMSE": rmse_score(acts, preds),
                    "MAPE (%)": mape_score(acts, preds),
                    "MASE": mase,
                    "95% CI Coverage (%)": cov,
                    "DM vs Naive (raw p)": p_n,
                    "DM vs S.Naive (raw p)": p_s,
                    "Folds": len(acts),
                })

    df_out = pd.DataFrame(all_regime_results)
    # Apply Holm correction across models within each (regime, horizon) slice
    df_out["DM vs Naive (Holm p)"] = 1.0
    df_out["DM vs S.Naive (Holm p)"] = 1.0

    for (reg, h), grp in df_out.groupby(["Regime", "Horizon (m)"]):
        indices = grp.index
        df_out.loc[indices, "DM vs Naive (Holm p)"] = holm_bonferroni_correction(grp["DM vs Naive (raw p)"])
        df_out.loc[indices, "DM vs S.Naive (Holm p)"] = holm_bonferroni_correction(grp["DM vs S.Naive (raw p)"])

    return df_out

def main():
    print("=" * 80)
    print("RUNNING AIRTIGHT 3-REGIME EVALUATION HARNESS")
    print("=" * 80)

    # 1. Target: Demand
    demand_res = run_evaluation_for_target("avg_daily_demand")
    # 2. Target: Calibrated Peak Demand
    peak_res = run_evaluation_for_target("monthly_peak_demand_mw")

    combined = pd.concat([demand_res, peak_res], ignore_index=True)

    with pd.ExcelWriter(config.EVAL_RESULTS_FILE, engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="all_targets_all_regimes", index=False)
        demand_res.to_excel(writer, sheet_name="demand_results", index=False)
        peak_res.to_excel(writer, sheet_name="peak_results", index=False)

    print("\n" + "=" * 80)
    print("AIRTIGHT RESULTS — DEMAND (Masked Regime: Excluding COVID & Blackout)")
    print("=" * 80)
    mask_dem = demand_res[demand_res["Regime"] == "Masked (No COVID / Blackout)"]
    summary_cols = ["Horizon (m)", "Tier", "Model", "MAPE (%)", "MASE", "95% CI Coverage (%)", "DM vs Naive (Holm p)"]
    print(mask_dem[summary_cols].round(3).to_string(index=False))

    print("\n" + "=" * 80)
    print("AIRTIGHT RESULTS — CALIBRATED PEAK DEMAND (Masked Regime)")
    print("=" * 80)
    mask_peak = peak_res[peak_res["Regime"] == "Masked (No COVID / Blackout)"]
    print(mask_peak[summary_cols].round(3).to_string(index=False))

    print(f"\nSaved Comprehensive Results to: {config.EVAL_RESULTS_FILE}")

if __name__ == "__main__":
    main()
