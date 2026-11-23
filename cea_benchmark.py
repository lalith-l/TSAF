"""Official CEA 20th EPS Fiscal Year Peak Benchmark & Historical Backcast Evaluation.
Features:
- Official Citable 20th EPS Benchmarks:
    FY 2026-27: 277.2 GW
    FY 2029-30: 334.8 GW
    FY 2031-32: 366.4 GW
    FY 2036-37: 465.5 GW
- True Fiscal Year Maxima (April to March maximum, not December values)
- Out-of-Sample Historical Backcast Test (fitted up to March 2019, evaluated against FY20-FY24 actuals)
Run with: python cea_benchmark.py
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config

# Citable 20th Electric Power Survey (20th EPS, November 2022) official peak forecasts
CEA_20TH_EPS = [
    {"fiscal_year": "2026-27", "fy_start": "2026-04-01", "fy_end": "2027-03-31", "cea_peak_gw": 277.2, "source": "CEA 20th EPS Table 4.1"},
    {"fiscal_year": "2029-30", "fy_start": "2029-04-01", "fy_end": "2030-03-31", "cea_peak_gw": 334.8, "source": "CEA 20th EPS Table 4.1"},
    {"fiscal_year": "2031-32", "fy_start": "2031-04-01", "fy_end": "2032-03-31", "cea_peak_gw": 366.4, "source": "CEA 20th EPS Table 4.1"},
    {"fiscal_year": "2036-37", "fy_start": "2036-04-01", "fy_end": "2037-03-31", "cea_peak_gw": 465.5, "source": "CEA 20th EPS Table 4.1"},
]

def load_calibrated_peak():
    df = pd.read_excel(config.FEATURES_FILE, sheet_name="features")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df["monthly_peak_demand_mw"].dropna().asfreq("MS")

def run_historical_backcast(series):
    """Fits SARIMA model up to March 2019 and forecasts FY20 to FY24 peaks."""
    cutoff = pd.Timestamp("2019-03-01")
    train = series[series.index <= cutoff]
    
    # 5-year forecast (60 months)
    steps = 60
    model = SARIMAX(
        train,
        order=config.SHIPPED_SARIMA_ORDER,
        seasonal_order=config.SHIPPED_SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False, method="lbfgs")
    
    fc = model.get_forecast(steps=steps).predicted_mean
    
    # Evaluate by Fiscal Year (April to March)
    backcast_years = [
        ("FY 2019-20", "2019-04-01", "2020-03-31"),
        ("FY 2020-21", "2020-04-01", "2021-03-31"),
        ("FY 2021-22", "2021-04-01", "2022-03-31"),
        ("FY 2022-23", "2022-04-01", "2023-03-31"),
        ("FY 2023-24", "2023-04-01", "2024-03-31"),
    ]
    
    rows = []
    for fy_label, s_dt, e_dt in backcast_years:
        act_slice = series[(series.index >= s_dt) & (series.index <= e_dt)]
        fc_slice = fc[(fc.index >= s_dt) & (fc.index <= e_dt)]
        
        act_max = act_slice.max() / 1000.0 if len(act_slice) > 0 else np.nan
        fc_max = fc_slice.max() / 1000.0 if len(fc_slice) > 0 else np.nan
        err = fc_max - act_max if not (np.isnan(act_max) or np.isnan(fc_max)) else np.nan
        err_pct = (err / act_max) * 100 if not np.isnan(err) else np.nan
        
        rows.append({
            "Fiscal Year": fy_label,
            "Actual Coincident Peak (GW)": round(act_max, 1),
            "Backcast Peak Forecast (GW)": round(fc_max, 1),
            "Error (GW)": round(err, 1),
            "Error (%)": round(err_pct, 1),
        })
        
    bc_df = pd.DataFrame(rows)
    mape = float(np.mean(np.abs(bc_df["Error (%)"].dropna())))
    return bc_df, mape

def evaluate_cea_comparison(series):
    """Fits on full available series up to 2024 and extracts true Fiscal Year maximums."""
    model = SARIMAX(
        series,
        order=config.SHIPPED_SARIMA_ORDER,
        seasonal_order=config.SHIPPED_SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False, method="lbfgs")
    
    # Forecast to 2038
    last_dt = series.index[-1]
    n_steps = (pd.Period("2037-04", freq="M") - pd.Period(last_dt, freq="M")).n
    fc = model.get_forecast(steps=n_steps).predicted_mean
    
    rows = []
    for item in CEA_20TH_EPS:
        fy = item["fiscal_year"]
        s_dt = pd.Timestamp(item["fy_start"])
        e_dt = pd.Timestamp(item["fy_end"])
        
        fc_slice = fc[(fc.index >= s_dt) & (fc.index <= e_dt)]
        if len(fc_slice) > 0:
            model_peak_gw = fc_slice.max() / 1000.0
            cea_peak_gw = item["cea_peak_gw"]
            gap_gw = model_peak_gw - cea_peak_gw
            gap_pct = (gap_gw / cea_peak_gw) * 100
            
            rows.append({
                "Fiscal Year": fy,
                "Model Fiscal-Year Peak (GW)": round(model_peak_gw, 1),
                "CEA 20th EPS Benchmark (GW)": cea_peak_gw,
                "Difference (GW)": round(gap_gw, 1),
                "Difference (%)": round(gap_pct, 1),
                "Source": item["source"],
            })
            
    return pd.DataFrame(rows)

def main():
    print("=" * 80)
    print("TASK 3: OFFICIAL CEA FISCAL-YEAR PEAK BENCHMARK & BACKCAST TEST")
    print("=" * 80)
    
    series = load_calibrated_peak()
    print(f"Loaded calibrated coincident peak series: {len(series)} months ({series.index[0].date()} to {series.index[-1].date()})")
    
    print("\n1. HISTORICAL OUT-OF-SAMPLE BACKCAST TEST (Trained <= 2019-03, Tested FY20-FY24):")
    bc_df, bc_mape = run_historical_backcast(series)
    print(bc_df.to_string(index=False))
    print(f"\n  Backcast Peak Demand MAPE: {bc_mape:.2f}% across 5 out-of-sample fiscal years.")
    
    print("\n2. FISCAL-YEAR PEAK COMPARISON AGAINST CEA 20TH EPS:")
    cea_comp_df = evaluate_cea_comparison(series)
    print(cea_comp_df.to_string(index=False))
    
    # Save results
    out_file = config.BASE_DIR / "cea_fiscal_year_peak_comparison.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        cea_comp_df.to_excel(writer, sheet_name="cea_fiscal_year_comparison", index=False)
        bc_df.to_excel(writer, sheet_name="historical_backcast_test", index=False)
        
    print(f"\nSaved CEA Benchmark & Backcast report to: {out_file}")

if __name__ == "__main__":
    main()
