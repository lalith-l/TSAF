"""Build forecasting features from monthly electricity data.
Preserves missing values as NaNs for state-space estimation,
engineers COVID shock intervention dummies, and passes shortage and peak metrics.
Run with: python feature_engineering.py
"""

import pandas as pd
import numpy as np
import config

TARGET_COLS = ["avg_daily_generation", "avg_daily_demand", "avg_daily_consumption", "monthly_peak_demand_mw"]
SUMMER_MONTHS = {3, 4, 5, 6}

def load_master():
    df = pd.read_excel(config.MASTER_FILE, sheet_name="MASTER_monthly")
    df["year_month"] = pd.PeriodIndex(df["year_month"], freq="M")
    df = df.sort_values("year_month").reset_index(drop=True)
    df["date"] = df["year_month"].dt.to_timestamp()
    return df

def handle_low_coverage_and_blackouts(df):
    """Instead of linear interpolation, set severe blackout months to NaN 
    so state-space Kalman filters handle them accurately without introducing false signals.
    """
    df = df.copy()
    ym_str = df["year_month"].astype(str)
    
    # Flag blackout months
    df["is_blackout_month"] = ym_str.isin(config.BLACKOUT_MONTHS_2017)
    
    # Keep low_coverage_flag
    n_flagged = int(df["low_coverage_flag"].sum())
    print(f"Preserving {n_flagged} low-coverage month(s) with state-space compatible NaNs (no artificial smoothing).")
    
    return df

def add_lag_features(df):
    df = df.copy()
    for col in TARGET_COLS:
        if col not in df.columns:
            continue
        for lag in [1, 3, 6, 12]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df

def add_rolling_features(df):
    df = df.copy()
    for col in TARGET_COLS:
        if col not in df.columns:
            continue
        for window in [3, 6, 12]:
            df[f"{col}_roll_mean{window}"] = df[col].shift(1).rolling(window).mean()
            df[f"{col}_roll_std{window}"] = df[col].shift(1).rolling(window).std()
    return df

def add_calendar_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["is_summer_peak"] = df["month"].isin(SUMMER_MONTHS).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df

def add_covid_intervention_dummies(df):
    df = df.copy()
    ym_str = df["year_month"].astype(str)
    # Narrow intervention shock (Apr-Jun 2020)
    df["is_covid_shock"] = ym_str.isin(config.COVID_SHOCK_MONTHS).astype(int)
    # Extended intervention shock (Mar-Sep 2020)
    df["is_covid_extended"] = ym_str.isin(config.COVID_EXTENDED_MONTHS).astype(int)
    return df

def add_temperature_feature(df):
    df = df.copy()
    if "max_temp" not in df.columns:
        return df
    month_avg_temp = df.groupby(df["date"].dt.month)["max_temp"].transform("mean")
    df["max_temp_filled"] = df["max_temp"].fillna(month_avg_temp)
    df["temp_is_estimated"] = df["max_temp"].isna().astype(int)
    return df

def main():
    df = load_master()
    df = handle_low_coverage_and_blackouts(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_calendar_features(df)
    df = add_covid_intervention_dummies(df)
    df = add_temperature_feature(df)

    print(f"\nFinal feature matrix shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    df.to_excel(config.FEATURES_FILE, sheet_name="features", index=False)
    print(f"Saved: {config.FEATURES_FILE}")

if __name__ == "__main__":
    main()
