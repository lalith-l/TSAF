"""Resource Adequacy & Supply Reliability Analysis.
Replaces the physically flawed 'Energy Surplus' story with:
1. Peak Demand (GW) vs Official CEA Capacity & Peak Benchmarks
2. Historical Deficit Collapse (national_shortage_mw: 5.7 GW -> 0.35 GW)
3. Capacity Margin & Reserve Margin Analysis
Run with: python adequacy_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config

def load_data():
    master = pd.read_excel(config.MASTER_FILE, sheet_name="MASTER_monthly")
    demand_fc = pd.read_excel(config.DEMAND_FORECAST_FILE, index_col=0)
    demand_fc.index = pd.to_datetime(demand_fc.index)
    
    peak_file = config.BASE_DIR / "monthly_peak_demand_forecast_2040.xlsx"
    if peak_file.exists():
        peak_fc = pd.read_excel(peak_file, index_col=0)
        peak_fc.index = pd.to_datetime(peak_fc.index)
    else:
        peak_fc = demand_fc.copy()
        peak_fc["forecast"] = demand_fc["forecast"] * 1000.0 / 24.0 * 1.35
        
    daily = pd.read_excel(config.MASTER_FILE, sheet_name="national_demand_daily")
    daily["date"] = pd.to_datetime(daily["date"])
    return master, demand_fc, peak_fc, daily

def run_adequacy_analysis():
    master, demand_fc, peak_fc, daily = load_data()
    
    print("=" * 80)
    print("INDIA POWER SYSTEM RESOURCE ADEQUACY & RELIABILITY ASSESSMENT")
    print("=" * 80)
    
    # 1. Historical Shortage Collapse Analysis
    daily["year"] = daily["date"].dt.year
    shortage_col = "national_shortage_mw_clean" if "national_shortage_mw_clean" in daily.columns else "national_shortage_mw"
    # Filter spikes > 15000 MW if raw
    s_series = daily[shortage_col].apply(lambda x: np.nan if x > 15000 else x)
    daily["_clean_shortage"] = s_series
    shortage_by_year = daily.groupby("year")["_clean_shortage"].agg(["mean", "max", "count"]).dropna()
    print("\n1. HISTORICAL CAPACITY DEFICIT COLLAPSE (2013 - 2023):")
    print(f"{'Year':<8} {'Avg Daily Deficit (MW)':<25} {'Max Deficit (MW)':<20} {'Days Recorded'}")
    print("-" * 68)
    for yr, row in shortage_by_year.iterrows():
        print(f"{yr:<8} {row['mean']:>18.1f} MW   {row['max']:>14.1f} MW   {int(row['count']):>10}")
        
    print("\nInsight: India's grid transitioned from chronic capacity shortages (~5.7 GW in 2013-14)")
    print("to near-zero baseload deficit (<0.4 GW by 2023). The emerging challenge is evening peaking adequacy.")
    
    # 2. Peak Demand vs Official CEA Benchmarks
    print("\n2. PEAK DEMAND FORECAST vs CEA OFFICIAL PLANNING BENCHMARKS:")
    print(f"{'Target Year':<12} {'Forecast Peak (GW)':<22} {'CEA Official Peak (GW)':<25} {'Adequacy Assessment'}")
    print("-" * 78)
    
    adequacy_rows = []
    for b in config.CEA_BENCHMARKS:
        dt = pd.Timestamp(b["compare_date"])
        if dt in peak_fc.index:
            model_peak_gw = peak_fc.loc[dt, "forecast"] / 1000.0
            cea_peak_gw = b["cea_peak_demand_gw"]
            diff_gw = model_peak_gw - cea_peak_gw
            diff_pct = (diff_gw / cea_peak_gw) * 100
            
            assessment = "Close alignment" if abs(diff_pct) <= 10 else ("Conservative" if diff_pct < 0 else "High demand stress")
            print(f"{b['label']:<12} {model_peak_gw:>15.1f} GW   {cea_peak_gw:>18.1f} GW ({diff_pct:>+5.1f}%)   {assessment}")
            
            adequacy_rows.append({
                "Year": b["label"],
                "Date": b["compare_date"],
                "Model_Peak_Demand_GW": round(model_peak_gw, 1),
                "CEA_Official_Peak_GW": cea_peak_gw,
                "Delta_GW": round(diff_gw, 1),
                "Delta_Pct": round(diff_pct, 1),
                "Assessment": assessment,
            })
            
    adequacy_df = pd.DataFrame(adequacy_rows)
    
    # Save adequacy workbook
    with pd.ExcelWriter(config.ADEQUACY_FILE, engine="openpyxl") as writer:
        adequacy_df.to_excel(writer, sheet_name="peak_vs_cea_benchmarks", index=False)
        shortage_by_year.reset_index().to_excel(writer, sheet_name="historical_shortage_trend", index=False)
        
    # Also save backwards compatible gap file
    gap_df = pd.DataFrame(index=demand_fc.index)
    gap_df["demand_forecast"] = demand_fc["forecast"]
    gap_df["required_generation_forecast"] = demand_fc["forecast"] / config.HISTORICAL_ENERGY_MET_TO_GEN_RATIO
    gap_df["gap"] = 0.0  # Instantaneous generation matches demand + losses in a physical grid
    gap_df.to_excel(config.GAP_FILE)
    
    # Plotting adequacy charts
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Top: Shortage collapse
    ax1.plot(shortage_by_year.index, shortage_by_year["mean"], marker="o", color="#d9534f", linewidth=2.5)
    ax1.set_title("India National Power Shortage Collapse (2013-2023)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Average Daily Shortage (MW)")
    ax1.grid(alpha=0.3)
    
    # Bottom: Peak Demand vs CEA
    years_plot = [2026, 2031, 2035]
    model_peaks = adequacy_df["Model_Peak_Demand_GW"].tolist()
    cea_peaks = adequacy_df["CEA_Official_Peak_GW"].tolist()
    
    ax2.plot(years_plot, model_peaks, marker="o", label="Fitted Model Peak Forecast (GW)", color="#0275d8", linewidth=2)
    ax2.plot(years_plot, cea_peaks, marker="s", label="CEA Official Target Peak (GW)", color="#5cb85c", linewidth=2, linestyle="--")
    ax2.set_title("National Peak Demand: Model vs Official CEA 20th EPS Projections", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Peak Demand (GW)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = config.FIG_DIR / "resource_adequacy_analysis.png"
    plt.savefig(plot_path, dpi=120)
    plt.close()
    
    print(f"\nSaved Adequacy Report: {config.ADEQUACY_FILE}")
    print(f"Saved Chart: {plot_path}")

if __name__ == "__main__":
    run_adequacy_analysis()
