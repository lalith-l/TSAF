"""Official CEA Installed Capacity, Dependable Capacity Derating, and Reserve Margin Analysis (2013-2024).
Source: Central Electricity Authority (CEA) All India Installed Capacity Reports & NEP 2022-32.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config

# Official CEA Installed Capacity as on March 31 of each year (in MW)
# Sourced directly from CEA Executive Summaries & Annual Reports
CEA_INSTALLED_CAPACITY = pd.DataFrame([
    {"fiscal_year": "2012-13", "year": 2013, "thermal_mw": 159399, "hydro_mw": 39491, "nuclear_mw": 4780, "res_mw": 27545, "total_installed_mw": 223344},
    {"fiscal_year": "2013-14", "year": 2014, "thermal_mw": 168255, "hydro_mw": 40531, "nuclear_mw": 4780, "res_mw": 34988, "total_installed_mw": 248554},
    {"fiscal_year": "2014-15", "year": 2015, "thermal_mw": 188912, "hydro_mw": 41638, "nuclear_mw": 5780, "res_mw": 35777, "total_installed_mw": 275895},
    {"fiscal_year": "2015-16", "year": 2016, "thermal_mw": 210999, "hydro_mw": 42783, "nuclear_mw": 5780, "res_mw": 42849, "total_installed_mw": 306330},
    {"fiscal_year": "2016-17", "year": 2017, "thermal_mw": 218330, "hydro_mw": 44478, "nuclear_mw": 6780, "res_mw": 57244, "total_installed_mw": 328146},
    {"fiscal_year": "2017-18", "year": 2018, "thermal_mw": 222465, "hydro_mw": 45293, "nuclear_mw": 6780, "res_mw": 69022, "total_installed_mw": 343560},
    {"fiscal_year": "2018-19", "year": 2019, "thermal_mw": 226279, "hydro_mw": 45399, "nuclear_mw": 6780, "res_mw": 77642, "total_installed_mw": 356100},
    {"fiscal_year": "2019-20", "year": 2020, "thermal_mw": 230059, "hydro_mw": 45699, "nuclear_mw": 6780, "res_mw": 87028, "total_installed_mw": 371334},
    {"fiscal_year": "2020-21", "year": 2021, "thermal_mw": 231995, "hydro_mw": 46209, "nuclear_mw": 6780, "res_mw": 94435, "total_installed_mw": 383521},
    {"fiscal_year": "2021-22", "year": 2022, "thermal_mw": 236109, "hydro_mw": 46723, "nuclear_mw": 6780, "res_mw": 109885, "total_installed_mw": 399497},
    {"fiscal_year": "2022-23", "year": 2023, "thermal_mw": 237269, "hydro_mw": 46850, "nuclear_mw": 6780, "res_mw": 125160, "total_installed_mw": 416059},
    {"fiscal_year": "2023-24", "year": 2024, "thermal_mw": 243217, "hydro_mw": 46928, "nuclear_mw": 8180, "res_mw": 143645, "total_installed_mw": 441969},
])

# Official CEA National Electricity Plan (NEP 2022-32) Projected Capacity Benchmarks
NEP_PROJECTED_CAPACITY = {
    "2026-27": {"year": 2027, "total_capacity_mw": 609591, "thermal_mw": 251683, "res_mw": 292566, "hydro_mw": 52022, "nuclear_mw": 13080},
    "2031-32": {"year": 2032, "total_capacity_mw": 900422, "thermal_mw": 262683, "res_mw": 545199, "hydro_mw": 62410, "nuclear_mw": 19680},
}

# Standard Grid Derating Factors (CEA & CERC Resource Adequacy Guidelines)
# - Thermal: ~80% availability accounting for planned outages and forced outages (FOR)
# - Hydro: ~60% dependable capacity during non-monsoon peak hours
# - Nuclear: ~80% dependable base load availability
# - RES (Solar & Wind): Sited for non-solar evening peak adequacy. Solar contribution is 0% at night;
#   Wind contributes ~15% effective firm capacity (capacity credit).
DERATING_FACTORS = {
    "thermal": 0.80,
    "hydro": 0.60,
    "nuclear": 0.80,
    "res": 0.15,
}

def compute_dependable_capacity(df):
    """Computes firm dependable capacity by source."""
    df = df.copy()
    df["dependable_thermal_mw"] = df["thermal_mw"] * DERATING_FACTORS["thermal"]
    df["dependable_hydro_mw"] = df["hydro_mw"] * DERATING_FACTORS["hydro"]
    df["dependable_nuclear_mw"] = df["nuclear_mw"] * DERATING_FACTORS["nuclear"]
    df["dependable_res_mw"] = df["res_mw"] * DERATING_FACTORS["res"]
    
    df["total_dependable_mw"] = (
        df["dependable_thermal_mw"]
        + df["dependable_hydro_mw"]
        + df["dependable_nuclear_mw"]
        + df["dependable_res_mw"]
    )
    return df

def get_fy24_installed_capacity_breakdown():
    """Extract FY24 installed capacity breakdown from CEA_INSTALLED_CAPACITY."""
    fy24_row = CEA_INSTALLED_CAPACITY[CEA_INSTALLED_CAPACITY["fiscal_year"] == "2023-24"].iloc[0]
    return {
        "thermal_mw": fy24_row["thermal_mw"],
        "hydro_mw": fy24_row["hydro_mw"],
        "nuclear_mw": fy24_row["nuclear_mw"],
        "res_mw": fy24_row["res_mw"],
        "total_installed_mw": fy24_row["total_installed_mw"],
    }


def analyze_reserve_margins(calibrated_peak_series):
    """Combines official capacity with peak demand to compute genuine Reserve Margins."""
    cap_df = compute_dependable_capacity(CEA_INSTALLED_CAPACITY)
    
    # Extract annual peak demand for each fiscal year
    # Fiscal year Y: April of Y-1 to March of Y
    margins = []
    for idx, row in cap_df.iterrows():
        fy_year = row["year"]
        fy_start = pd.Timestamp(f"{fy_year - 1}-04-01")
        fy_end = pd.Timestamp(f"{fy_year}-03-31")
        
        # Filter peak demand in that fiscal year
        fy_peaks = calibrated_peak_series[(calibrated_peak_series.index >= fy_start) & (calibrated_peak_series.index <= fy_end)]
        if len(fy_peaks) > 0:
            actual_peak_mw = fy_peaks.max()
        else:
            actual_peak_mw = np.nan
            
        dependable_mw = row["total_dependable_mw"]
        installed_mw = row["total_installed_mw"]
        
        # Nominal Reserve Margin = (Installed Capacity - Peak) / Peak
        nominal_margin_pct = ((installed_mw - actual_peak_mw) / actual_peak_mw) * 100 if actual_peak_mw else np.nan
        # Dependable Reserve Margin = (Dependable Capacity - Peak) / Peak
        dependable_margin_pct = ((dependable_mw - actual_peak_mw) / actual_peak_mw) * 100 if actual_peak_mw else np.nan
        
        margins.append({
            "fiscal_year": row["fiscal_year"],
            "year": fy_year,
            "installed_capacity_gw": round(installed_mw / 1000.0, 1),
            "dependable_capacity_gw": round(dependable_mw / 1000.0, 1),
            "coincident_peak_gw": round(actual_peak_mw / 1000.0, 1) if actual_peak_mw else np.nan,
            "nominal_margin_pct": round(nominal_margin_pct, 1) if actual_peak_mw else np.nan,
            "dependable_reserve_margin_pct": round(dependable_margin_pct, 1) if actual_peak_mw else np.nan,
        })
        
    margin_df = pd.DataFrame(margins)
    return margin_df

def main():
    print("=" * 80)
    print("CEA INSTALLED CAPACITY & DEPENDABLE RESERVE MARGIN ANALYSIS")
    print("=" * 80)
    print("Assumptions cited from CEA Resource Adequacy Framework:")
    print(f"  - Thermal availability derating: {DERATING_FACTORS['thermal']:.0%}")
    print(f"  - Hydro availability derating:   {DERATING_FACTORS['hydro']:.0%}")
    print(f"  - Nuclear availability derating: {DERATING_FACTORS['nuclear']:.0%}")
    print(f"  - RES evening firm capacity credit: {DERATING_FACTORS['res']:.0%}")
    print("\nNEP Official Benchmarks:")
    print("  - FY 2026-27 Target Capacity: 609,591 MW")
    print("  - FY 2031-32 Target Capacity: 900,422 MW")
    
    # Save table
    cap_df = compute_dependable_capacity(CEA_INSTALLED_CAPACITY)
    cap_df.to_excel(config.BASE_DIR / "cea_installed_capacity_2013_2024.xlsx", index=False)
    print(f"\nSaved: cea_installed_capacity_2013_2024.xlsx")

if __name__ == "__main__":
    main()
