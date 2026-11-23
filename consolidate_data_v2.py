"""Consolidate electricity generation, demand, shortage and consumption data.
Applies structural deduplication, fixes historical single-state typos,
and builds an unbroken calibrated coincident peak demand series (2013-2024).
Run with: python consolidate_data_v2.py
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
import config

def clean_colname(c):
    c = str(c).strip()
    c = re.sub(r"\s+", " ", c)
    c = c.replace("EasternRegion", "Eastern Region")
    return c

def load_gen_by_source():
    df = pd.read_csv(config.RAW_FILES["gen_by_source"])
    df.columns = [clean_colname(c) for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)

    df["source"] = (
        df["source"].astype(str).str.strip()
        .str.replace(r"\s*\(MU\)", "", regex=True)
        .str.replace(r"\s*Gen$", "", regex=True)
    )

    totals = df[df["source"] == "Total"].copy()
    by_source = df[df["source"] != "Total"].copy()
    return by_source, totals

def load_state_demand():
    """Loads daily state demand with structural deduplication and typo correction."""
    df = pd.read_csv(config.RAW_FILES["state_demand"])
    df.columns = [clean_colname(c) for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    
    # 1. Structural deduplication: remove duplicate (date, States) rows
    initial_rows = len(df)
    df = df.drop_duplicates(subset=["date", "States"]).copy()
    n_dropped = initial_rows - len(df)
    print(f"  [Structural Dedup] Removed {n_dropped} duplicate state reporting rows.")

    df = df.rename(columns={
        "Max.Demand Met during the day(MW)": "max_demand_mw",
        "Shortage during maximum Demand(MW)": "shortage_mw",
        "Energy Met (MU)": "energy_met_mu",
    })

    # 2. Fix historical single-state keying typos (extra leading '1')
    # 2013-04-09: Gujarat entered as 111,412 MW instead of 11,412 MW
    mask_guj1 = (df["date"] == "2013-04-09") & (df["States"] == "Gujarat") & (df["max_demand_mw"] > 50000)
    df.loc[mask_guj1, "max_demand_mw"] = 11412.0
    # 2013-05-19: Gujarat entered as 111,539 MW instead of 11,539 MW
    mask_guj2 = (df["date"] == "2013-05-19") & (df["States"] == "Gujarat") & (df["max_demand_mw"] > 50000)
    df.loc[mask_guj2, "max_demand_mw"] = 11539.0

    return df

def load_hourly_load():
    df = pd.read_excel(config.RAW_FILES["hourly_load"])
    df.columns = [clean_colname(c) for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date
    return df

def load_consumption():
    df = pd.read_csv(config.RAW_FILES["consumption"])
    df.columns = [clean_colname(c) for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.rename(columns={"Dates": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df

def load_monthly_temp():
    df = pd.read_excel(config.RAW_FILES["monthly_temp"])
    df.columns = [clean_colname(c) for c in df.columns]
    df["year_month"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str), format="%Y-%b"
    ).dt.to_period("M")
    return df

def build_generation_tables(by_source, source_totals):
    raw_wide = by_source.pivot_table(
        index="date", columns="source", values="All India", aggfunc="sum"
    ).reset_index()

    p = by_source.pivot_table(index="date", columns="source", values="All India", aggfunc="sum")

    def col(name):
        return p[name] if name in p.columns else pd.Series(index=p.index, dtype=float)

    coal = col("Coal")
    lignite = col("Lignite")
    thermal_combined = col("Thermal (Coal & Lignite)")
    wind = col("Wind")
    solar = col("Solar")
    res_combined = col("RES (Wind, Solar, Biomass & Others)")

    harmonized = pd.DataFrame(index=p.index)
    itemized_coal_lignite = coal.fillna(0) + lignite.fillna(0)
    harmonized["coal_lignite_mu"] = itemized_coal_lignite.where(
        coal.notna() | lignite.notna(), thermal_combined
    )

    itemized_wind_solar = wind.fillna(0) + solar.fillna(0)
    harmonized["renewables_mu"] = res_combined.where(
        res_combined.notna(), itemized_wind_solar
    )
    harmonized["renewables_mu_is_wind_solar_only"] = res_combined.isna() & (
        wind.notna() | solar.notna()
    )

    harmonized["hydro_mu"] = col("Hydro")
    harmonized["nuclear_mu"] = col("Nuclear")
    harmonized["gas_naptha_diesel_mu"] = col("Gas, Naptha & Diesel")
    harmonized["wind_mu"] = wind
    harmonized["solar_mu"] = solar

    harmonized = harmonized.reset_index()
    harmonized["data_era"] = harmonized["date"].apply(
        lambda d: "2013-2017 (aggregated reporting)" if d < config.ERA_CUTOFF
        else "2017-2023 (detailed reporting)"
    )

    early_mask = harmonized["date"] < config.ERA_CUTOFF
    harmonized.loc[early_mask, ["coal_lignite_mu", "nuclear_mu", "gas_naptha_diesel_mu"]] = pd.NA

    total_reported = (
        source_totals.groupby("date")["All India"].sum()
        .rename("national_total_generation_mu")
        .reset_index()
    )

    harmonized = harmonized.merge(total_reported, on="date", how="left")
    known_early = (
        harmonized["hydro_mu"].fillna(0)
        + harmonized["wind_mu"].fillna(0)
        + harmonized["solar_mu"].fillna(0)
    )
    harmonized["other_mu"] = pd.NA
    harmonized.loc[early_mask, "other_mu"] = (
        harmonized.loc[early_mask, "national_total_generation_mu"] - known_early[early_mask]
    )
    harmonized = harmonized.drop(columns=["national_total_generation_mu"])

    return raw_wide, harmonized, total_reported

def build_national_demand_daily(state_demand):
    agg = (
        state_demand.groupby("date")
        .agg(
            national_max_demand_mw=("max_demand_mw", "sum"),
            national_shortage_mw=("shortage_mw", "sum"),
            national_energy_met_mu=("energy_met_mu", "sum"),
        )
        .reset_index()
    )
    return agg

def build_hourly_agg_daily(hourly_load):
    agg = (
        hourly_load.groupby("date")["National Hourly Demand"]
        .agg(["mean", "max", "min"])
        .rename(columns={
            "mean": "hourly_demand_daily_mean",
            "max": "hourly_demand_daily_max",
            "min": "hourly_demand_daily_min",
        })
        .reset_index()
    )
    agg["date"] = pd.to_datetime(agg["date"])
    return agg

def calibrate_coincident_peak(demand_daily, hourly_daily):
    """Calibrates non-coincident state sums against coincident hourly load across overlap."""
    d_m = demand_daily.copy()
    d_m["ym"] = pd.to_datetime(d_m["date"]).dt.to_period("M")
    noncoincident_monthly = d_m.groupby("ym")["national_max_demand_mw"].max().rename("noncoincident_peak_mw")

    h_m = hourly_daily.copy()
    h_m["ym"] = pd.to_datetime(h_m["date"]).dt.to_period("M")
    coincident_monthly = h_m.groupby("ym")["hourly_demand_daily_max"].max().rename("measured_coincident_peak_mw")

    comp = pd.concat([noncoincident_monthly, coincident_monthly], axis=1)
    comp["month"] = comp.index.month

    # Seasonal median coincidence factor from 2019-2023 overlap
    overlap = comp.dropna()
    seasonal_cf = overlap.groupby("month").apply(
        lambda g: (g["measured_coincident_peak_mw"] / g["noncoincident_peak_mw"]).median()
    ).to_dict()

    print(f"  [Peak Calibration] Calculated seasonal coincidence factors: {round(pd.Series(seasonal_cf).mean(), 4)} mean.")

    # Reconstruct calibrated peak series:
    # Use measured hourly load when available (2019-2024); otherwise noncoincident * seasonal_cf
    calibrated_records = []
    for ym, row in comp.iterrows():
        if not np.isnan(row["measured_coincident_peak_mw"]):
            val = row["measured_coincident_peak_mw"]
            is_cal = False
        else:
            k = seasonal_cf.get(ym.month, 0.9287)
            val = row["noncoincident_peak_mw"] * k
            is_cal = True
        calibrated_records.append({
            "year_month": str(ym),
            "monthly_peak_demand_mw": val,
            "is_calibrated_from_state_sum": is_cal,
            "noncoincident_peak_mw": row["noncoincident_peak_mw"],
        })
    return pd.DataFrame(calibrated_records)

def build_monthly_master(total_reported, harmonized, demand_daily, hourly_daily, consumption, temp):
    def to_month(df, date_col="date"):
        out = df.copy()
        out["year_month"] = pd.to_datetime(out[date_col]).dt.to_period("M").astype(str)
        return out

    def monthly_mean_and_coverage(df, value_col, out_name):
        g = to_month(df).groupby("year_month")[value_col]
        result = g.agg(["mean", "count"])
        result.columns = [f"avg_daily_{out_name}", f"days_reported_{out_name}"]
        return result

    gen_m = monthly_mean_and_coverage(total_reported, "national_total_generation_mu", "generation")
    coal_m = monthly_mean_and_coverage(harmonized, "coal_lignite_mu", "coal_lignite")
    ren_m = monthly_mean_and_coverage(harmonized, "renewables_mu", "renewables")
    hydro_m = monthly_mean_and_coverage(harmonized, "hydro_mu", "hydro")
    nuclear_m = monthly_mean_and_coverage(harmonized, "nuclear_mu", "nuclear")
    dem_m = monthly_mean_and_coverage(demand_daily, "national_energy_met_mu", "demand")
    con_m = monthly_mean_and_coverage(consumption, "Total Consumption", "consumption")

    # Shortage metrics (MW deficit)
    shortage_mean = to_month(demand_daily).groupby("year_month")["national_shortage_mw"].mean().rename("avg_daily_shortage_mw")
    shortage_max = to_month(demand_daily).groupby("year_month")["national_shortage_mw"].max().rename("max_daily_shortage_mw")

    master = pd.concat([
        gen_m, coal_m, ren_m, hydro_m, nuclear_m, dem_m, con_m,
        shortage_mean, shortage_max
    ], axis=1).reset_index()

    # Merge calibrated peak demand
    peak_calibrated_df = calibrate_coincident_peak(demand_daily, hourly_daily)
    master = master.merge(peak_calibrated_df, on="year_month", how="left")

    temp_clean = temp.copy()
    temp_clean["year_month"] = temp_clean["year_month"].astype(str)
    master = master.merge(temp_clean[["year_month", "Monthly_load", "max_temp"]], on="year_month", how="left")

    core_coverage_cols = [
        "days_reported_generation", "days_reported_demand",
        "days_reported_consumption", "days_reported_renewables",
        "days_reported_hydro",
    ]
    core_coverage_cols = [c for c in core_coverage_cols if c in master.columns]
    master["low_coverage_flag"] = (master[core_coverage_cols] < config.MIN_DAYS_PER_MONTH).any(axis=1)

    return master

def main():
    print("Loading raw input files with structural integrity checks...")
    by_source, source_totals = load_gen_by_source()
    state_demand = load_state_demand()
    hourly_load = load_hourly_load()
    consumption = load_consumption()
    monthly_temp = load_monthly_temp()

    print("Building harmonized generation and demand tables...")
    raw_wide, harmonized, total_reported = build_generation_tables(by_source, source_totals)
    demand_daily = build_national_demand_daily(state_demand)
    hourly_daily = build_hourly_agg_daily(hourly_load)

    print("Building MASTER_monthly with calibrated coincident peak series...")
    monthly_master = build_monthly_master(
        total_reported, harmonized, demand_daily, hourly_daily, consumption, monthly_temp
    )

    print(f"Writing {config.MASTER_FILE}...")
    temp_out = Path("/tmp/master_temp.xlsx")
    with pd.ExcelWriter(temp_out, engine="openpyxl") as writer:
        raw_wide.to_excel(writer, sheet_name="raw_gen_by_source_wide", index=False)
        consumption.to_excel(writer, sheet_name="raw_consumption", index=False)
        monthly_temp.to_excel(writer, sheet_name="raw_monthly_temp", index=False)

        harmonized.to_excel(writer, sheet_name="gen_by_source_harmonized", index=False)
        total_reported.to_excel(writer, sheet_name="national_gen_total_daily", index=False)
        demand_daily.to_excel(writer, sheet_name="national_demand_daily", index=False)
        hourly_daily.to_excel(writer, sheet_name="hourly_agg_daily", index=False)
        monthly_master.to_excel(writer, sheet_name="MASTER_monthly", index=False)

    import shutil
    shutil.move(str(temp_out), str(config.MASTER_FILE))

    print("Consolidation successfully completed.")
    print(f"  MASTER_monthly rows: {len(monthly_master)}")
    print(f"  Coincident peak range: {monthly_master['monthly_peak_demand_mw'].min():.1f} MW to {monthly_master['monthly_peak_demand_mw'].max():.1f} MW")

if __name__ == "__main__":
    main()
