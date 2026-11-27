"""Unit & Defensibility Tests for Forecasting Models and Scenarios."""

import pytest
import pandas as pd
import numpy as np
from datetime import date
import config

@pytest.fixture
def demand_forecast():
    df = pd.read_excel(config.DEMAND_FORECAST_FILE, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df

@pytest.fixture
def generation_forecast():
    df = pd.read_excel(config.GENERATION_FORECAST_FILE, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df

def test_forecast_confidence_intervals(demand_forecast):
    """Ensure lower CI <= point forecast <= upper CI for all horizon points."""
    assert (demand_forecast["ci_lower_95"] <= demand_forecast["forecast"]).all(), "Lower CI exceeds point forecast!"
    assert (demand_forecast["forecast"] <= demand_forecast["ci_upper_95"]).all(), "Point forecast exceeds Upper CI!"

def test_generation_demand_physical_relationship(demand_forecast, generation_forecast):
    """Verify Required Generation >= Demand at all points due to transmission/auxiliary losses."""
    common_idx = demand_forecast.index.intersection(generation_forecast.index)
    gen = generation_forecast.loc[common_idx, "required_gen_central"]
    dem = demand_forecast.loc[common_idx, "forecast"]
    assert (gen >= dem).all(), "Gross generation cannot be less than met demand in a physical power grid!"

def test_validated_horizon_cutoff(demand_forecast):
    """Ensure validated horizon tier is exactly present for first 6 months as dictated by DM significance."""
    assert "horizon_tier" in demand_forecast.columns
    val_counts = demand_forecast["horizon_tier"].str.contains("Validated").sum()
    assert val_counts == 6, f"Expected 6 validated months based on Diebold-Mariano tests, got {val_counts}"

def test_scenarios_exist_and_ordered(demand_forecast):
    """Verify structural scenarios exist and are logically ordered beyond 24 months."""
    extrap = demand_forecast[demand_forecast["horizon_tier"] == "Scenario (>24m)"]
    assert len(extrap) > 0, "Scenario tier (>24m) must exist"
    if "scenario_b_cea" in extrap.columns and "scenario_d_low" in extrap.columns:
        assert (extrap["scenario_b_cea"] >= extrap["scenario_d_low"]).all(), "CEA target should exceed low-efficiency lower bound"

def test_demand_supply_response_lead_lag():
    """Verify contemporaneous demand-supply alignment (zero lag) and swing producer role."""
    excel_path = config.BASE_DIR / "demand_supply_response.xlsx"
    assert excel_path.exists(), "demand_supply_response.xlsx must exist"
    df_m = pd.read_excel(excel_path, sheet_name="monthly_cross_corr")
    lag0 = df_m[df_m["lag"] == 0].iloc[0]
    assert lag0["stat_significant"] == True or lag0["econ_relevant"] == True, "Lag 0 must be significant/relevant"
    assert lag0["correlation"] > 0.70, f"Expected strong contemporaneous correlation, got {lag0['correlation']}"

    # Verify no non-zero lag is economically relevant (|r| >= 0.15)
    non_zero = df_m[df_m["lag"] != 0]
    assert not non_zero["econ_relevant"].any(), "Non-zero monthly lags must not be economically relevant"

    # Verify swing thermal source (annual growth and short-run operational dispatch)
    df_src = pd.read_excel(excel_path, sheet_name="source_marginal_response")
    coal = df_src[df_src["source_col"].str.contains("coal")].iloc[0]
    beta_annual = coal.get("marginal_beta_annual", coal.get("marginal_beta"))
    assert beta_annual > 0.80, f"Coal thermal must absorb bulk annual growth, got beta={beta_annual}"
    if "marginal_beta_shortrun" in coal:
        assert coal["marginal_beta_shortrun"] > 0.50, f"Coal thermal must be primary short-run swing, got beta={coal['marginal_beta_shortrun']}"

def test_hourly_query_engine():
    """Verify Unified Hourly Query Router provenance and energy conservation."""
    from hourly_query_engine import HourlyQueryEngine
    engine = HourlyQueryEngine()

    # 1. Observed routing
    r_obs = engine.route_query(date(2023, 6, 15), target_hour=19)
    assert r_obs["demand_label"] == "Observed"
    assert r_obs["supply_label"] == "Observed (daily) / Derived (hourly)"
    assert r_obs["load_mw"] > 100000.0
    assert r_obs["daily_peak_mw"] >= r_obs["load_mw"]

    # 2. Historical profile routing
    r_hist = engine.route_query(date(2015, 5, 10), target_hour=12)
    assert r_hist["demand_label"] == "Observed daily + Profile"

    # 3. Energy conservation check across 24 hours
    curve = r_hist["hourly_curve_df"]
    assert len(curve) == 24
    calc_energy_mu = curve["load_mw"].sum() * 24.0 / (24.0 * 1000.0)
    assert abs(calc_energy_mu - r_hist["day_energy_met_mu"]) < 1e-3, "24-hour curve must sum back to day energy!"
