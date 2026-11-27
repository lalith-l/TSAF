"""Unit & Defensibility Tests for Forecasting Models and Scenarios."""

import pytest
import pandas as pd
import numpy as np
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
        # CEA 6.41% target scenario should exceed the low-efficiency scenario
        assert (extrap["scenario_b_cea"] >= extrap["scenario_d_low"]).all(), "CEA target should exceed low-efficiency lower bound"

def test_demand_supply_response_lead_lag():
    """Verify contemporaneous demand-supply alignment (zero lag) and swing producer role."""
    excel_path = config.BASE_DIR / "demand_supply_response.xlsx"
    assert excel_path.exists(), "demand_supply_response.xlsx must exist"
    df_m = pd.read_excel(excel_path, sheet_name="monthly_cross_corr")
    lag0 = df_m[df_m["lag"] == 0].iloc[0]
    assert lag0["is_significant"] == True, "Lag 0 must be statistically significant"
    assert lag0["correlation"] > 0.70, f"Expected strong contemporaneous correlation, got {lag0['correlation']}"

    # Verify no non-zero lag is flagged as significant
    non_zero = df_m[df_m["lag"] != 0]
    assert not non_zero["is_significant"].any(), "Non-zero monthly lags must not be significant"

    # Verify swing thermal source
    df_src = pd.read_excel(excel_path, sheet_name="source_marginal_response")
    coal = df_src[df_src["source_col"] == "avg_daily_coal_lignite"].iloc[0]
    assert coal["marginal_beta"] > 0.80, f"Coal thermal must be primary swing producer, got beta={coal['marginal_beta']}"

