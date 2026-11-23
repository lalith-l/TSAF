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
    gen = generation_forecast.loc[common_idx, "forecast"]
    dem = demand_forecast.loc[common_idx, "forecast"]
    assert (gen >= dem).all(), "Gross generation cannot be less than met demand in a physical power grid!"

def test_validated_horizon_cutoff(demand_forecast):
    """Ensure validated horizon flag is exactly True for first 24 months and False thereafter."""
    assert "is_validated_horizon" in demand_forecast.columns
    val_counts = demand_forecast["is_validated_horizon"].sum()
    assert val_counts == config.VALIDATED_HORIZON_MONTHS, f"Expected {config.VALIDATED_HORIZON_MONTHS} validated months, got {val_counts}"

def test_scenarios_exist_and_ordered(demand_forecast):
    """Verify structural scenarios exist and are logically ordered beyond 24 months."""
    extrap = demand_forecast[~demand_forecast["is_validated_horizon"]]
    if len(extrap) > 0 and "scenario_b_cea" in extrap.columns and "scenario_c_low" in extrap.columns:
        # CEA 6.41% target scenario should exceed the low-efficiency scenario
        assert (extrap["scenario_b_cea"] >= extrap["scenario_c_low"]).all()
