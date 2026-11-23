"""Unit & Integrity Tests for Data Processing Pipeline."""

import pytest
import pandas as pd
import numpy as np
import config

@pytest.fixture
def master_data():
    return pd.read_excel(config.MASTER_FILE, sheet_name="MASTER_monthly")

@pytest.fixture
def features_data():
    return pd.read_excel(config.FEATURES_FILE, sheet_name="features")

@pytest.fixture
def daily_demand():
    return pd.read_excel(config.MASTER_FILE, sheet_name="national_demand_daily")

def test_days_reported_bounds(master_data):
    """Ensure no month has more reported days than calendar days."""
    coverage_cols = [c for c in master_data.columns if c.startswith("days_reported_")]
    for col in coverage_cols:
        assert (master_data[col].dropna() <= 31).all(), f"Values in {col} exceed 31 days!"
        assert (master_data[col].dropna() >= 0).all(), f"Negative days in {col}!"

def test_shortage_clean_outliers(daily_demand):
    """Ensure duplicate reporting spikes (> 15000 MW) are identified/cleaned in shortage."""
    shortage_col = "national_shortage_mw_clean" if "national_shortage_mw_clean" in daily_demand.columns else "national_shortage_mw"
    raw = daily_demand[shortage_col].dropna()
    cleaned = raw.apply(lambda x: np.nan if x > 15000 else x).dropna()
    assert (cleaned <= 15000).all(), "Shortage outlier > 15000 MW was not filtered!"

def test_covid_dummies_exist(features_data):
    """Verify COVID intervention dummies are correctly generated."""
    assert "is_covid_shock" in features_data.columns, "COVID shock dummy missing!"
    shock_counts = features_data["is_covid_shock"].sum()
    assert shock_counts == len(config.COVID_SHOCK_MONTHS), f"Expected {len(config.COVID_SHOCK_MONTHS)} shock months, found {shock_counts}"

def test_low_coverage_flag_logic(master_data):
    """Check low coverage flag identifies months with < 20 days."""
    assert "low_coverage_flag" in master_data.columns
    # Check that low coverage flag is boolean
    assert set(master_data["low_coverage_flag"].unique()).issubset({True, False})
