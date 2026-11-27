"""Centralized configuration for India Electricity Demand, Generation & Adequacy Forecasting."""

from pathlib import Path
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = BASE_DIR / "india_electricity_master.xlsx"
FEATURES_FILE = BASE_DIR / "india_electricity_features.xlsx"
DEMAND_FORECAST_FILE = BASE_DIR / "avg_daily_demand_forecast_2040.xlsx"
GENERATION_FORECAST_FILE = BASE_DIR / "avg_daily_generation_forecast_2040.xlsx"
ADEQUACY_FILE = BASE_DIR / "adequacy_analysis.xlsx"
GAP_FILE = BASE_DIR / "demand_supply_gap.xlsx"  # Backwards compatibility
SOURCE_FORECAST_FILE = BASE_DIR / "source_forecasts_2040.xlsx"
EVAL_RESULTS_FILE = BASE_DIR / "eval_harness_results.xlsx"
MODEL_COMPARISON_FILE = BASE_DIR / "model_comparison_results.xlsx"
MULTI_HORIZON_FILE = BASE_DIR / "multi_horizon_results.xlsx"

RAW_FILES = {
    "gen_by_source": DATA_DIR / "Daily_Power_Gen_Source_march_23.csv",
    "state_demand":  DATA_DIR / "Daily_Power_Gen_States_march_23.csv",
    "hourly_load":   DATA_DIR / "hourlyLoadDataIndia.xlsx",
    "consumption":   DATA_DIR / "Indias_Electricity_Consumption_Dataset.csv",
    "monthly_temp":  DATA_DIR / "monthly_temp.xlsx",
}

# Reporting Era & Outlier parameters
ERA_CUTOFF = pd.Timestamp("2017-05-26")
BLACKOUT_MONTHS_2017 = ["2017-05", "2017-06", "2017-07", "2017-08", "2017-09"]
MIN_DAYS_PER_MONTH = 20

# Daily outlier filter (duplicate reporting / reporting error threshold)
OUTLIER_HI = 1.4
OUTLIER_LO = 0.6

# COVID intervention windows
COVID_START_DAILY = pd.Timestamp("2020-03-24")
COVID_END_DAILY   = pd.Timestamp("2020-06-30")
COVID_SHOCK_MONTHS = ["2020-04", "2020-05", "2020-06"]  # Narrow intervention
COVID_EXTENDED_MONTHS = ["2020-03", "2020-04", "2020-05", "2020-06", "2020-07", "2020-08", "2020-09"]

# Model Specifications
# Shipped best SARIMA specification
SHIPPED_SARIMA_ORDER = (1, 1, 2)
SHIPPED_SARIMA_SEASONAL_ORDER = (0, 1, 1, 12)
SEASONAL_PERIOD = 12

# Horizon & Checkpoint parameters
VALIDATED_HORIZON_MONTHS = 24
EVAL_HORIZONS = [1, 3, 6, 12, 24]
MIN_TRAIN_SIZE = 48
FORECAST_END = "2040-12-01"
CHECKPOINT_YEARS = [2026, 2030, 2035, 2040]

# Official CEA Projections (20th Electric Power Survey & NEP 2022-32)
CEA_BENCHMARKS = [
    {
        "label": "2026-27",
        "compare_date": "2026-12-01",
        "cea_energy_bu": 1907.8,
        "cea_peak_demand_gw": 277.2,
        "source": "CEA National Electricity Plan 2022-32 (20th EPS)",
    },
    {
        "label": "2031-32",
        "compare_date": "2032-12-01",
        "cea_energy_bu": 2473.8,
        "cea_peak_demand_gw": 366.4,
        "source": "CEA National Electricity Plan 2022-32 (20th EPS)",
    },
    {
        "label": "2035-36",
        "compare_date": "2035-12-01",
        "cea_energy_bu": 3365.0,
        "cea_peak_demand_gw": 458.7,
        "source": "CEA Long-Term National Resource Adequacy Plan (2026)",
    },
]

CEA_STATED_CAGR_PCT = 6.41

# Historical Generation to Met Demand conversion factor (derived empirically 2019-2022)
# Accounting for auxiliary consumption & transmission/distribution losses
HISTORICAL_ENERGY_MET_TO_GEN_RATIO = 0.95  # Met demand is ~95% of gross generation (or gen = demand / 0.95)

# Gross Generation Ratio (Met Demand / Gross Generation)
# Empirically derived from 2019-2022 stable period in demand_supply_response analysis
# Accounts for auxiliary consumption & transmission/distribution losses
GROSS_GENERATION_RATIO = 0.976  # Met demand is ~97.6% of gross generation
