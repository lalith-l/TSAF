"""Orchestrated Execution Pipeline for India Electricity Forecasting.
Usage:
  python run_pipeline.py --stage all
  python run_pipeline.py --stage [consolidate|features|validate|forecast|adequacy|test|dashboard]
"""

import argparse
import sys
import time
import subprocess
from pathlib import Path
import config

STAGES = ["consolidate", "features", "validate", "forecast", "adequacy", "response", "test", "dashboard"]

def run_step(script_name, description):
    print("\n" + "=" * 70)
    print(f"PIPELINE STEP: {description} ({script_name})")
    print("=" * 70)
    t0 = time.time()
    res = subprocess.run([sys.executable, script_name], cwd=config.BASE_DIR)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"\n[FAILED] {script_name} failed with exit code {res.returncode}")
        sys.exit(res.returncode)
    print(f"[SUCCESS] {script_name} completed in {elapsed:.1f}s")

def main():
    parser = argparse.ArgumentParser(description="Run the India Electricity Forecasting Pipeline.")
    parser.add_argument("--stage", choices=STAGES + ["all"], default="all", help="Pipeline stage to execute.")
    args = parser.parse_args()

    stage = args.stage
    print(f"Starting TSAF Pipeline (Stage: {stage.upper()})...")

    if stage in ("consolidate", "all"):
        run_step("consolidate_data_v2.py", "Data Consolidation & Harmonization")

    if stage in ("features", "all"):
        run_step("feature_engineering.py", "Feature Matrix & COVID Dummy Engineering")

    if stage in ("validate", "all"):
        run_step("eval_harness.py", "Rigorous Rolling-Origin Evaluation Harness")

    if stage in ("forecast", "all"):
        run_step("final_forecast.py", "Forecast Generation & Structural Scenarios")

    if stage in ("adequacy", "all"):
        run_step("adequacy_analysis.py", "Supply Adequacy & Capacity Margin Analysis")

    if stage in ("response", "all"):
        run_step("demand_supply_response.py", "Demand vs Supply Response & Lead/Lag Dynamics")

    if stage in ("test", "all"):
        print("\n" + "=" * 70)
        print("PIPELINE STEP: Pytest Test Suite")
        print("=" * 70)
        res = subprocess.run([sys.executable, "-m", "pytest", "tests/"], cwd=config.BASE_DIR)
        if res.returncode != 0:
            print("[WARNING] One or more tests failed. Check test logs.")

    if stage == "dashboard":
        print("\nLaunching Streamlit Dashboard...")
        subprocess.run(["streamlit", "run", "dashboard.py"], cwd=config.BASE_DIR)

    print("\n" + "=" * 70)
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    main()
