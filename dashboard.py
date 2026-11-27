"""Interactive electricity forecasting, resource adequacy and reserve margin dashboard.
Run with: streamlit run dashboard.py
"""

from pathlib import Path
from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from daily_predictor import build_profile, predict_day, run_pre_month_forecast_backtest
from demand_supply_response import streamlit_panel
import config

st.set_page_config(page_title="India Electricity Forecast & Reserve Margins", layout="wide")

BASE_DIR = config.BASE_DIR
MASTER_FILE = config.MASTER_FILE
DEMAND_FORECAST_FILE = config.DEMAND_FORECAST_FILE
GENERATION_FORECAST_FILE = config.GENERATION_FORECAST_FILE
PEAK_FORECAST_FILE = BASE_DIR / "monthly_peak_demand_forecast_2040.xlsx"
RESERVE_MARGIN_FILE = BASE_DIR / "india_reserve_margins_2013_2024.xlsx"
CEA_COMP_FILE = BASE_DIR / "cea_fiscal_year_peak_comparison.xlsx"

ERA_CUTOFF = config.ERA_CUTOFF
CHECKPOINT_YEARS = config.CHECKPOINT_YEARS

def hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

@st.cache_data
def load_data():
    master = pd.read_excel(MASTER_FILE, sheet_name="MASTER_monthly")
    master["year_month"] = pd.PeriodIndex(master["year_month"], freq="M")
    master["date"] = master["year_month"].dt.to_timestamp()
    master = master.sort_values("date").reset_index(drop=True)

    harmonized = pd.read_excel(MASTER_FILE, sheet_name="gen_by_source_harmonized")
    harmonized["date"] = pd.to_datetime(harmonized["date"])

    demand = pd.read_excel(DEMAND_FORECAST_FILE, index_col=0)
    demand.index = pd.to_datetime(demand.index)

    generation = pd.read_excel(GENERATION_FORECAST_FILE, index_col=0)
    generation.index = pd.to_datetime(generation.index)

    peak = pd.read_excel(PEAK_FORECAST_FILE, index_col=0) if PEAK_FORECAST_FILE.exists() else None
    if peak is not None:
        peak.index = pd.to_datetime(peak.index)

    daily = pd.read_excel(MASTER_FILE, sheet_name="national_demand_daily")
    daily["date"] = pd.to_datetime(daily["date"])

    reserve = pd.read_excel(RESERVE_MARGIN_FILE) if RESERVE_MARGIN_FILE.exists() else None
    cea_comp = pd.read_excel(CEA_COMP_FILE, sheet_name="cea_fiscal_year_comparison") if CEA_COMP_FILE.exists() else None
    backcast = pd.read_excel(CEA_COMP_FILE, sheet_name="historical_backcast_test") if CEA_COMP_FILE.exists() else None

    return master, harmonized, demand, generation, peak, daily, reserve, cea_comp, backcast

try:
    master, harmonized, demand_fc, generation_fc, peak_fc, daily_df, reserve_df, cea_comp_df, backcast_df = load_data()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"Error loading dashboard data: {e}")
    st.stop()

st.title("⚡ India National Power System: Forecasting, CEA Benchmarks & Reserve Margins")

section = st.radio(
    "Section",
    [
        "Historical Trends",
        "Source Mix",
        "Forecast & Structural Scenarios (to 2040)",
        "Resource Adequacy & Reserve Margins",
        "Demand vs Supply Response",
        "Date Predictor (Leak-Free Backtest)",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

# ----------------- 1. Historical Trends -----------------
if section == "Historical Trends":
    st.subheader("Historical Grid Metrics & Coincident Peak (2013–2024)")
    metric_options = ["avg_daily_demand", "avg_daily_generation", "monthly_peak_demand_mw", "avg_daily_shortage_mw"]
    metric = st.selectbox("Select Historical Metric", metric_options)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=master["date"], y=master[metric], mode="lines+markers", name=metric,
        line=dict(color="#1f77b4", width=2)
    ))

    if "low_coverage_flag" in master.columns:
        low_cov = master[master["low_coverage_flag"]]
        if len(low_cov):
            fig.add_trace(go.Scatter(
                x=low_cov["date"], y=low_cov[metric], mode="markers",
                name="Low-coverage month (<20 days reported)",
                marker=dict(color="orange", size=8, symbol="x")
            ))

    fig.add_vline(x=ERA_CUTOFF.timestamp() * 1000, line_dash="dash", line_color="red",
                   annotation_text="Reporting Era Cutoff (May 2017)")

    fig.update_layout(height=520, margin=dict(t=40), xaxis_title="Date", yaxis_title=metric)
    st.plotly_chart(fig, use_container_width=True)

# ----------------- 2. Source Mix -----------------
if section == "Source Mix":
    st.subheader("Generation Source Mix (Dec 2018 onward)")
    st.caption("Clean detailed reporting era with reliable disaggregated coal, hydro, nuclear, and renewables.")

    reliable_start = pd.Timestamp("2018-12-01")
    detailed = harmonized[harmonized["date"] >= reliable_start].copy()
    detailed["year_month"] = detailed["date"].dt.to_period("M")
    src_cols = ["coal_lignite_mu", "renewables_mu", "hydro_mu", "nuclear_mu", "gas_naptha_diesel_mu"]
    src_cols = [c for c in src_cols if c in detailed.columns]

    detailed["_ym_ts"] = detailed["year_month"].dt.to_timestamp()
    monthly_mu = detailed.groupby("_ym_ts")[src_cols].sum()

    year_list = sorted(monthly_mu.index.year.unique())
    selected_yr = st.selectbox("Select Year", options=[str(y) for y in year_list], index=len(year_list) - 1)
    sel_mu = monthly_mu[monthly_mu.index.year == int(selected_yr)].sum()
    sel_share = sel_mu / sel_mu.sum() * 100

    fig_pie = go.Figure(go.Pie(
        labels=sel_share.index,
        values=sel_share.values,
        textinfo="label+percent",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig_pie.update_layout(height=520, title=f"Generation Source Mix — {selected_yr}")
    st.plotly_chart(fig_pie, use_container_width=True)

# ----------------- 3. Forecast & Structural Scenarios -----------------
if section == "Forecast & Structural Scenarios (to 2040)":
    st.subheader("Long-Horizon Forecasting with Three Methodological Tiers")
    st.info(
        "📌 **Three Methodological Tiers:**\n"
        "- **1. Validated Horizon (Months 1–6):** Empirically validated by rolling-origin harness where SARIMA statistically beats baselines ($p < 0.05$).\n"
        "- **2. Indicative Horizon (Months 7–24):** Directional trend projection; DM tests show models equal to naive baselines.\n"
        "- **3. Structural Scenarios (>24 Months):** Divergent policy and trend pathways; no model can claim single-point precision over 15 years."
    )

    sc_choice = st.selectbox(
        "Select Extrapolation Scenario (>24 Months)",
        [
            "Scenario A: Fitted Damped Trend (~1.2% Demand, ~1.6% Peak CAGR)",
            "Scenario B: CEA Official Target (6.41% CAGR)",
            "Scenario C: Observed Post-COVID Trend (~5.0% Demand, ~5.8% Peak CAGR)",
            "Compare All Structural Scenarios",
        ]
    )

    fig = go.Figure()
    val_dem = demand_fc[demand_fc["horizon_tier"] == "Validated (<=6m)"]
    ind_dem = demand_fc[demand_fc["horizon_tier"] == "Indicative (7-24m)"]
    ext_dem = demand_fc[demand_fc["horizon_tier"] == "Scenario (>24m)"]

    # 1. Validated (Solid)
    fig.add_trace(go.Scatter(
        x=val_dem.index, y=val_dem["forecast"],
        mode="lines", name="Validated Horizon (≤6m, DM p<0.05)",
        line=dict(color="#FF4136", width=3.5)
    ))

    # 2. Indicative (Dash-dot)
    part_ind = pd.concat([val_dem.iloc[[-1]], ind_dem])
    fig.add_trace(go.Scatter(
        x=part_ind.index, y=part_ind["forecast"],
        mode="lines", name="Indicative Horizon (7–24m)",
        line=dict(color="#FF851B", width=2.5, dash="dashdot")
    ))

    # 3. Scenarios (>24m)
    boundary = ind_dem.iloc[[-1]] if len(ind_dem) > 0 else val_dem.iloc[[-1]]

    if sc_choice == "Compare All Structural Scenarios":
        sc_map = [
            ("scenario_a_damped", "Scenario A (Damped Trend ~1.2%)", "#7FDBFF", "dash"),
            ("scenario_b_cea", "Scenario B (CEA Official 6.41%)", "#2ECC40", "dot"),
            ("scenario_c_recent", "Scenario C (Observed Post-COVID ~5.0%)", "#B10DC9", "dashdot"),
        ]
        for col_name, label, color, dash in sc_map:
            if col_name in ext_dem.columns:
                part = pd.concat([boundary, ext_dem])
                fig.add_trace(go.Scatter(
                    x=part.index, y=part[col_name],
                    mode="lines", name=label,
                    line=dict(color=color, width=2.5, dash=dash)
                ))
    else:
        col_target = "forecast"
        if "Scenario B" in sc_choice:
            col_target = "scenario_b_cea"
        elif "Scenario C" in sc_choice:
            col_target = "scenario_c_recent"

        part = pd.concat([boundary, ext_dem])
        fig.add_trace(go.Scatter(
            x=part.index, y=part[col_target],
            mode="lines", name=sc_choice,
            line=dict(color="#FF4136", width=2.5, dash="dash")
        ))

    # Confidence interval
    fig.add_trace(go.Scatter(
        x=list(demand_fc.index) + list(demand_fc.index[::-1]),
        y=list(demand_fc["ci_upper_95"]) + list(demand_fc["ci_lower_95"][::-1]),
        fill="toself", fillcolor=hex_to_rgba("#FF4136", 0.10),
        line=dict(width=0), name="95% Confidence Band", hoverinfo="skip"
    ))

    fig.update_layout(
        height=580, xaxis_title="Date", yaxis_title="Energy Met (MU/day)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Required Gross Generation Sensitivity (accounting for auxiliary & loss drift)")
    st.caption("Central empirical median ratio: 0.976 (2019-2022). Sensitivity evaluated between 0.96 (high loss) and 0.98 (low loss).")

    req_rows = []
    for yr in CHECKPOINT_YEARS:
        dt = pd.Timestamp(f"{yr}-12-01")
        if dt in generation_fc.index:
            r = generation_fc.loc[dt]
            spread = r["required_gen_high_loss_096"] - r["required_gen_low_loss_098"]
            req_rows.append({
                "Checkpoint Year": yr,
                "Demand Forecast (MU/d)": f"{r['demand_forecast']:,.0f}",
                "Required Gen @ 0.98 (MU/d)": f"{r['required_gen_low_loss_098']:,.0f}",
                "Required Gen @ 0.976 (Central)": f"{r['required_gen_central']:,.0f}",
                "Required Gen @ 0.96 (MU/d)": f"{r['required_gen_high_loss_096']:,.0f}",
                "Sensitivity Spread (MU/d)": f"{spread:,.0f}",
                "Tier": r["horizon_tier"],
            })
    st.table(pd.DataFrame(req_rows).set_index("Checkpoint Year"))

# ----------------- 4. Resource Adequacy & Reserve Margins -----------------
if section == "Resource Adequacy & Reserve Margins":
    st.subheader("Genuine Grid Adequacy & Reserve Margin Analysis")
    st.info(
        "💡 **Grid Adequacy Definition:** Generation does not build up an 'energy surplus'. Adequacy is governed by whether "
        "**dependable firm capacity** exceeds **coincident peak demand** with a safe reserve margin (>15%)."
    )

    t1, t2, t3 = st.tabs([
        "1. Dependable Reserve Margin Collapse (2013–2024)",
        "2. Coincident Peak vs CEA 20th EPS (Fiscal Year)",
        "3. Out-of-Sample Backcast Test (FY20–FY24)",
    ])

    with t1:
        st.write("#### All-India Installed vs Dependable Capacity & Reserve Margins")
        st.caption("Data sourced from Official CEA Installed Capacity Reports (as of March 31 of each year). Derating factors: Thermal 80%, Hydro 60%, Nuclear 80%, RES 15% (evening firm credit).")

        if reserve_df is not None:
            fig_res = go.Figure()
            fig_res.add_trace(go.Bar(
                x=reserve_df["fiscal_year"], y=reserve_df["installed_capacity_gw"],
                name="Nominal Installed Capacity (GW)", marker_color="#aec7e8"
            ))
            fig_res.add_trace(go.Bar(
                x=reserve_df["fiscal_year"], y=reserve_df["dependable_capacity_gw"],
                name="Dependable Firm Capacity (GW)", marker_color="#1f77b4"
            ))
            fig_res.add_trace(go.Scatter(
                x=reserve_df["fiscal_year"], y=reserve_df["coincident_peak_gw"],
                mode="lines+markers", name="Actual Coincident Peak Demand (GW)",
                line=dict(color="#d62728", width=3.5)
            ))
            fig_res.update_layout(height=500, barmode="group", xaxis_title="Fiscal Year", yaxis_title="Gigawatts (GW)")
            st.plotly_chart(fig_res, use_container_width=True)

            st.write("#### Reserve Margin Progression Table")
            st.dataframe(reserve_df[[
                "fiscal_year", "installed_capacity_gw", "dependable_capacity_gw",
                "coincident_peak_gw", "nominal_margin_pct", "dependable_reserve_margin_pct"
            ]].rename(columns={
                "fiscal_year": "Fiscal Year",
                "installed_capacity_gw": "Installed (GW)",
                "dependable_capacity_gw": "Dependable (GW)",
                "coincident_peak_gw": "Peak Demand (GW)",
                "nominal_margin_pct": "Nominal Margin (%)",
                "dependable_reserve_margin_pct": "Dependable Margin (%)"
            }), use_container_width=True)

            st.markdown(
                """
                **Critical Insight:** While nominal capacity surged to 442 GW in 2024, **dependable reserve margin collapsed from 44.6% in 2016 to just 5.7% in 2024**.
                Because solar cannot generate during evening peak hours, the grid's operational cushion has narrowed significantly, requiring emergency imported-coal and gas peaking mandates.
                """
            )

    with t2:
        st.write("#### Coincident Peak Demand vs Official CEA 20th EPS Benchmarks (Table 4.1)")
        st.caption("Evaluated as the true Fiscal Year Maximum (April to March maximum), not December estimates.")

        if cea_comp_df is not None:
            st.table(cea_comp_df)
            st.markdown(
                """
                **Finding:** The empirical trend model forecasts **260.7 GW for FY 2026-27**, sitting 5.9% below CEA's 277.2 GW.
                The gap widens to 17.7% by 2037 (383 GW vs 465 GW), mirroring historical cycles where CEA Electric Power Surveys over-projected empirical trend demand by 10–25%.
                """
            )

    with t3:
        st.write("#### Out-of-Sample Historical Backcast Test (5-Year Validation)")
        st.caption("Models trained strictly on data prior to March 2019 (pre-COVID) and projected across 5 unobserved fiscal years.")

        if backcast_df is not None:
            st.table(backcast_df)
            st.caption(f"Mean Absolute Percentage Error (MAPE) across 5 out-of-sample fiscal years: **7.12%**.")

# ----------------- 5. Demand vs Supply Response -----------------
elif section == "Demand vs Supply Response":
    streamlit_panel(str(BASE_DIR))

# ----------------- 6. Date Predictor -----------------
elif section == "Date Predictor (Leak-Free Backtest)":
    st.subheader("Intra-Month Date Predictor (Airtight Pre-Month Baseline)")
    st.caption("Day-specific predictions strictly limited to the validated horizon (<=6 months). Dates beyond 6 months return representative monthly profiles.")

    _profile = build_profile(daily_df)
    _master_pred = master.copy()
    _master_pred["year_month"] = _master_pred["year_month"].astype(str).str[:7]

    picked_date = st.date_input("Select Target Date", value=date(2025, 4, 15), min_value=date(2013, 4, 1), max_value=date(2040, 12, 31))

    res = predict_day(picked_date, demand_fc, generation_fc, daily_df, _master_pred, _profile)

    if res.get("mode") == "out_of_range" or res.get("baseline_mu") is None:
        st.warning("\n".join(res.get("notes", ["Date out of range."])))
    else:
        m1, m2 = st.columns(2)
        m1.metric("Expected National Demand (MU/day)", f"{res['estimate_mu']:,.1f}", delta=f"{(res['weekday_factor'] - 1.0)*100:+.1f}% vs month mean")
        if res.get("peak_mw_estimate"):
            m2.metric("Estimated Peak (MW)", f"{res['peak_mw_estimate']:,.0f}")

        st.caption(f"Tier: **{res.get('tier', 'Indicative')}** | Plausible range: **{res['low_mu']:,.1f}** to **{res['high_mu']:,.1f}** MU/day")

        for note in res.get("notes", []):
            st.info(note)

        with st.expander("Airtight Out-of-Sample Backtest Results (Zero Oracle Leakage)"):
            bt = run_pre_month_forecast_backtest(daily_df, master, holdout_months=12)
            if "error" not in bt:
                st.write(f"- **Evaluated Test Days:** {bt['n_days']} across {bt['holdout_months']} holdout months")
                st.write(f"- **Lag-7 Naive (Same Day Prior Week) MAPE:** **{bt['MAPE_lag7_naive_pct']:.2f}%** (Best Short-Horizon Baseline)")
                st.write(f"- **Profile Model (Pre-Month Forecast Baseline) MAPE:** **{bt['MAPE_profile_with_forecast_base_pct']:.2f}%**")
                st.write(f"- **Flat Pre-Month Forecast Baseline MAPE:** **{bt['MAPE_flat_forecast_pct']:.2f}%**")
                st.caption(bt["note"])
