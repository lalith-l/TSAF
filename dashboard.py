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
    st.caption("Cleaned, harmonized national grid time series with structural break annotations and outlier masks.")

    view_type = st.selectbox(
        "Select Metric View",
        [
            "Demand, Generation & Consumption (Interactive Triple-Line Overview)",
            "National Energy Demand Met (avg_daily_demand, MU/day)",
            "Total Gross Generation (avg_daily_generation, MU/day)",
            "Reported Electricity Consumption (avg_daily_consumption, MU/day)",
            "Monthly Coincident Peak Demand (monthly_peak_demand_mw, MW)",
            "Average Daily Peak Shortage (avg_daily_shortage_mw, MW)",
        ]
    )

    fig = go.Figure()

    if "Demand, Generation & Consumption" in view_type:
        fig.add_trace(go.Scatter(
            x=master["date"], y=master["avg_daily_demand"],
            mode="lines", name="Demand Met (MU/day)",
            line=dict(color="#1f77b4", width=2.5)
        ))
        fig.add_trace(go.Scatter(
            x=master["date"], y=master["avg_daily_generation"],
            mode="lines", name="Gross Generation (MU/day)",
            line=dict(color="#2ca02c", width=2.0, dash="dash")
        ))
        if "avg_daily_consumption" in master.columns:
            fig.add_trace(go.Scatter(
                x=master["date"], y=master["avg_daily_consumption"],
                mode="lines", name="Consumption (MU/day)",
                line=dict(color="#ff7f0e", width=1.5, dash="dot")
            ))

        # Annotate low coverage months with Orange X
        if "low_coverage_flag" in master.columns:
            low_cov = master[master["low_coverage_flag"]]
            if len(low_cov):
                fig.add_trace(go.Scatter(
                    x=low_cov["date"], y=low_cov["avg_daily_demand"], mode="markers",
                    name="Interpolated / Low-Coverage Month (<20 days reported)",
                    marker=dict(color="orange", size=9, symbol="x", line=dict(width=2, color="darkorange"))
                ))

        yaxis_title = "Energy (MU/day)"
    else:
        # Extract column
        metric_col = (
            "avg_daily_demand" if "avg_daily_demand" in view_type else
            "avg_daily_generation" if "avg_daily_generation" in view_type else
            "avg_daily_consumption" if "avg_daily_consumption" in view_type else
            "monthly_peak_demand_mw" if "monthly_peak_demand_mw" in view_type else
            "avg_daily_shortage_mw"
        )
        fig.add_trace(go.Scatter(
            x=master["date"], y=master[metric_col], mode="lines+markers", name=metric_col,
            line=dict(color="#1f77b4", width=2.2)
        ))

        if "low_coverage_flag" in master.columns:
            low_cov = master[master["low_coverage_flag"]]
            if len(low_cov):
                fig.add_trace(go.Scatter(
                    x=low_cov["date"], y=low_cov[metric_col], mode="markers",
                    name="Interpolated / Low-Coverage Month (<20 days)",
                    marker=dict(color="orange", size=9, symbol="x", line=dict(width=2, color="darkorange"))
                ))

        yaxis_title = "Megawatts (MW)" if "mw" in metric_col else "MU/day"

    fig.add_vline(x=ERA_CUTOFF.timestamp() * 1000, line_dash="dash", line_color="red",
                  annotation_text="May 2017 Format Change Cutoff", annotation_position="top left")

    fig.update_layout(
        height=540, margin=dict(t=40), xaxis_title="Date", yaxis_title=yaxis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------- 2. Source Mix -----------------
if section == "Source Mix":
    st.subheader("Generation Source Mix (Dec 2018 onward)")
    st.caption("Clean detailed reporting era with reliable disaggregated coal, hydro, nuclear, gas, and renewables.")

    reliable_start = pd.Timestamp("2018-12-01")
    detailed = harmonized[harmonized["date"] >= reliable_start].copy()
    detailed["year_month"] = detailed["date"].dt.to_period("M")
    src_cols = ["coal_lignite_mu", "renewables_mu", "hydro_mu", "nuclear_mu", "gas_naptha_diesel_mu"]
    src_cols = [c for c in src_cols if c in detailed.columns]

    detailed["_ym_ts"] = detailed["year_month"].dt.to_timestamp()
    monthly_mu = detailed.groupby("_ym_ts")[src_cols].sum()

    agg_toggle = st.radio("Aggregation Level", ["Yearly Aggregate", "Monthly View"], horizontal=True)

    if agg_toggle == "Yearly Aggregate":
        year_list = sorted(monthly_mu.index.year.unique())
        selected_yr = st.selectbox("Select Year", options=[str(y) for y in year_list], index=len(year_list) - 1)
        sel_mu = monthly_mu[monthly_mu.index.year == int(selected_yr)].sum()
        title_pie = f"Annual Generation Source Mix — {selected_yr}"
    else:
        ym_list = sorted(monthly_mu.index.strftime("%Y-%m").unique())
        selected_ym = st.selectbox("Select Month", options=ym_list, index=len(ym_list) - 1)
        sel_mu = monthly_mu.loc[pd.Timestamp(f"{selected_ym}-01")]
        title_pie = f"Monthly Generation Source Mix — {selected_ym}"

    sel_share = sel_mu / sel_mu.sum() * 100
    color_map = {
        "coal_lignite_mu": "#8B0000",
        "renewables_mu": "#32CD32",
        "hydro_mu": "#1E90FF",
        "nuclear_mu": "#FF8C00",
        "gas_naptha_diesel_mu": "#9370DB"
    }
    pie_colors = [color_map.get(c, "#a0aec0") for c in sel_share.index]

    fig_pie = go.Figure(go.Pie(
        labels=["Coal & Lignite", "Renewables (Solar/Wind)", "Hydro", "Nuclear", "Gas & Diesel"][:len(sel_share)],
        values=sel_share.values,
        textinfo="label+percent",
        marker=dict(colors=pie_colors),
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig_pie.update_layout(height=480, title=title_pie)
    st.plotly_chart(fig_pie, use_container_width=True)

    with st.expander("🎛️ Interactive Generation Mix Builder (What-If Simulation)"):
        st.write("#### Simulate Future Grid Fuel Shares & Dependable Capacity Impact")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            re_slider = st.slider("Target Renewable Generation Share (%)", min_value=15, max_value=60, value=30, step=5)
            coal_slider = st.slider("Target Coal Generation Share (%)", min_value=30, max_value=75, value=55, step=5)
        with col_s2:
            hydro_share = max(0, 100 - re_slider - coal_slider - 3)
            st.metric("Implied Hydro & Gas Share", f"{hydro_share:.1f}%")
            st.metric("Estimated Baseload Nuclear", "3.0%")
            st.info(f"Simulated non-fossil generation share: **{re_slider + hydro_share + 3:.1f}%**")

# ----------------- 3. Forecast & Structural Scenarios -----------------
if section == "Forecast & Structural Scenarios (to 2040)":
    st.subheader("Long-Horizon Forecasting with Three Methodological Tiers")
    st.info(
        "📌 **Three Methodological Tiers:**\n"
        "- **1. Validated Horizon (Months 1–6):** Empirically validated by rolling-origin harness where SARIMA statistically beats baselines ($p < 0.05$).\n"
        "- **2. Indicative Horizon (Months 7–24):** Directional trend projection; DM tests show models equal to naive baselines.\n"
        "- **3. Structural Scenarios (>24 Months):** Divergent policy and trend pathways; bounded by structural scenarios rather than point extrapolations."
    )

    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        sc_choice = st.selectbox(
            "Select Extrapolation Scenario (>24 Months)",
            [
                "Scenario A: Fitted Damped Trend (~1.2% Demand, ~1.6% Peak CAGR)",
                "Scenario B: CEA Official Target (6.41% CAGR)",
                "Scenario C: Observed Post-COVID Trend (~5.0% Demand, ~5.8% Peak CAGR)",
                "Scenario D: High Efficiency Lower Bound (~1.5% CAGR)",
                "Compare All Structural Scenarios",
            ]
        )
    with c2:
        freq_view = st.radio("Frequency View", ["Monthly View", "Yearly Annualized View"], horizontal=True)
    with c3:
        show_ci = st.checkbox("Show 95% Confidence Interval Band", value=True)

    fig = go.Figure()

    if freq_view == "Monthly View":
        val_dem = demand_fc[demand_fc["horizon_tier"] == "Validated (<=6m)"]
        ind_dem = demand_fc[demand_fc["horizon_tier"] == "Indicative (7-24m)"]
        ext_dem = demand_fc[demand_fc["horizon_tier"] == "Scenario (>24m)"]

        # 1. Validated Demand (Solid Red)
        fig.add_trace(go.Scatter(
            x=val_dem.index, y=val_dem["forecast"],
            mode="lines", name="Demand: Validated (≤6m, DM p<0.05)",
            line=dict(color="#FF4136", width=3.5)
        ))

        # 2. Indicative Demand (Dash-dot Orange)
        part_ind = pd.concat([val_dem.iloc[[-1]], ind_dem])
        fig.add_trace(go.Scatter(
            x=part_ind.index, y=part_ind["forecast"],
            mode="lines", name="Demand: Indicative (7–24m)",
            line=dict(color="#FF851B", width=2.5, dash="dashdot")
        ))

        # 3. Required Generation Forecast (Blue Line)
        fig.add_trace(go.Scatter(
            x=generation_fc.index, y=generation_fc["required_gen_central"],
            mode="lines", name="Required Gross Generation (Central @ 0.976)",
            line=dict(color="#0074D9", width=2.5, dash="dash")
        ))

        # 4. Scenarios (>24m)
        boundary = ind_dem.iloc[[-1]] if len(ind_dem) > 0 else val_dem.iloc[[-1]]

        if sc_choice == "Compare All Structural Scenarios":
            sc_map = [
                ("scenario_a_damped", "Scenario A (Damped Trend ~1.2%)", "#7FDBFF", "dash"),
                ("scenario_b_cea", "Scenario B (CEA Official 6.41%)", "#2ECC40", "dot"),
                ("scenario_c_recent", "Scenario C (Observed Post-COVID ~5.0%)", "#B10DC9", "dashdot"),
                ("scenario_d_low", "Scenario D (High Efficiency ~1.5%)", "#AAAAAA", "dot"),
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
            elif "Scenario D" in sc_choice:
                col_target = "scenario_d_low"

            part = pd.concat([boundary, ext_dem])
            fig.add_trace(go.Scatter(
                x=part.index, y=part[col_target],
                mode="lines", name=f"Demand: {sc_choice}",
                line=dict(color="#FF4136", width=2.5, dash="dash")
            ))

        # Confidence interval band
        if show_ci:
            fig.add_trace(go.Scatter(
                x=list(demand_fc.index) + list(demand_fc.index[::-1]),
                y=list(demand_fc["ci_upper_95"]) + list(demand_fc["ci_lower_95"][::-1]),
                fill="toself", fillcolor=hex_to_rgba("#FF4136", 0.10),
                line=dict(width=0), name="95% Confidence Band (Demand)", hoverinfo="skip"
            ))

        yaxis_label = "Energy Met / Generation (MU/day)"
    else:
        # Yearly view
        dem_yr = demand_fc.resample("YE")["forecast"].mean() * 365.25 / 1000.0  # TWh/yr
        gen_yr = generation_fc.resample("YE")["required_gen_central"].mean() * 365.25 / 1000.0
        fig.add_trace(go.Bar(x=dem_yr.index.year, y=dem_yr.values, name="Annual Demand Met (TWh/yr)", marker_color="#FF4136"))
        fig.add_trace(go.Bar(x=gen_yr.index.year, y=gen_yr.values, name="Required Gross Generation (TWh/yr)", marker_color="#0074D9"))
        fig.update_layout(barmode="group")
        yaxis_label = "Terawatt-hours per Year (TWh/yr)"

    fig.update_layout(
        height=560, xaxis_title="Date", yaxis_title=yaxis_label,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Required Gross Generation Sensitivity Table (accounting for auxiliary & loss drift)")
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
        "💡 **Grid Adequacy Standard:** Generation does not build up an 'energy surplus' in a battery-less grid. "
        "Adequacy is defined as whether **dependable firm capacity** exceeds **coincident peak demand** with a safe reserve margin **above 15%**."
    )

    t1, t2, t3, t4 = st.tabs([
        "1. Dependable Reserve Margin Collapse (2013–2024)",
        "2. Coincident Peak vs CEA 20th EPS (Fiscal Year)",
        "3. Out-of-Sample Backtest (FY20–FY24)",
        "4. Capacity Derating Sensitivity Grid",
    ])

    with t1:
        st.write("#### All-India Installed vs Dependable Capacity & Reserve Margins")
        st.caption("Data sourced from Official CEA Installed Capacity Reports (March 31 of each year). Derating factors: Thermal 80%, Hydro 60%, Nuclear 80%, RES 15% (evening firm credit).")

        if reserve_df is not None:
            fig_res = go.Figure()
            # White / light slate installed bars
            fig_res.add_trace(go.Bar(
                x=reserve_df["fiscal_year"], y=reserve_df["installed_capacity_gw"],
                name="Nominal Installed Capacity (GW)",
                marker=dict(color="#f1f5f9", line=dict(color="#64748b", width=1.5))
            ))
            # Blue dependable bars
            fig_res.add_trace(go.Bar(
                x=reserve_df["fiscal_year"], y=reserve_df["dependable_capacity_gw"],
                name="Dependable Firm Capacity (GW)",
                marker=dict(color="#1f77b4")
            ))
            # Red peak line with markers
            fig_res.add_trace(go.Scatter(
                x=reserve_df["fiscal_year"], y=reserve_df["coincident_peak_gw"],
                mode="lines+markers", name="Actual Coincident Peak Demand (GW)",
                line=dict(color="#d62728", width=3.5),
                marker=dict(size=8, color="#d62728")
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
                **Critical Finding:** While nominal installed capacity reached 442.9 GW (+86.2% margin), **dependable evening peak reserve margin collapsed from 44.6% in 2016 to just 5.7% in 2024** (sub-15% safety standard).
                Because solar cannot generate during non-solar evening peak hours, the grid's operational cushion has tightened to critical levels.
                """
            )

    with t2:
        st.write("#### Coincident Peak Demand vs Official CEA 20th EPS Benchmarks (Table 4.1)")
        st.caption("Evaluated as the true Fiscal Year Maximum (April to March peak), not calendar December estimates.")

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

    with t4:
        st.write("#### Capacity Derating Factor Sensitivity Matrix (2024 Dependable Margin)")
        st.caption("Evaluating how dependable reserve margin varies across thermal availability (75%–85%) and renewable evening capacity credit (0%–20%).")

        thermal_deratings = [0.75, 0.80, 0.85]
        wind_deratings = [0.10, 0.15, 0.20]
        solar_credit = 0.00  # 0% evening peak

        # FY24 baseline capacity (GW): Thermal=243.2, Hydro=46.9 (derated 60%), Nuclear=7.5 (derated 80%), Wind=45.9, Solar=81.8
        grid_rows = []
        for t_rate in thermal_deratings:
            for w_rate in wind_deratings:
                dep_cap = (243.2 * t_rate) + (46.9 * 0.60) + (7.5 * 0.80) + (45.9 * w_rate) + (81.8 * solar_credit)
                margin = (dep_cap - 250.2) / 250.2 * 100.0
                status = "Critical (<10%)" if margin < 10 else "Adequate (≥15%)" if margin >= 15 else "Tight (10-15%)"
                grid_rows.append({
                    "Thermal Derating": f"{int(t_rate*100)}%",
                    "Wind Evening Credit": f"{int(w_rate*100)}%",
                    "Dependable Capacity (GW)": f"{dep_cap:.1f}",
                    "Dependable Margin (%)": f"{margin:+.1f}%",
                    "Grid Status": status
                })
        st.dataframe(pd.DataFrame(grid_rows), use_container_width=True)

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
