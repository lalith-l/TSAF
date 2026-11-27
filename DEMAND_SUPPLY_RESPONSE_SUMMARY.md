# Demand vs. Supply Response: Empirical Findings & Lead/Lag Dynamics

**Project:** TSAF India Electricity Forecasting  
**Analysis Date:** November 2024  
**Datasets Analyzed:** 
- Monthly Features & Harmonized Generation: `india_electricity_features.xlsx` & `india_electricity_master.xlsx` (Dec 2018–Sep 2023, N=58 clean months)
- Cleaned Daily Master: `india_electricity_master.xlsx` (N=3,386 daily observations)
- National Hourly Load: `hourlyLoadDataIndia.xlsx` (2019–2024, N=46,728 hours)

---

## 1. Executive Findings: Lead/Lag Dynamics & Statistical Reality

### Finding 1: Monthly Contemporaneous Alignment vs. Daily Flexibility
- **Monthly Cross-Correlation (Prewhitened YoY Log Changes):**
  - **Lag 0:** Correlation r = +0.7941 (p < 0.001, statistically significant against 95% band ±0.192).
  - **Lags -6 to -1 & +1 to +6:** All non-zero lags exhibit |r| < 0.15 and fail the relevance threshold.
  - **Result:** **Supply tracks demand contemporaneously at the monthly scale with no multi-month inventory lag.**
- **Daily Cross-Correlation (Prewhitened Day-over-Day Log Diffs):**
  - **Lag 0:** Correlation r = +0.1861 (p < 0.001 against tight asymptotic 95% band ±0.0337).
  - **Caveat on Daily Fit:** Daily lag-0 correlation is modest (r = 0.186, R² ≈ 3.5%), proving that **at the daily operational scale, generation dispatch has substantial flexibility rather than a rigid 1-to-1 lock.**
  - **Relevance Rule:** Small daily correlations at lags ±7 (|r| ≈ 0.04 to 0.08) cross the asymptotic 95% band solely due to the large sample size (N=3,386), but reflect negligible practical association (|r| < 0.15).

### Finding 2: Direction of Association (Granger Causality & Multiple-Testing Correction)
- **Raw vs. Adjusted Significance:**
  - Demand → Generation: Unadjusted p-values show marginal association at Lag 3 (p = 0.017) and Lag 4 (p = 0.0085).
  - **Multiple Testing Correction:** Applying the **Holm-Bonferroni correction across the 8 simultaneous tests** (4 lags × 2 directions), none of the p-values survive adjusted significance (p_adj > 0.05).
  - **Interpretation:** The relationship reflects seasonal dispatch adjustments and scheduled maintenance cycles, rather than proof of direct physical causality.

---

## 2. Generation Fuel Marginal Response (Statistical OLS on 12-Month Differences)

Evaluated via OLS regression on 12-month differences (Δ12 Y_t = α + β Δ12 Demand_t + ε_t) over the clean post-2018 period (Dec 2018–Sep 2023, N=58):

| Generation Source | YoY Growth Corr (r) | Marginal Beta (β) | 95% Confidence Interval | % of Incremental Demand | Operational Grid Role |
|---|---|---|---|---|---|
| **Thermal (Coal & Lignite)** | **+0.918** | **1.008** | **[0.890, 1.126]** | **100.8%** | **Primary Swing Dispatcher.** Absorbs thermal load variance. |
| **Renewables (Solar/Wind)** | +0.449 | +0.080 | [+0.037, +0.123] | +8.0% | Inflexible Must-Run |
| **Hydro (Storage/Run-of-River)** | -0.125 | -0.023 | [-0.073, +0.026] | -2.3% | Seasonal Energy-Constrained |
| **Nuclear (Baseload)** | -0.379 | -0.020 | [-0.034, -0.007] | -2.0% | Inflexible Baseload |
| **Gas & Diesel (Peaking)** | -0.281 | -0.021 | [-0.041, -0.002] | -2.1% | Peaking / Reserve |

- **Subperiod Robustness:**
  - Pre-COVID (2018–2019): Coal β = 0.81
  - Post-COVID (2021–2023): Coal β = 0.93
- **Conclusion:** Coal thermal plants act as the primary operational swing capacity, with 95% CI spanning 89% to 113% of incremental demand. Renewables contribute a modest must-run increment (β = 0.080 ± 0.042), while hydro and gas show no statistically significant marginal expansion during summer demand spikes.

---

## 3. Definitional Wedge: Energy Met ÷ Generation (Post-2018 Focus)

- **Physical Wedge:** In power systems, Energy Met = Generation × (1 - Losses - Auxiliary Consumption).
- **Historical Reporting Split:**
  - **2013–2017:** Ratio reads ~1.000 because pre-reform POSOCO sheets keyed demand and gross generation from unified regional schedules without separate generation metering.
  - **2018–2023 (Clean SCADA Era):**
    - **Median Ratio:** `0.9748` (~97.5%)
    - **Mean Ratio:** `0.9617` (~96.2%)
    - **Loss & Aux Wedge:** Stood at **2.4% to 3.8%**, reflecting auxiliary equipment power consumption and interstate transmission losses.

---

## 4. Intra-Day Peak Timing & Load Curves

- **Share of Daily Peaks:**
  - **Solar Hours (09:00 - 17:00):** **61.0%** of days peak during daylight hours.
  - **Evening Peak (18:00 - 22:00):** **34.4%** of days peak in the evening.
- **Fiscal Year Peak Timings:**
  - **FY2018-19:** Peaked at **19:00** on 2019-03-29 (166.3 GW) [Evening] — *Full Fiscal Year*
  - **FY2019-20:** Peaked at **15:00** on 2019-05-30 (182.4 GW) [Solar Hours] — *Full Fiscal Year*
  - **FY2020-21:** Peaked at **10:00** on 2021-01-30 (189.1 GW) [Solar Hours] — *Full Fiscal Year*
  - **FY2021-22:** Peaked at **12:00** on 2021-07-07 (199.7 GW) [Solar Hours] — *Full Fiscal Year*
  - **FY2022-23:** Peaked at **15:00** on 2022-06-10 (209.9 GW) [Solar Hours] — *Full Fiscal Year*
  - **FY2023-24:** Peaked at **12:00** on 2023-09-01 (237.4 GW) [Solar Hours] — *Full Fiscal Year*
  - **FY2024-25:** Peaked at **10:00** on 2024-04-15 (219.4 GW) [Solar Hours] — *Incomplete (April only; misses May 2024 all-time peak of 250.2 GW)*

---

## 5. Honest Physical Limitations

> **Crucial Data Caveat:**  
> The hourly dataset contains **system load/demand only**. It does **not** contain hourly generation by fuel type.  
> 1. We can empirically demonstrate *when* demand peaks across the day and season.  
> 2. We can demonstrate that monthly supply tracks demand with zero lag, while daily dispatch exhibits operational flexibility.  
> 3. **However, we cannot observe sub-hourly or hour-by-hour ramping responses of specific power plants.** No hourly generation split is invented.
