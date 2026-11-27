# Demand vs. Supply Response: Empirical Findings & Lead/Lag Dynamics

**Project:** TSAF India Electricity Forecasting  
**Analysis Date:** November 2026  
**Datasets Analyzed:** 
- Monthly Features & Harmonized Generation: `india_electricity_features.xlsx` & `india_electricity_master.xlsx` (Dec 2018–Sep 2023, N=57 12-month diff observations, N=67 1-month diff observations)
- Cleaned Daily Master: `india_electricity_master.xlsx` (N=3,250 daily observations after continuous calendar reindexing)
- National Hourly Load: `hourlyLoadDataIndia.xlsx` (2019–2024, N=46,728 hours)

---

## 1. Executive Findings: Lead/Lag Dynamics & Statistical Reality

### Finding 1: Monthly Contemporaneous Alignment vs. Daily Flexibility
- **Monthly Cross-Correlation (Prewhitened YoY Log Changes):**
  - **Lag 0:** Correlation r = +0.7941 (statistically significant against 95% band ±0.192).
  - **Lags -6 to -1 & +1 to +6:** All non-zero lags exhibit |r| < 0.15 and fail the economic relevance threshold.
  - **Result:** **Supply tracks demand contemporaneously at the monthly scale with no multi-month inventory lag.**
- **Daily Cross-Correlation (AR(14) Prewhitened Day-over-Day Log Diffs):**
  - **Lag 0:** Correlation r = +0.1855 (statistically significant against asymptotic 95% band ±0.0345).
  - **Removal of Weekly Seasonal Artefacts:** After reindexing to a continuous daily calendar and fitting an AR(14) filter to fully remove 7-day and 14-day weekly seasonality, **only Lag 0 crosses the 95% threshold**. All non-zero daily lags fall below the band (between -0.029 and +0.024).
  - **Daily Fit Reality:** Daily lag-0 correlation is modest (r = 0.186, R² ≈ 3.4%), proving that **at the daily operational scale, generation dispatch has substantial flexibility rather than a rigid 1-to-1 lock.**

### Finding 2: Direction of Association (Granger Causality & Multiple-Testing Correction)
- **Raw vs. Adjusted Significance:**
  - In raw Granger F-tests, Demand → Generation showed marginal association at Lag 3 and Lag 4.
  - **Holm-Bonferroni Correction:** Applying `statsmodels.stats.multitest.multipletests(method="holm")` across all 8 tests (4 lags × 2 directions), **none of the p-values survive adjusted significance (p_adj >= 0.068)**.
  - **Methodological Caveat:** Because year-on-year 12-month differences have overlapping windows and induced moving-average autocorrelation, standard Granger F-test asymptotic distributions are indicative rather than definitive.

---

## 2. Fuel Response: Annual Accounting vs. Short-Run Dispatch

### A. Annual Energy Growth Allocation (12-Month Differences, Δ12, HAC Newey-West maxlags=12)
Because total gross generation ≈ demand / 0.974, and non-fossil sources added limited annual firm energy over this window, coal served as the residual balancing fuel:
- **Coal & Lignite:** Marginal Beta = 1.008 ± 0.067 [95% CI: 0.941, 1.075], p < 0.0001.
- **Renewables:** Marginal Beta = 0.080 ± 0.045 [95% CI: 0.036, 0.125], p = 0.0004.
- *Note on Pre-COVID Testing:* Because disaggregated fuel reporting began in Dec 2018, 12-month differencing yields only 1 observation prior to Jan 2020. Hence, subperiod OLS cannot be estimated on pre-COVID data; during the post-2020 recovery period (2021–2023, N=33), Coal β was 1.047 ± 0.165.

### B. Short-Run Operational Dispatch Response (Month-over-Month Differences, Δ1, HAC maxlags=3)
In response to monthly demand deviations:
- **Coal & Lignite:** Marginal Beta = 0.711 [95% CI: 0.564, 0.858], p < 0.0001 (71.1% of monthly swings).
- **Hydro:** Marginal Beta = 0.205 [95% CI: 0.094, 0.315], p = 0.0003 (20.5% of monthly swings).
- **Renewables:** Marginal Beta = 0.092 [95% CI: 0.031, 0.152], p = 0.0029.
- **Conclusion:** On a monthly operational basis, coal accounts for ~71% of demand swings, with hydro providing ~21% of flexible peaking support.

---

## 3. Definitional Wedge: Energy Met ÷ Generation

- **Observed Structural Break:** Prior to May 2017, the ratio of met demand to generation in the raw POSOCO master sheet is identically 1.000 across multiple years. This reflects a definitional break between reporting formats (the early format recorded met demand without independent gross generation SCADA metering). Consequently, historical generation data prior to 2018 is not directly comparable with the modern separate generation series.
- **Transition Year (2018):** Mean ratio was 0.937 (a 6.3% wedge) as new source telemetry was being unified.
- **Stable Clean Era (2019–2022 Full Years):**
  - **Median Ratio:** 0.9759 (~97.6%)
  - **Mean Ratio:** 0.9707 (~97.1%)
  - **Annual Range:** Mean ratios ranged between 0.957 (2022) and 0.977 (2020), indicating a genuine physical loss and auxiliary wedge of **1.6% to 7.9%**.
  - **Partial Year (2023):** Only Jan–Mar are reported (mean = 0.918).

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
  - **FY2024-25:** Peaked at **10:00** on 2024-04-15 (219.4 GW) [Solar Hours] — *Incomplete (April only; ends April 30, 2024; misses NLDC official record ~250 GW on May 30, 2024)*

---

## 5. Honest Physical Limitations

> **Crucial Data Caveat:**  
> The hourly dataset contains **system load/demand only**. It does **not** contain hourly generation by fuel type.  
> 1. We can empirically demonstrate *when* demand peaks across the day and season.  
> 2. We can demonstrate that monthly supply tracks demand with zero lag, while daily dispatch exhibits operational flexibility.  
> 3. **However, we cannot observe sub-hourly or hour-by-hour ramping responses of specific power plants.** No hourly generation split is invented. Fuel roles (must-run, baseload, peaking, swing) are industry operational assumptions based on CEA merit-order dispatch rules and technology characteristics, rather than purely data-derived labels.
