# Demand vs. Supply Response: Empirical Findings & Lead/Lag Dynamics

**Project:** TSAF India Electricity Forecasting  
**Analysis Date:** November 2024  
**Datasets Analyzed:** 
- Monthly Features: `india_electricity_features.xlsx` (2013–2023, $N=105$ YoY observations)
- Cleaned Daily Master: `india_electricity_master.xlsx` ($N=3,386$ daily observations)
- National Hourly Load: `hourlyLoadDataIndia.xlsx` (2019–2024, $N=46,728$ hours)

---

## 1. Executive Findings: Lead/Lag Dynamics & Time Gap

### Finding 1: Supply Tracks Demand Contemporaneously with Zero Measurable Lag
- **Monthly Cross-Correlation (Prewhitened YoY Log Changes):**
  - **Lag 0:** Correlation $r = +0.7941$ ($p < 0.001$, highly statistically significant against the 95% threshold of $\pm0.192$).
  - **Lags -6 to -1 & +1 to +6:** All non-zero lags exhibit $|r| < 0.15$ and fail the 95% confidence threshold (ranging between $-0.108$ and $+0.146$).
  - **Result:** **Supply tracks demand with no measurable monthly lead or lag.** In an interconnected synchronous AC grid without multi-day storage, generation dispatch is physically constrained to match instantaneous load plus grid losses.
- **Daily Cross-Correlation (Prewhitened Day-over-Day Log Diffs):**
  - **Lag 0:** Correlation $r = +0.1861$ ($p < 0.001$, statistically significant against $\pm0.0337$).
  - **Lags -7 to -1 & +1 to +7:** All non-zero daily lags fall below the $|r| \ge 0.15$ relevance bound (between $-0.040$ and $+0.078$).
  - **Result:** **Zero daily inventory lag.** Daily power scheduling under the Indian Grid Code (Day-Ahead & Real-Time Market) successfully closes the generation-demand loop within the operating day.

### Finding 2: Direction of Predictive Association (Granger Causality)
- **Demand Granger-causes Generation at Lags 3–4:**
  - Lag 1: $F = 0.79, p = 0.3773$ (ns)
  - Lag 2: $F = 3.04, p = 0.0523$ (marginal)
  - Lag 3: $F = 3.56, p = 0.0171$ (statistically significant)
  - Lag 4: $F = 3.64, p = 0.0085$ (statistically significant)
- **Generation does NOT Granger-cause Demand:**
  - At all lags (1 to 4), $p$-values range from $0.055$ to $0.219$ (no statistical significance).
- **Physical Interpretation:** Demand is an exogenous process driven by weather shocks, macroeconomic activity, and irrigation cycles; past demand history systematically improves the forecast of future generation dispatch, whereas past generation dispatch does not determine future consumer demand.

---

## 2. When Demand Increases, Which Production Ramps?

Evaluating the marginal response ($eta = rac{\Delta 	ext{Source}}{\Delta 	ext{Demand}}$) across fuel sources:

| Generation Source | YoY Correlation ($r$) | Marginal Beta ($eta$) | % of Incremental Demand | Operational Role in Indian Grid |
|---|---|---|---|---|
| **Thermal (Coal & Lignite)** | **+0.924** | **1.029** | **102.9%** | **Primary Swing Dispatcher.** Absorbs almost 100% of demand surges. |
| **Renewables (Solar & Wind)** | +0.247 | 0.079 | 7.9% | **Must-Run Non-Dispatchable.** Dispatches based on weather/insolation, not demand pull. |
| **Hydro** | -0.139 | -0.025 | -2.5% | **Energy-Constrained.** Limited by seasonal monsoon reservoir levels; cannot ramp during dry summer heatwaves. |
| **Nuclear** | -0.396 | -0.021 | -2.1% | **Inflexible Baseload.** Operates near 100% constant capacity factor. |

> **Key Takeaway:** Coal thermal plants remain the true operational buffer of India's grid. When demand spikes unexpectedly, coal generation ramps by **102.9% of the incremental demand**, compensating for non-dispatchable renewable fluctuations and hydro head limits.

---

## 3. Definitional Wedge: Energy Met ÷ Generation

- **Physical Law:** In power systems, $	ext{Energy Met} = 	ext{Generation} 	imes (1 - 	ext{T&D Losses} - 	ext{Auxiliary Consumption})$.
- **Empirical Ratio Statistics (2019–2022):**
  - **Overall Median:** `0.9774` (~97.7%)
  - **Overall Mean:** `0.9731` (~97.3%)
  - **Historical Drift:** Stood at `0.979` in 2019 and tightened to `0.962` by 2022, reflecting shifting auxiliary usage in coal plants under cycling duties and interstate transmission flow patterns.

---

## 4. Peak Shortage Collapse: Transition to Capacity Adequacy

| Historical Period | Average Daily Peak Shortage | Maximum Historical Shortage | Grid Adequacy Characterization |
|---|---|---|---|
| **2013–2015** | **5,000–5,700 MW** | **12,251 MW** (2013-07-02) | **Chronic Baseload Deficit Era.** Load shedding common. |
| **2016–2019** | **800–1,500 MW** | 4,200 MW | **Rapid Capacity Expansion.** Transition period. |
| **2021–2023** | **346–520 MW** | 1,800 MW | **Near-Zero Energy Deficit.** Shortages occur only during non-solar evening peak hours. |

---

## 5. Intra-Day Peak Timing & Load Curves (Hourly Dataset)

- **Share of Daily Peaks:**
  - **Solar Hours (09:00 - 17:00):** **61.0%** of all calendar days reach peak demand during daylight hours, driven by daytime industrial loads and summer air conditioning.
  - **Evening Peak (18:00 - 22:00):** **34.4%** of days peak in the evening, driven by residential lighting and appliances.
  - **Night (23:00 - 08:00):** **4.6%**.
- **Fiscal Year Peak Timings:**
  - **FY2018-19:** Peaked at **19:00** on 2019-03-29 (166.3 GW) [Evening]
  - **FY2019-20:** Peaked at **15:00** on 2019-05-30 (182.4 GW) [Solar Hours]
  - **FY2020-21:** Peaked at **10:00** on 2021-01-30 (189.1 GW) [Solar Hours]
  - **FY2021-22:** Peaked at **12:00** on 2021-07-07 (199.7 GW) [Solar Hours]
  - **FY2022-23:** Peaked at **15:00** on 2022-06-10 (209.9 GW) [Solar Hours]
  - **FY2023-24:** Peaked at **12:00** on 2023-09-01 (237.4 GW) [Solar Hours]
  - **FY2024-25:** Peaked at **10:00** on 2024-04-15 (219.4 GW) [Solar Hours]

---

## 6. Critical Methodological Limitation (For Defense & Judges)

> **Important Data Caveat:**  
> The available hourly dataset (`hourlyLoadDataIndia.xlsx`) contains **system load/demand only**. It does **not** contain hourly generation disaggregated by plant or fuel type. Therefore:
> 1. We can empirically demonstrate *when* demand peaks across the day and by season.
> 2. We can demonstrate that monthly and daily supply tracks demand with *zero measurable lag*.
> 3. **However, we cannot observe sub-hourly or hour-by-hour ramping responses of specific power plants.** Any claim of intra-hour supply flexibility would be speculative without POSOCO 5-minute SCADA telemetry.
