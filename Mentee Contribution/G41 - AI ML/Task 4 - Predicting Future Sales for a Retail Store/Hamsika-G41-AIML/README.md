# Time Series Analysis & Forecasting: Predicting Future Retail Sales

## 1. Problem Statement
A retail store wants to predict its future monthly sales to improve inventory management, workforce staffing, cash-flow planning, and promotional scheduling. Historical sales data exhibits strong annual seasonality and long-term growth alongside occasional macroeconomic shocks. This project analyzes historical monthly retail sales, decomposes trend and seasonal patterns, tests for stationarity, evaluates multiple forecasting models without data leakage, and produces a 6-month sales forecast.

## 2. Dataset
- **File:** [`retail_sales.csv`](retail_sales.csv)
- **Series:** U.S. Monthly Retail Sales: Retail Trade, Not Seasonally Adjusted (`MRTSSM44000USN`, in Millions of USD)
- **Coverage:** January 1992 – October 2026 (418 monthly observations, `MS` frequency, zero missing values, zero duplicates)
- **Source Link:**
  - FRED Series Page: https://fred.stlouisfed.org/series/MRTSSM44000USN
  - Direct CSV Download: https://fred.stlouisfed.org/graph/fredgraph.csv?id=MRTSSM44000USN

## 3. Methodology
All analysis and modeling are implemented in [`retail_sales_forecasting.ipynb`](retail_sales_forecasting.ipynb):

1. **Data Preprocessing:** Standardized columns (`Date`, `Sales`), converted `Date` to `datetime`, enforced numeric types, verified zero duplicates and missing values, sorted chronologically, and set explicit `MS` (Month Start) frequency.
2. **Exploratory Data Analysis (EDA):** Computed summary statistics, plotted historical sales with structural break annotations (2008–2009 recession, Spring 2020 COVID-19 shock), and examined 6-month and 12-month rolling averages and rolling standard deviation.
3. **Time Series Decomposition:** Applied multiplicative `seasonal_decompose` with `period=12` ($Y_t = T_t \times S_t \times R_t$) because seasonal amplitude scales proportionally with overall sales volume.
4. **Stationarity Testing:** Ran the Augmented Dickey-Fuller (ADF) test:
   - Original series: ADF = `1.1039`, $p = 0.9952$ (non-stationary)
   - First difference ($d=1$): ADF = `-3.8216`, $p = 0.0027$ (stationary)
   - Seasonal + first difference ($d=1, D=1, s=12$): ADF = `-7.2803`, $p = 1.51 \times 10^{-10}$ (strongly stationary)
5. **Chronological Data Splitting:** Split strictly without shuffling — **Training:** `1992-01-01` to `2026-04-01` (412 months); **Testing:** final 6 months, `2026-05-01` to `2026-10-01`.
6. **Model Building & Tuning (No Leakage):**
   - **Naive Forecasting:** Last training observation carried forward.
   - **Moving Average:** Window $k=3$ selected via internal chronological validation on the last 6 months of `train`.
   - **ARIMA:** Order `(2, 1, 1)` selected via AIC on `train`.
   - **Holt-Winters:** Triple Exponential Smoothing (`trend="add"`, `seasonal="mul"`, `seasonal_periods=12`).
   - **SARIMA (Bonus Challenge):** `SARIMA(1,1,1)(1,1,1,12)` with 95% prediction intervals.
7. **Evaluation & Future Forecasting:** Evaluated all models on the same 6-month test set using MAE, RMSE (primary selection metric), and MAPE (%) (valid since all test actuals are strictly positive). Refitted the winning model (**Holt-Winters**) on all 418 historical months to forecast `2026-11-01` to `2027-04-01`, alongside SARIMA 95% prediction intervals.

## 4. Model Performance Comparison

| Model | MAE | RMSE | MAPE (%) |
| --- | ---: | ---: | ---: |
| **Holt-Winters** | **10,243.68** | **13,656.84** | **1.57%** |
| SARIMA(1,1,1)(1,1,1,12) [Bonus] | 13,335.07 | 14,805.38 | 2.04% |
| Naive Forecasting | 21,400.83 | 23,323.13 | 3.25% |
| ARIMA(2, 1, 1) | 45,784.58 | 46,952.01 | 6.97% |
| Moving Average (k=3) | 49,284.17 | 50,148.80 | 7.51% |

## 5. Key Findings & 6-Month Forecast
- **Seasonal Models Outperform Non-Seasonal Baselines:** Holt-Winters and SARIMA reduce RMSE by ~40%–73% compared to Naive, Moving Average, and non-seasonal ARIMA because they explicitly capture the 12-month retail cycle.
- **Best Model:** **Holt-Winters** achieved the lowest RMSE (`13,656.84`), MAE (`10,243.68`), and MAPE (`1.57%`).
- **Next 6 Months Forecast (Refitted on Full History, Millions USD):**

| Date | Holt-Winters Forecast | SARIMA Forecast | SARIMA 95% Prediction Interval |
| --- | ---: | ---: | --- |
| 2026-11-01 | 665,014.24 | 665,476.06 | [641,467.82, 689,484.30] |
| 2026-12-01 | 737,083.88 | 727,915.40 | [699,512.09, 756,318.72] |
| 2027-01-01 | 602,096.34 | 604,596.92 | [573,303.24, 635,890.59] |
| 2027-02-01 | 587,835.74 | 590,230.22 | [556,471.35, 623,989.09] |
| 2027-03-01 | 675,996.81 | 671,566.29 | [635,548.57, 707,584.00] |
| 2027-04-01 | 662,383.33 | 667,608.82 | [629,474.09, 705,743.56] |

## 6. Limitations
- **Univariate Scope:** Forecasts rely solely on historical sales and exclude external drivers (inflation, interest rates, consumer sentiment, or promotional calendars).
- **Macroeconomic Shocks:** Unanticipated structural breaks (such as the 2008 recession or 2020 COVID-19 lockdowns) cannot be predicted from past sales alone and may push actuals outside the 95% prediction intervals.
- **Horizon Uncertainty:** Prediction intervals widen with the forecast horizon; models should be retrained monthly as new actuals become available.

## 7. Business Recommendations
- **Inventory & Procurement:** Ramp up safety stock in October–November ahead of the projected **December 2026 peak (~737k)**, then taper replenishment orders in **January–February 2027 (~588k–602k)** to minimize post-holiday holding costs.
- **Workforce Staffing:** Hire and schedule temporary/seasonal staff for November–December, and align regular shift capacity with the Q1 slowdown before scaling back up for the **March 2027 spring rebound (~676k)**.
- **Promotions & Cash Flow:** Plan working capital around Q4 inventory commitments and deploy targeted Q1 retention or clearance promotions to smooth the post-holiday revenue trough.
