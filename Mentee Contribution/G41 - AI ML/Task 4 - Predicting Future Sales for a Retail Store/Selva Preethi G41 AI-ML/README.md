# Time Series Analysis & Forecasting: Predicting Future Sales for a Retail Store

## 1. Problem Statement
A retail store wants to predict its future sales to improve inventory management, staffing and business planning. It has historical monthly sales but struggles to understand seasonal patterns, fluctuations and future demand.

This project analyses the historical sales, identifies trend and seasonality, builds and compares forecasting models, and predicts sales for the next six months.

## 2. Dataset
- **Name:** Perrin Freres monthly champagne sales
- **Period:** Jan 1964 - Sep 1972 (**105 monthly observations**)
- **Source:** https://www.kaggle.com/datasets/selvalakshmir/perrin-freres-monthly-champagne-sales
- **Files:** `sales.csv` (raw data), `clean_monthly_sales.csv` (after preprocessing)
- **Columns:** `Date` (month), `Sales`
- **Summary:** mean about 4,761; minimum 1,413; maximum 13,916.

## 3. Project Files
| File | Description |
|---|---|
| `Time_Series_Analysis_Forecasting.ipynb` | Executed notebook (code, outputs, plots) |
| `sales.csv` / `clean_monthly_sales.csv` | Raw and cleaned datasets |
| `model_comparison.csv` | Model performance comparison table |
| `future_6_month_forecast.csv` | Forecast for the next 6 months |
| `README.md` | This file |

**Tools:** Python, Pandas, NumPy, Matplotlib, Statsmodels, Scikit-learn (Google Colab).

## 4. Methodology

1. **Preprocessing:** the raw file had a blank row and a footer text row. These were removed, dates were converted to datetime, duplicates were checked (none), the data was sorted chronologically, a monthly frequency (`MS`) was set, and missing values were checked (none were left to fill).
2. **Exploratory analysis:** plotted historical sales, 3-month and 12-month rolling averages, and average sales by calendar month. Outliers were checked with the IQR rule.
3. **Decomposition:** multiplicative decomposition with a seasonal period of 12 (trend, seasonality, residual).
4. **Stationarity:** Augmented Dickey-Fuller (ADF) test, then differencing.
5. **Train/test split (chronological, no shuffling):**
   - Train: Jan 1964 - Mar 1972 (99 months)
   - Test: Apr 1972 - Sep 1972 (last 6 months)
6. **Models (trained on the training data only):**
   - **Naive:** repeats the last training value.
   - **Moving Average:** window chosen on a validation block *inside* the training data (window = 12).
   - **ARIMA:** differencing order from the ADF test on training data; (p, q) chosen by AIC, giving ARIMA(3,1,3).
   - **Holt-Winters:** trend and seasonality type chosen by AIC, giving additive trend with multiplicative seasonality.
   - **SARIMA (bonus):** chosen by AIC, giving SARIMA(1,1,2)(1,1,1,12), with 95% prediction intervals.
7. **Evaluation:** MAE, RMSE and MAPE on the same 6 test months, all forecasts made from the same cutoff. The best model was selected mainly by RMSE.
8. **Future forecast:** the selected model was refit on **all** the data and used to forecast the next 6 months.

## 5. Results

### Stationarity (ADF test)
| Series | ADF p-value | Result |
|---|---|---|
| Original series | 0.3639 | Non-stationary |
| Training series | 0.5270 | Non-stationary |
| First difference (training) | 0.0000 | Stationary |
| Seasonal difference (lag 12) | 0.0000 | Stationary |

Differencing order **d = 1** was used for ARIMA and SARIMA.

### Model comparison (test period: Apr - Sep 1972)
| Model | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| Naive Forecasting | 955.00 | 1435.57 | 45.28 |
| Moving Average | 1396.56 | 1960.15 | 65.56 |
| ARIMA | 1519.57 | 1988.28 | 66.57 |
| **Holt-Winters** | **290.38** | **362.72** | **11.81** |
| SARIMA (bonus) | 322.93 | 386.97 | 12.06 |

**Best model: Holt-Winters** (lowest RMSE, MAE and MAPE). SARIMA is very close, so the difference between the two is small. With only 6 test months it should not be treated as a clear win.

### Forecast for the next 6 months (Holt-Winters, refit on all data)
| Month | Forecast sales |
|---|---|
| Oct 1972 | 7,042 |
| Nov 1972 | 10,417 |
| Dec 1972 | 13,100 |
| Jan 1973 | 4,397 |
| Feb 1973 | 3,963 |
| Mar 1973 | 4,709 |


## 6. Key Findings
- **Strong seasonality:** sales peak every **November and December**. The IQR rule flags only Nov/Dec months, because the holiday peaks are much higher than the rest of the year. They are real seasonal peaks, not errors, so they were kept.
- **Peaks grew, then levelled off:** December sales rose from 9,254 (1966) to 13,916 (1969), then stayed around 12,700-13,100 in 1970-71.
- **Not stationary:** the original series failed the ADF test (p = 0.36) and became stationary after differencing.
- **Seasonal models win:** Holt-Winters and SARIMA, which model seasonality, are far more accurate (MAPE about 12%) than Naive, Moving Average and non-seasonal ARIMA (MAPE 45-67%). Flat or non-seasonal models cannot follow a strongly seasonal series.
- **Interpretation of SARIMA's prediction interval:** the 95% interval is the range in which a future month's sales is expected to fall 95% of the time, if the model is right. It includes both model uncertainty and normal month-to-month randomness.

## 7. Answers to the Questions
1. **How is time series data different?** Observations are ordered in time and depend on previous values, so order matters and rows are not independent.
2. **Seasonality or trend?** Yes, there is strong yearly seasonality (Nov/Dec peaks) and a general upward movement in peak levels until about 1969.
3. **Stationary?** No. The ADF p-value on the original series was 0.36 (above 0.05). After first differencing it was 0.0000, so d = 1.
4. **Why not shuffle?** Shuffling destroys the time order and lets the model train on future data (data leakage), which gives unrealistically good results.
5. **Best model?** Holt-Winters (RMSE 362.72, MAPE 11.81%) because it models both trend and seasonality. SARIMA was close behind.
6. **Good on history but poor on the future?** Yes. A model can overfit past noise or miss a change after the training period. Here, ARIMA(3,1,3) had the best AIC in its search but did poorly on the test months.
7. **Business use?** See the recommendations below.

## 8. Business Recommendations
1. **Build stock before the holiday season.** The forecast rises from 7,042 (Oct) to 13,100 (Dec). Order and stock ahead of October and November.
2. **Plan staffing around the peak.** Add temporary staff for Nov-Dec.
3. **Cut orders after the holidays.** Sales fall to about 4,000-4,700 in Jan-Mar, so avoid carrying peak-level stock into the new year.
4. **Keep a safety buffer in peak months.** Errors are likely to be larger when sales are high, so do not plan peak-month stock to the exact forecast.
5. **Track actual vs forecast every month** and re-run the forecast with new data.

## 9. Limitations
- **Short test set:** only 6 test months, all in the low season (Apr - Sep), so the models were not tested on the peak months (Nov - Dec). Rankings could change with a different test period.
- **Close scores:** Holt-Winters (RMSE 363) and SARIMA (RMSE 387) are too close to call a definite winner.
- **Convergence warnings:** ARIMA(3,1,3), Holt-Winters and SARIMA printed optimisation convergence warnings, so their parameter estimates may not be fully reliable.
- **Model selection used the test period:** as required by the assignment, the final model was chosen by test RMSE, so its score is slightly optimistic.
- **Only past sales are used:** no prices, promotions, holidays or economic factors were included.
- **Assumes the past pattern continues:** a change in demand or market would make the forecast less accurate. Accuracy also drops for months further ahead.

## 10. How to Run
1. Open the notebook in Google Colab (or Jupyter).
2. Upload `sales.csv` when asked. (In Jupyter, replace the `google.colab` upload cell with `pd.read_csv("sales.csv")`.)
3. Run all cells. Required libraries: `pandas numpy matplotlib statsmodels scikit-learn`.

