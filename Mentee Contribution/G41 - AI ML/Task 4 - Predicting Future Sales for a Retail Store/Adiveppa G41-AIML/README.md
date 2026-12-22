# Retail Sales Time Series Analysis & Forecasting

## 1. Project Overview

This project presents a complete, reproducible end-to-end time series analysis and forecasting pipeline for multi-year retail sales data. Using five years of historical store-item daily sales aggregated to a monthly total series (2013–2017), the project explores long-term trend and annual seasonality, tests for stationarity, trains and validates five distinct forecasting models without data leakage, evaluates performance on a chronological six-month test period, and generates a six-month forward forecast (January–June 2018) with model-supported uncertainty intervals and actionable retail recommendations.

---

## 2. Problem Statement

Retail businesses face recurring demand swings across seasons alongside long-term revenue growth. Underestimating peak months causes stockouts and lost sales, while overestimating off-peak months inflates holding costs and markdowns. The objective is to analyze historical demand patterns and build an accurate, leakage-free monthly sales forecasting workflow that supports inventory planning, staffing, purchasing, and budgeting for the next six months.

---

## 3. Project Objectives

1. Validate, clean, and aggregate daily store-item sales (`train.csv`) into a continuous Month-Start (`MS`) monthly series (`monthly_sales.csv`).
2. Conduct Exploratory Data Analysis (EDA) to uncover historical growth, rolling averages, seasonal patterns, and potential outliers.
3. Decompose the training series into trend, seasonal, and residual components (`period = 12`).
4. Evaluate stationarity via the Augmented Dickey-Fuller (ADF) test and inspect differencing requirements without peeking at test data.
5. Implement and compare five forecasting models (`Naive Forecasting`, `Moving Average`, `ARIMA`, `Holt-Winters`, and `SARIMA`) on an identical chronological split (`54` train / `6` test months).
6. Refit the training-CV-selected primary model (**Holt-Winters**) on all `60` historical observations to forecast sales for **January–June 2018** with bootstrap uncertainty intervals (and report SARIMA's 95% prediction intervals on the comparative test diagnostic).
7. Translate empirical findings into grounded retail business recommendations.

---

## 4. Dataset Description

- **Dataset Name**: Store Item Demand Forecasting Challenge (`train.csv`)
- **Columns**: `date` (YYYY-MM-DD), `store` (store ID `1–10`), `item` (item ID `1–50`), `sales` (daily unit sales)
- **Granularity**: Daily records aggregated across all `10` stores and `50` items into monthly total sales (`MS` frequency).

---

## 5. Dataset Source Link

- Kaggle Competition Data: <https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data>

---

## 6. Dataset Statistics

### Raw Daily Dataset (`dataset/train.csv`)
- **Shape**: `913,000` rows × `4` columns
- **Stores / Items**: `10` stores × `50` items (`1,826` unique daily dates)
- **Date Range**: `2013-01-01` to `2017-12-31` (5 full years)
- **Missing Values / Duplicates**: `0` missing values; `0` exact or `(date, store, item)` duplicates
- **Total Historical Sales**: `47,704,512` units

### Aggregated Monthly Dataset (`dataset/monthly_sales.csv`)
- **Observations**: `60` monthly records (`2013-01-01` to `2017-12-01`, `MS` frequency, `0` missing months)
- **Mean / Median / Std Dev**: `795,075.20` / `799,018.00` / `172,901.78` units
- **Minimum / Maximum**: `454,904` (`Jan 2013`) / `1,171,393` (`Jul 2017`)
- **Annual Totals & YoY Growth**:
  - `2013`: `7,941,243`
  - `2014`: `9,135,482` (`+15.04%`)
  - `2015`: `9,536,887` (`+4.39%`)
  - `2016`: `10,357,160` (`+8.60%`)
  - `2017`: `10,733,740` (`+3.64%`)

---

## 7. Technologies and Libraries Used

- **Python** `3.10.11`
- **Data Processing**: `pandas`, `numpy`, `scipy`
- **Visualization**: `matplotlib`
- **Statistical Modeling & Evaluation**: `statsmodels`, `scikit-learn`
- **Notebooks**: `jupyter`, `ipykernel`, `nbformat`, `nbconvert`

---

## 8. Project Folder Structure

```text
Retail-Sales-Forecasting/
│
├── dataset/
│   ├── train.csv                      # Original daily Kaggle dataset (untouched)
│   └── monthly_sales.csv              # Aggregated 60-month MS-frequency series
│
├── notebooks/
│   └── Retail_Sales_Forecasting.ipynb # Complete executed end-to-end notebook
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py          # Data validation, cleaning & MS aggregation
│   ├── exploratory_analysis.py        # EDA statistics & 5 Matplotlib charts
│   ├── decomposition.py               # Additive vs multiplicative seasonal decomposition
│   ├── stationarity.py                # ADF tests & differencing diagnostics
│   ├── model_validation.py            # Chronological split, expanding CV & metrics
│   ├── forecasting_models.py          # 5 models + full-history future forecasting
│   └── evaluation.py                  # Independent evaluation, PI checks & 10 charts
│
├── visualizations/                    # 19 saved PNG figures (01 through 18 + 06b)
│
├── outputs/
│   ├── test_predictions.csv           # 6-month test predictions & SARIMA 95% bounds
│   ├── model_comparison.csv           # MAE, RMSE, MAPE (%) across all 5 models
│   ├── model_parameters.txt           # Split details, CV folds & Statsmodels summaries
│   ├── detailed_model_evaluation.csv  # Test metrics, CV RMSE, rank, strengths/weaknesses
│   ├── prediction_interval_analysis.csv
│   ├── evaluation_summary.txt
│   ├── future_forecast.csv            # Jan–Jun 2018 forecasts & 95% intervals
│   ├── future_forecast_summary.txt
│   └── forecast_summary.txt
│
├── dashboard.py                       # Interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## 9. Data Preprocessing

Implemented in `src/data_preprocessing.py`:
1. Validates schema (`date`, `store`, `item`, `sales`) and parses `date` to `datetime64[ns]`.
2. Checks missing values (`0` found) and exact / key duplicates (`0` found).
3. Sorts records chronologically and sums daily sales across all stores and items by calendar month.
4. Reindexes over the full monthly range to verify `0` missing months and assigns a `Month-Start (MS)` `DatetimeIndex`.
5. Saves `dataset/monthly_sales.csv` (`60` observations, total sum `47,704,512`).

---

## 10. Exploratory Data Analysis

Implemented in `src/exploratory_analysis.py`:
- **Upward Trend & Consistent Growth**: Total annual sales rose every consecutive year from `7.94M` (2013) to `10.73M` (2017).
- **Strong Annual Seasonality**: Across 2013–2017, average monthly sales peak in **July (`1,038,479`)** and reach their lowest levels in **January (`550,630`)** and **February**.
- **Outlier Check**: Global IQR fences (`271,223` to `1,312,508`) detected **0 outliers** (`Q1 = 661,705.00`, `Q3 = 922,026.25`, `IQR = 260,321.25`). Fluctuations reflect structured growth and seasonality rather than anomalies.

![Historical Monthly Sales](visualizations/01_historical_monthly_sales.png)

![Rolling Averages](visualizations/02_rolling_averages.png)

---

## 11. Time Series Decomposition

Implemented in `src/decomposition.py` strictly on the **54-month training period** (`Jan 2013 – Jun 2017`, `period = 12`):
- **Additive vs. Multiplicative**: Multiplicative decomposition achieved a reconstruction RMSE of **`8,588.61`** units versus **`13,613.01`** for additive (`36.9%` lower), confirming that seasonal amplitude scales proportionally with the upward trend.
- **Trend Component**: Centered 12-month trend rises monotonically from `664,732` to `875,006` (**+31.63%**).
- **Seasonal Indices**: Peak in **July (`1.3002`)**, strong spring/summer demand (`May 1.1666`, `Jun 1.1873`, `Aug 1.1454`), and sharp winter troughs in **February (`0.7220`)**, **January (`0.7226`)**, and **December (`0.7394`)**.

![Seasonal Decomposition](visualizations/06_seasonal_decomposition.png)

---

## 12. Stationarity Testing (ADF)

Implemented in `src/stationarity.py` strictly on the **54-month training period**:

| Series Stage | Regression | ADF Statistic | p-value | Lags | Obs | 5% Critical Value | Conclusion |
|---|---|---:|---:|---:|---:|---:|---|
| Original (`d=0, D=0`) | `'c'` (constant) | `-3.9512` | `0.0017` | `11` | `42` | `-2.9333` | Rejects unit root only via 11 seasonal lags |
| Original (`d=0, D=0`) | `'ct'` (const + trend) | `-2.4602` | `0.3481` | `11` | `42` | `-3.5208` | **Non-Stationary** (trend unit root present) |
| First Diff (`d=1, D=0`) | `'c'` | `-1.3205` | `0.6197` | `11` | `41` | `-2.9351` | **Non-Stationary** (annual cycle remains) |
| Seasonal Diff (`d=0, D=1, s=12`) | `'c'` | `-2.9440` | `0.0405` | `5` | `36` | `-2.9460` | Borderline stationary |
| **Combined Diff (`d=1, D=1, s=12`)** | `'c'` | **`-5.9196`** | **`0.0000`** | `0` | `40` | `-2.9371` | **Strongly Stationary** (`p < 0.0001`) |

Stationarity is essential for ARIMA/SARIMA because parameter estimation assumes constant mean, variance, and time-invariant autocovariance after differencing.

![Stationarity Diagnostics](visualizations/07_stationarity_differencing.png)

---

## 13. Chronological Train-Test Splitting

Implemented in `src/model_validation.py` with **zero random shuffling** and **zero test leakage**:
- **Training Set**: First `54` months (`2013-01-01` to `2017-06-01`)
- **Testing Set**: Final `6` months (`2017-07-01` to `2017-12-01`)
- **Internal Training-Only Validation**: Three expanding-window folds within the 54-month training set (`36->6`, `42->6`, `48->6`, covering `Jan 2016 – Jun 2017`) were used to tune `ARIMA`, `Holt-Winters`, and `SARIMA` hyperparameters without touching test data.

---

## 14. Forecasting Models

Implemented in `src/forecasting_models.py`:
1. **Naive Forecasting**: Repeats the final training month (`Jun 2017`: `1,064,624`) across all 6 test months.
2. **Moving Average**: **Recursive** 3-month moving average using only training data and its own prior forecasts (never test actuals).
3. **ARIMA**: Non-seasonal `ARIMA(2, 0, 2)` selected via training-only expanding CV (`CV RMSE = 151,137.75`).
4. **Holt-Winters**: `ExponentialSmoothing(trend="add", damped_trend=True, seasonal="mul", seasonal_periods=12)` selected via training-only expanding CV (`CV RMSE = 21,295.85`).
5. **SARIMA (Bonus)**: `SARIMAX(2, 1, 0)x(0, 1, 0, 12)` selected via training-only expanding CV (`CV RMSE = 30,285.40`), matching Phase 3's `(d=1, D=1, s=12)` stationarity finding and providing 95% prediction intervals via `get_forecast().conf_int()`.

---

## 15. Model Evaluation Metrics

All models were evaluated on the exact same six-month test window (`Jul–Dec 2017`) using:
- **MAE** (Mean Absolute Error): $\frac{1}{n}\sum |y_t - \hat{y}_t|$
- **RMSE** (Root Mean Squared Error): $\sqrt{\frac{1}{n}\sum (y_t - \hat{y}_t)^2}$ — primary ranking metric because it penalizes large errors more heavily
- **MAPE** (Mean Absolute Percentage Error): $\frac{100}{n}\sum \left|\frac{y_t - \hat{y}_t}{y_t}\right|$ — computed only after verifying all actual test observations are nonzero

---

## 16. Model Performance Comparison

Results independently verified by `src/evaluation.py` against `outputs/test_predictions.csv` and saved in `outputs/model_comparison.csv`:

| Model | MAE | RMSE | MAPE (%) | Training CV RMSE | Test Rank |
|---|---:|---:|---:|---:|---:|
| **SARIMA** | **`7,573.64`** | **`8,661.49`** | **`0.85`** | `30,285.40` | **1** |
| **Holt-Winters** | `14,978.79` | `16,260.18` | `1.72` | **`21,295.85`** | **2** |
| **ARIMA** | `156,727.30` | `170,958.33` | `16.74` | `151,137.75` | **3** |
| **Moving Average** | `139,448.79` | `171,553.64` | `16.51` | `191,044.76` | **4** |
| **Naive Forecasting** | `158,842.67` | `189,129.08` | `18.98` | `236,692.20` | **5** |

**Model-Selection Transparency Note**: Training-only validation and test-set evaluation serve two distinct purposes:
- **Training-only chronological cross-validation** guides hyperparameter tuning and primary model selection strictly within the 54-month training window without touching test observations. Using expanding CV RMSE across three folds (`2016-01..2016-06`, `2016-07..2016-12`, `2017-01..2017-06`), **`Holt-Winters`** was selected as the primary forecasting model (`21,295.85`), followed by `SARIMA` (`30,285.40`), `ARIMA` (`151,137.75`), `Moving Average` (`191,044.76`), and `Naive Forecasting` (`236,692.20`).
- **Six-month test-set evaluation** (`Jul–Dec 2017`) provides a fixed out-of-sample comparative benchmark across all five models. On this test window, **`SARIMA(2,1,0)(0,1,0,12)`** (bonus model) achieved the lowest observed test RMSE (`8,661.49`, `MAE = 7,573.64`, `MAPE = 0.85%`), compared with `Holt-Winters` (`RMSE = 16,260.18`). Test-set performance was not used to alter the CV-based selection of Holt-Winters as the final future forecasting model.

**Retrospective Holdout Limitation**: The test period was examined during an earlier stage of project development, before this model-selection methodology was revised. Although the final implementation does not use test RMSE to select or tune Holt-Winters, the Jul-Dec 2017 test data should **not** be described as a completely untouched independent holdout. These metrics are retained only as comparative evaluation. A new, previously unseen dataset or future observation period is required for a strictly independent assessment.

![Actual vs All Five Models](visualizations/13_actual_vs_all_models.png)

![Model RMSE Comparison](visualizations/14_model_rmse_comparison.png)

---

## 17. SARIMA Prediction Interval Analysis

Across the six-month test window (`outputs/prediction_interval_analysis.csv`):
- **Ordering Validated**: `lower_95 < upper_95` holds for every month.
- **Empirical Test Coverage**: **`6 / 6` (`100.0%`)** of actual test observations fell within the 95% intervals.
- **Interval Width**: Expanded from **`70,100.66`** (`Jul 2017`) to **`169,856.95`** (`Dec 2017`), mean width **`126,125.10`**.
- **Statistical Caveat**: A 95% prediction interval quantifies uncertainty conditional on fitted SARIMA assumptions; `6/6` coverage on a small 6-month holdout does not guarantee 95% future coverage.

![SARIMA Prediction Intervals](visualizations/17_sarima_prediction_intervals.png)

---

## 18. Future Six-Month Forecast (January–June 2018)

The CV-selected **Holt-Winters** configuration was refitted on **all `60` monthly observations** (`Jan 2013 – Dec 2017`) to forecast **January–June 2018** (`outputs/future_forecast.csv`). The interval values below are bootstrap simulations from the refitted Holt-Winters model, not statistics from SARIMA.

| Date | Predicted Sales | 95% Lower Bound | 95% Upper Bound | Interval Width |
|---|---:|---:|---:|---:|
| `2018-01-01` | `668,188.23` | `646,185.95` | `681,035.77` | `34,849.82` |
| `2018-02-01` | `671,900.39` | `649,395.78` | `691,549.44` | `42,153.67` |
| `2018-03-01` | `883,246.64` | `852,840.48` | `910,010.89` | `57,170.41` |
| `2018-04-01` | `994,195.10` | `961,551.59` | `1,024,881.89` | `63,330.30` |
| `2018-05-01` | `1,096,490.92` | `1,059,793.81` | `1,128,305.23` | `68,511.42` |
| `2018-06-01` | `1,127,402.53` | `1,088,921.78` | `1,164,332.74` | `75,410.96` |
| **Total (H1 2018)** | **`5,441,423.81`** | — | — | — |

Compared to actual H1 2017 sales (`5,085,514` units), the projected H1 2018 growth is **`+7.00%`** (`+6.9985%`).

![Future Six-Month Forecast](visualizations/18_future_six_month_forecast.png)

---

## 19. Business Insights and Recommendations

- **Seasonal Demand Cycle**: CV-selected Holt-Winters forecasts the annual low in **January (`668,188`)** and **February (`671,900`)**, rebounds ~31% in **March (`883,247`)**, and climbs to **June (`1,127,403`)** ahead of the historical July peak.
- **Inventory & Purchasing**: Keep Jan–Feb stock lean after December's drop; initiate supplier purchase-order ramp-ups in February to arrive ahead of the March surge; pre-build safety inventory in April–June.
- **Workforce Planning**: Operate with baseline permanent staff during Jan–Feb; schedule seasonal hiring and expanded shift coverage starting in March through July.
- **Budget & Cash Flow**: Align working capital, marketing spend, and logistics capacity with the `+69%` seasonal expansion from January to June rather than flat monthly budgets.
- **Safety Stock Sizing**: Use the Holt-Winters bootstrap interval widths (`34,850` to `75,411` units) only as model-conditional simulation bounds and retain additional managerial safety stock for small-sample uncertainty.

---

## 20. Assignment Questions and Answers

1. **What makes time series data different from traditional datasets?**  
   Time series observations are sequentially ordered in time and exhibit temporal dependence (trend, seasonality, and autocorrelation), meaning rows are not independent and identically distributed.
2. **Does the dataset exhibit seasonality or an increasing trend?**  
   Yes, both. Annual sales climbed from `7.94M` (2013) to `10.73M` (2017), and multiplicative decomposition shows strong 12-month seasonality peaking in July (`1.3002`) and dipping in Jan–Feb (`~0.722`) and Dec (`0.7394`).
3. **Is the time series stationary? How was this determined?**  
   No, the raw training series is non-stationary. Trend-aware ADF (`regression='ct'`) gave `ADF = -2.4602` (`p = 0.3481 >= 0.05`) and `d=1` alone gave `p = 0.6197`. Combining first-order and seasonal differencing (`d=1, D=1, s=12`) achieved stationarity (`ADF = -5.9196, p < 0.0001`).
4. **Why should time series data not be randomly shuffled?**  
   Shuffling breaks chronological order and seasonal structure and leaks future observations into training, producing invalid and overly optimistic accuracy estimates.
5. **Which forecasting model was selected and which performed best on the test?**  
   `Holt-Winters` was selected as the primary model because it had the lowest training-only chronological CV RMSE (`21,295.85`). `SARIMA(2,1,0)(0,1,0,12)` was the test-period comparison winner (RMSE `8,661.49`, MAPE `0.85%`) and its difference from Holt-Winters is explained by different historical windows and small-sample variability. These test results were seen earlier and are not a strictly untouched holdout.
6. **Can a model perform well on historical data but poorly on future data?**  
   Yes. Overfitting historical noise, omitting structural components like seasonality (as seen in non-seasonal `ARIMA(2,0,2)`), or experiencing future regime shifts can cause poor out-of-sample generalization.
7. **How can a retail store use these predictions to make business decisions?**  
   By scheduling purchasing and inventory build-ups ahead of the March–July ramp, flexing seasonal labor up in spring/summer and down in Jan–Feb, aligning budgets with seasonal volume, and setting safety stocks using model uncertainty intervals (Holt-Winters bootstrap bounds for the 2018 forecast and SARIMA 95% prediction intervals for the 2017 diagnostic benchmark).

---

## 21. Limitations

- **Small Test Sample (`n = 6`)**: Six test months (`Jul–Dec 2017`) provide limited statistical power for ranking closely competing seasonal models (`SARIMA` vs. `Holt-Winters`) or validating long-run interval coverage.
- **Validation/Test Winner Difference**: Holt-Winters led all models on training-only expanding CV, while SARIMA led the final test comparison. The primary Holt-Winters forecast was not changed to match test performance.
- **Retrospective Holdout Limitation**: The Jul-Dec 2017 test period was examined during earlier project development before the selection methodology was revised. It is therefore not claimed as a completely untouched independent holdout; a new unseen dataset or future period is required for a strictly independent assessment.
- **Aggregate Horizon & Exogenous Factors**: Forecasts aggregate all 10 stores and 50 items into monthly totals and do not incorporate promotions, price changes, holidays, or macroeconomic shifts.

---

## 22. Installation Instructions (Windows PowerShell)

```powershell
# 1. Navigate to the project root
cd "C:\Users\ADIVEPPA D MAMADAPUR\Downloads\Retail-Sales-Forecasting"

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install required dependencies
python -m pip install -r requirements.txt
```

### Launch the dashboard

From the project root, start the single-page Streamlit dashboard:

```powershell
streamlit run dashboard.py
```

The dashboard reads the existing monthly sales and saved forecast/evaluation CSV files. It does not retrain models or overwrite project results.

---

## 23. How to Run the Project (Windows PowerShell)

Run the modular pipeline sequentially from the project root:

```powershell
# Phase 2: Preprocess daily train.csv into dataset/monthly_sales.csv
python src/data_preprocessing.py

# Phase 3: Exploratory analysis, decomposition, and ADF stationarity testing
python src/exploratory_analysis.py
python src/decomposition.py
python src/stationarity.py

# Phase 4: Chronological split, training CV tuning, and 5-model test evaluation
python src/forecasting_models.py

# Phase 5: Independent metric verification, PI analysis, and evaluation charts
python src/evaluation.py

# Phase 6: Select by training CV, refit the CV winner on all 60 months & forecast Jan–Jun 2018
python src/forecasting_models.py --future

# Phase 8: Execute the full Jupyter Notebook end-to-end
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/Retail_Sales_Forecasting.ipynb
```

---

## 24. Project Conclusion

Combining rigorous preprocessing, leakage-free chronological validation, and seasonal statistical modeling demonstrates that capturing annual seasonality (`s = 12`) alongside trend growth is critical for retail demand forecasting. The primary model was selected solely by expanding training-only CV RMSE: **Holt-Winters** (`21,295.85`) beat SARIMA (`30,285.40`) and the baselines. In the six-month test-period comparison, **SARIMA** remained the observed RMSE winner (`8,661.49`, `MAPE = 0.85%`) while Holt-Winters scored `16,260.18` RMSE. These test results were examined earlier and do not constitute a strictly independent holdout. Refitting Holt-Winters on all 60 months projects **`5,441,423.81`** total unit sales for **January–June 2018** (`+7.00%` over H1 2017), with bootstrap interval bands supported by the fitted Holt-Winters model.
