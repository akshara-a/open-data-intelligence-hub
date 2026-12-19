# Task 4: Predicting Future Sales for a Retail Store

## Problem Statement
Forecast future monthly retail sales to support inventory planning, staffing, and business decisions using historical sales data, trend/seasonality analysis, and time-series models.

## Dataset
- **Source:** Kaggle – Sales Forecasting (`rohitsahoo/sales-forecasting`, `train.csv`)
- **Size:** 9,800 rows, 18 columns (0 duplicates; 11 missing values in `Postal Code`)
- **Period:** January 2015 – December 2018 (48 monthly observations, `MS` frequency)

## Methodology
1. **Preprocessing & EDA:** Parsed `Order Date` (`dayfirst=True`), cleaned `Sales`, resampled monthly, plotted rolling average and category trends (*Furniture*, *Office Supplies*, *Technology*).
2. **Decomposition & Stationarity:** Additive decomposition (`period=12`) and ADF tests (raw `p = 0.00028`, differenced `p = 3.27e-14`).
3. **Train/Test Split:** First 42 months (`2015-01` to `2018-06`) for training; last 6 months (`2018-07` to `2018-12`) for testing.
4. **Models Compared:** Naive Forecast, 3-Month Moving Average, ARIMA(1,1,1), and Additive Holt-Winters (`seasonal_periods=12`).
5. **Forecasting:** Refit Additive Holt-Winters on all 48 months to project **Jan–Jun 2019**.

## Results (Jul–Dec 2018 Test Set)
| Model | MAE | RMSE | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **Holt-Winters (Additive)** | **13,133.54** | **18,420.04** | **15.81** |
| Naive Forecast | 31,636.57 | 37,862.67 | 35.63 |
| ARIMA (1,1,1) | 31,769.88 | 38,018.13 | 35.76 |
| Moving Average (3M) | 36,185.88 | 42,565.87 | 40.99 |

## 6-Month Forecast (Jan–Jun 2019)
- **Jan 2019:** 46,758.52 | **Feb 2019:** 38,816.56 | **Mar 2019:** 74,107.80
- **Apr 2019:** 59,549.51 | **May 2019:** 64,771.20 | **Jun 2019:** 63,371.55
- **H1 2019 Total:** **347,375.14**

## Business Insights & Recommendations
- **Peak & Trough:** Strong lifts in **Sep (+27,676.28)**, **Nov (+33,224.11)**, and **Dec (+34,826.61)**; slumps in **Jan (-18,307.34)** and **Feb (-27,368.40)**.
- **Actions:** Pre-stock and add staff before Sep/Nov/Dec, reduce ad spend & safety stock in Jan–Feb, run Feb promos before the Mar rebound, and test **SARIMA** / category-level models next.
