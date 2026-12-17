# Retail Sales Forecasting: Superstore Dataset

## Project Overview
This project uses time series analysis to study monthly retail sales, identify trends and seasonality, compare forecasting models, and predict sales for the next six months.

## Dataset
- **Dataset:** Superstore Sales
- **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting)
- **Records:** 9,800 transactions
- **Time Period:** January 2015 to December 2018
- Transaction-level data was cleaned and aggregated into 48 monthly sales observations.

## Methodology
- Data cleaning and monthly aggregation
- Exploratory Data Analysis (EDA)
- Rolling averages and time series decomposition
- Stationarity testing using the ADF test
- Chronological train-test split
- Model training, evaluation, and forecasting

## Models Used
1. Naive Forecasting
2. Moving Average
3. ARIMA
4. Holt-Winters
5. SARIMA (Bonus)

## Model Performance

Models were evaluated on the same six-month test period (July to December 2018).

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Naive Forecasting | 31,636.57 | 37,862.67 | 35.63 |
| Moving Average | 36,185.88 | 42,565.87 | 40.99 |
| ARIMA | 31,385.17 | 37,562.33 | 35.38 |
| **Holt-Winters** | **13,133.54** | **18,420.04** | **15.81** |
| SARIMA (Bonus) | 14,862.39 | 17,299.71 | 17.89 |

**Best required model:** Holt-Winters achieved the lowest RMSE among the four required models. SARIMA achieved the lowest RMSE overall and was included as a bonus model.

## Key Findings
- Highest monthly sales: **November 2018 (117,938.15)**.
- Lowest monthly sales: **February 2015 (4,519.89)**.
- The original monthly series had an ADF p-value of **0.0003**, below the 0.05 significance level.
- The analysis indicates an upward long-term trend and recurring seasonal variation.

## Six-Month Sales Forecast

The Holt-Winters model was refitted on the full dataset to forecast January to June 2019.

| Month | Forecasted Sales |
|---|---:|
| January 2019 | 46,758.52 |
| February 2019 | 38,816.56 |
| March 2019 | 74,107.80 |
| April 2019 | 59,549.51 |
| May 2019 | 64,771.20 |
| June 2019 | 63,371.55 |

*These values are model estimates, not guaranteed future sales.*

## Business Recommendations
- Use forecasts to support inventory and stock planning.
- Consider seasonal patterns when planning staffing and budgets.
- Compare actual sales with forecasts and update the model as new data becomes available.

## Limitations
The analysis uses only 48 monthly observations. External factors such as promotions, holidays, and market changes are not included, so forecasts may differ from actual sales.

## Technologies Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Statsmodels, Scikit-learn, and Google Colab.

## How to Run
Open the Jupyter Notebook in Google Colab or Jupyter Notebook and execute the cells in order.