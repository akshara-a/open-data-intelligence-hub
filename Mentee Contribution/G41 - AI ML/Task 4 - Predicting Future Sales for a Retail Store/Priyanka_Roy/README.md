# Task 4 - Predicting Future Sales

**Student:** Priyanka Roy | **Batch:** G41 AI/ML | **Task:** Task 4

## Objective
Built a monthly retail sales time series forecasting pipeline covering data cleaning, rolling averages, ADF stationarity testing, chronological train/test splitting, baseline and statistical forecasting models, and six-month sales projections. On the 6-month test split (`2023-07` to `2023-12`), **Naive Forecasting** performed best with the lowest RMSE (`5,795.31`), MAE (`4,849.38`), and MAPE (`3.12%`).

## How to run
1. Install the packages in `requirements.txt` (if included) (`pandas`, `numpy`, `matplotlib`, `statsmodels`, `scikit-learn`).
2. Open `solution.ipynb` and run all cells from top to bottom.
3. Dataset: `retail_sales.csv` (1,825 daily/transactional records from `1/1/2023` to `12/31/2023`, aggregated to 12 monthly points from `2023-01` to `2023-12`; Kaggle retail sales dataset—update the Kaggle source link here with the exact dataset page you attached).

## Results
* **Best Model:** Naive Forecasting achieved the lowest test error (`MAE = 4,849.38`, `RMSE = 5,795.31`, `MAPE = 3.12%`), outperforming Moving Average (`RMSE = 8,556.56`), `ARIMA(0, 0, 1)` (`RMSE = 11,148.66`), Holt-Winters (`RMSE = 22,442.53`), and SARIMA (`RMSE = 153,658.08`).
* **Key Finding:** The monthly series had an ADF statistic of `-2.1859` (`p = 0.2114`), indicating non-stationarity at the 5% level, and simple level persistence beat more complex parametric fits on a short 6-month training window (`2023-01` to `2023-06`).

## Limitations
* The dataset covers only **12 months** (`2023-01` to `2023-12`) rather than the assignment's preferred 36–48+ months, leaving only 6 training months and preventing full annual (`period=12`) seasonal decomposition or multi-year seasonal training.
* The raw CSV contains missing values (`Sales`, `Quantity`, `Region`, `Category`), zero-value rows, and string null placeholders (`"NaN?"`, `"Null"`, `"Nan"`) that required cleaning and monthly interpolation before modeling.
