# Assignment: Time Series Analysis & Forecasting

## Predicting Future Sales for a Retail Store

**Difficulty:** Beginner to Intermediate  
**Tools:** Python, Pandas, NumPy, Matplotlib, Statsmodels, Scikit-learn  
**Platform:** Google Colab / Jupyter Notebook  
**Total marks:** 100 + 10 bonus

## 1. Problem Statement

A retail store wants to predict its future sales to improve inventory management, staffing, and business planning. The company has historical monthly sales data but struggles to understand seasonal patterns, sales fluctuations, and future demand.

Your task is to analyze historical sales data, identify patterns, build forecasting models, evaluate their performance, and predict sales for the next six months.

## 2. Dataset

Use a retail sales time series dataset from Kaggle or another publicly available source containing at least 36 months of historical data. Prefer 48 or more months to support seasonal model training and evaluation. Include the dataset source link in your notebook or README.

Expected dataset structure:

| Date | Sales |
| --- | ---: |
| 2022-01 | 45000 |
| 2022-02 | 42000 |
| 2022-03 | 48000 |
| 2022-04 | 51000 |
| 2022-05 | 49000 |

*The values above are illustrative, not the actual dataset.*

## 3. Tasks to Complete

| Task | Requirements | Marks |
| --- | --- | ---: |
| Data preprocessing | Handle missing values, duplicates, datetime conversion, monthly frequency and chronological ordering. | 10 |
| Exploratory data analysis | Visualize historical sales and identify patterns, fluctuations and potential outliers. | 10 |
| Time series decomposition | Identify trend, seasonality and residual components. Use a seasonal period of 12 for monthly annual seasonality. | 15 |
| Stationarity testing | Perform the Augmented Dickey-Fuller (ADF) test and apply differencing if required for the model. | 10 |
| Data splitting | Split training and testing data chronologically without shuffling. Reserve the final six months for testing. | 5 |
| Model building | Implement Naive Forecasting, Moving Average, ARIMA and Holt-Winters. | 25 |
| Model evaluation | Compare models using MAE, RMSE and MAPE (only when all actual sales values in the evaluation period are nonzero). | 10 |
| Future forecasting | Refit the selected model on all available historical data and predict sales for the next six months. | 10 |
| Business insights | Provide meaningful observations and actionable recommendations. | 5 |
| **Total** | | **100** |

## 4. Expected Visualizations

Create the following plots with appropriate titles, axis labels and legends:

- Historical monthly sales.
- Rolling average of sales.
- Time series decomposition showing trend, seasonality and residuals.
- Actual versus predicted sales for the test period.
- Historical sales followed by the next six months of forecasted sales.

Use different colors or line styles to distinguish actual and forecasted values. Clearly label the forecast period.

## 5. Questions to Answer

1. What makes time series data different from traditional datasets?
2. Does the dataset exhibit seasonality or an increasing trend?
3. Is the time series stationary? How did you determine this?
4. Why should time series data not be randomly shuffled?
5. Which forecasting model performed best, and why?
6. Can a model perform well on historical data but poorly on future data?
7. How can the retail store use these predictions to make business decisions?

## 6. Model Evaluation Guidelines

- Train models using historical training data only.
- Do not use future observations or test data for preprocessing decisions or model tuning. If tuning is needed, use chronological validation within the training period.
- Compare all models on the same six-month test period, using forecasts made from the same cutoff date.
- Select the best model primarily using RMSE and discuss the other metrics.
- Clearly explain the limitations of your forecast.

Use the following comparison table in your notebook:

| Model | MAE | RMSE | MAPE (%) |
| --- | --- | --- | --- |
| Naive Forecasting | | | |
| Moving Average | | | |
| ARIMA | | | |
| Holt-Winters | | | |

## 7. Bonus Challenge (10 Marks)

Implement SARIMA or an LSTM-based forecasting model and compare its performance with the existing models. Include prediction intervals where supported, and explain what those intervals represent.

## 8. Submission Requirements

- Dataset (`.csv`) with its source link.
- Executed Jupyter Notebook (`.ipynb`) with explanations and comments.
- Model performance comparison table.
- Forecast visualizations.
- `README.md` containing the problem statement, methodology, findings, limitations and business recommendations.

## 9. Learning Outcomes

By completing this assignment, students will be able to:

- Understand the characteristics of time series data.
- Identify trends, seasonality and stationarity.
- Preprocess and split temporal data without data leakage.
- Build and evaluate multiple forecasting models.
- Generate future forecasts and translate predictions into business recommendations.
