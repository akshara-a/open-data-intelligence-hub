from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_FILES = {
    "historical": PROJECT_ROOT / "dataset" / "monthly_sales.csv",
    "comparison": PROJECT_ROOT / "outputs" / "model_comparison.csv",
    "forecast": PROJECT_ROOT / "outputs" / "future_forecast.csv",
    "evaluation": PROJECT_ROOT / "outputs" / "detailed_model_evaluation.csv",
}

NAVY = "#12233F"
BLUE = "#2878B5"
TEAL = "#159A9C"
MUTED = "#63738A"
GRID = "#E8EDF3"


def load_project_data():
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in DATA_FILES.values() if not path.is_file()]
    if missing:
        st.error("Required project data file(s) are missing: " + ", ".join(missing))
        st.stop()

    return {
        name: pd.read_csv(path)
        for name, path in DATA_FILES.items()
    }


def require_columns(frame, columns, label):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        st.error(f"{label} is missing required column(s): {', '.join(missing)}.")
        st.stop()


def parse_monthly_dates(frame, column, label):
    dates = pd.to_datetime(frame[column], errors="coerce")
    if dates.isna().any():
        st.error(f"{label} contains invalid dates in the '{column}' column.")
        st.stop()
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        st.error(f"{label} dates must be unique and in chronological order.")
        st.stop()
    return dates


def validate_data(data):
    historical = data["historical"]
    comparison = data["comparison"]
    forecast = data["forecast"]
    evaluation = data["evaluation"]

    require_columns(historical, ["date", "sales"], "dataset/monthly_sales.csv")
    require_columns(comparison, ["Model", "RMSE"], "outputs/model_comparison.csv")
    require_columns(
        forecast,
        ["date", "predicted_sales", "lower_95", "upper_95"],
        "outputs/future_forecast.csv",
    )
    require_columns(
        evaluation,
        ["Model", "MAE", "RMSE", "MAPE (%)", "Training_CV_RMSE"],
        "outputs/detailed_model_evaluation.csv",
    )

    historical["date"] = parse_monthly_dates(historical, "date", "Historical sales")
    forecast["date"] = parse_monthly_dates(forecast, "date", "Future forecast")
    for frame, columns, label in [
        (historical, ["sales"], "Historical sales"),
        (comparison, ["RMSE"], "Model comparison"),
        (forecast, ["predicted_sales", "lower_95", "upper_95"], "Future forecast"),
        (evaluation, ["MAE", "RMSE", "MAPE (%)", "Training_CV_RMSE"], "Detailed model evaluation"),
    ]:
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                st.error(f"{label} contains invalid values in the '{column}' column.")
                st.stop()

    if historical.empty or forecast.empty or evaluation.empty:
        st.error("Required project data files must contain data rows.")
        st.stop()
    expected_models = {
        "Naive Forecasting",
        "Moving Average",
        "ARIMA",
        "Holt-Winters",
        "SARIMA",
    }
    if set(evaluation["Model"]) != expected_models or set(comparison["Model"]) != expected_models:
        st.error("Model comparison files must contain the five expected forecasting models.")
        st.stop()
    expected_forecast_dates = pd.date_range("2018-01-01", periods=6, freq="MS")
    if len(forecast) != 6 or not forecast["date"].reset_index(drop=True).equals(
        pd.Series(expected_forecast_dates, name="date")
    ):
        st.error("The saved future forecast must contain January–June 2018.")
        st.stop()
    if (forecast["lower_95"] > forecast["upper_95"]).any():
        st.error("Future forecast prediction intervals have lower bounds above upper bounds.")
        st.stop()

    metrics = evaluation.set_index("Model")
    chart_metrics = comparison.set_index("Model")
    if metrics.index.duplicated().any() or chart_metrics.index.duplicated().any():
        st.error("Model names must be unique in the evaluation CSV files.")
        st.stop()
    if not metrics.index.isin(chart_metrics.index).all():
        st.error("The model comparison and detailed evaluation files do not contain the same models.")
        st.stop()
    if not (metrics.loc[chart_metrics.index, "RMSE"].round(2) == chart_metrics["RMSE"].round(2)).all():
        st.error("RMSE values differ between the model comparison and detailed evaluation files.")
        st.stop()
    if metrics.loc["Holt-Winters", "Training_CV_RMSE"] != metrics["Training_CV_RMSE"].min():
        st.error("The detailed evaluation data does not support Holt-Winters as the training-CV-selected model.")
        st.stop()

    return historical, forecast, metrics, chart_metrics


def style_axis(axis):
    axis.set_facecolor("white")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(GRID)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)


def format_sales_axis(axis):
    axis.set_ylabel("Sales")
    axis.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value / 1_000_000:.1f}M")
    )


def metric_value(value):
    return f"{value:,.2f}"


st.set_page_config(
    page_title="Retail Sales Analysis & Forecasting",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #F5F8FC; color: #23344D; }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #12233F !important; }
    .dashboard-subtitle { color: #63738A; font-size: 1.05rem; margin-top: -0.5rem; }
    .section-caption { color: #63738A; font-size: 0.9rem; margin-top: -0.65rem; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid #E5EBF2; border-radius: 12px;
        padding: 1.05rem 1.15rem; min-height: 112px;
        box-shadow: 0 3px 12px rgba(18, 35, 63, 0.045);
    }
    .kpi-label { color: #63738A; font-size: 0.82rem; font-weight: 600; }
    .kpi-value { color: #12233F; font-size: 1.55rem; font-weight: 700; margin-top: 0.3rem; }
    .info-card {
        background: #FFFFFF; border: 1px solid #E5EBF2; border-radius: 12px;
        padding: 1rem 1.15rem; min-height: 88px;
    }
    .info-label { color: #63738A; font-size: 0.8rem; }
    .info-value { color: #12233F; font-size: 0.98rem; font-weight: 650; margin-top: 0.25rem; }
    .metrics-table { width: 100%; border-collapse: collapse; background: #FFFFFF; font-size: 0.84rem; }
    .metrics-table th { background: #EEF3F8; color: #12233F; font-weight: 650; text-align: left; }
    .metrics-table td, .metrics-table th { padding: 0.55rem 0.5rem; border-bottom: 1px solid #E5EBF2; }
    .metrics-table td { color: #23344D; }
    .metrics-table td:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }
    div[data-testid="stAlert"] { border-radius: 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Retail Sales Analysis & Forecasting")
st.markdown(
    '<p class="dashboard-subtitle">Historical Sales Insights | Model Performance | Six-Month Future Forecast</p>',
    unsafe_allow_html=True,
)

data = load_project_data()
historical, forecast, metrics, chart_metrics = validate_data(data)

historical = historical.sort_values("date").reset_index(drop=True)
forecast = forecast.sort_values("date").reset_index(drop=True)
first_month = historical["date"].min()
last_month = historical["date"].max()
historical_total = historical["sales"].sum()
prior_year_first_half = historical.loc[
    historical["date"].between(
        pd.Timestamp(year=forecast["date"].min().year - 1, month=1, day=1),
        pd.Timestamp(year=forecast["date"].min().year - 1, month=6, day=1),
    ),
    "sales",
].sum()
if prior_year_first_half == 0:
    st.error("Cannot calculate forecast growth because prior-year January–June sales total zero.")
    st.stop()
forecast_growth = (forecast["predicted_sales"].sum() / prior_year_first_half - 1) * 100

st.subheader("Key Performance Indicators")
kpi_columns = st.columns(4)
kpis = [
    ("Total Historical Sales", f"{historical_total:,.0f}"),
    ("Historical Period", f"{first_month.year}–{last_month.year}"),
    ("Monthly Observations", f"{len(historical)}"),
    ("Forecast Growth", f"{forecast_growth:+.2f}%"),
]
for column, (label, value) in zip(kpi_columns, kpis):
    with column:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div></div>',
            unsafe_allow_html=True,
        )
st.caption("Forecast growth compares the saved January–June 2018 forecast with January–June 2017 historical sales.")

st.divider()
st.subheader("Historical Sales Analysis")
st.markdown(
    '<p class="section-caption">Monthly sales with a 12-month rolling average to clarify long-term growth; '
    'recurring peaks and troughs show annual seasonality.</p>',
    unsafe_allow_html=True,
)
historical_chart, historical_axis = plt.subplots(figsize=(12, 4.1), constrained_layout=True)
historical_axis.plot(
    historical["date"], historical["sales"],
    color=BLUE, linewidth=1.8, label="Historical monthly sales",
)
historical_axis.plot(
    historical["date"], historical["sales"].rolling(12, min_periods=12).mean(),
    color=TEAL, linewidth=2.6, label="12-month rolling average",
)
format_sales_axis(historical_axis)
historical_axis.set_xlabel("Month")
historical_axis.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
style_axis(historical_axis)
st.pyplot(historical_chart, width="stretch")
plt.close(historical_chart)

st.divider()
st.subheader("Future Sales Forecast")
st.markdown(
    '<p class="section-caption">Holt-Winters forecast from the saved CSV; shaded band shows the saved 95% prediction interval.</p>',
    unsafe_allow_html=True,
)
forecast_chart, forecast_axis = plt.subplots(figsize=(12, 4.1), constrained_layout=True)
forecast_axis.plot(
    historical["date"], historical["sales"],
    color=BLUE, linewidth=1.8, label="Historical sales",
)
forecast_axis.plot(
    forecast["date"], forecast["predicted_sales"],
    color=TEAL, linewidth=2.5, linestyle="--", marker="o", markersize=4,
    label="Holt-Winters forecast",
)
forecast_axis.fill_between(
    forecast["date"], forecast["lower_95"], forecast["upper_95"],
    color=TEAL, alpha=0.16, label="95% prediction interval",
)
forecast_axis.axvline(
    forecast["date"].min(), color="#91A0B4", linewidth=1.2, linestyle=":",
    label="Forecast begins",
)
format_sales_axis(forecast_axis)
forecast_axis.set_xlabel("Month")
forecast_axis.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
style_axis(forecast_axis)
st.pyplot(forecast_chart, width="stretch")
plt.close(forecast_chart)

st.divider()
st.subheader("Model Performance Comparison")
st.markdown(
    '<p class="section-caption">Test-period RMSE from the saved model comparison; lower is better.</p>',
    unsafe_allow_html=True,
)
model_order = ["Naive Forecasting", "Moving Average", "ARIMA", "Holt-Winters", "SARIMA"]
available_order = [model for model in model_order if model in chart_metrics.index]
comparison_column, metrics_column = st.columns([1.25, 1])
with comparison_column:
    performance_chart, performance_axis = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    display_names = {
        "Naive Forecasting": "Naive",
        "Moving Average": "Moving Average",
        "ARIMA": "ARIMA",
        "Holt-Winters": "Holt-Winters",
        "SARIMA": "SARIMA",
    }
    bar_colors = [TEAL if model == "Holt-Winters" else BLUE for model in available_order]
    bars = performance_axis.barh(
        [display_names[model] for model in available_order],
        chart_metrics.loc[available_order, "RMSE"],
        color=bar_colors,
        height=0.62,
    )
    performance_axis.invert_yaxis()
    performance_axis.set_xlabel("Test RMSE")
    performance_axis.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value / 1_000:.0f}k")
    )
    performance_axis.bar_label(bars, labels=[f"{value:,.0f}" for value in chart_metrics.loc[available_order, "RMSE"]], padding=4, fontsize=8, color=NAVY)
    style_axis(performance_axis)
    performance_axis.grid(axis="x", color=GRID, linewidth=0.8)
    performance_axis.grid(axis="y", visible=False)
    st.pyplot(performance_chart, width="stretch")
    plt.close(performance_chart)

with metrics_column:
    st.markdown("**Test-set metrics**")
    table = metrics.loc[available_order, ["MAE", "RMSE", "MAPE (%)"]].copy()
    table.index = [display_names[model] for model in table.index]
    table_rows = "".join(
        f"<tr><td>{model}</td><td>{row['MAE']:,.2f}</td>"
        f"<td>{row['RMSE']:,.2f}</td><td>{row['MAPE (%)']:.2f}%</td></tr>"
        for model, row in table.iterrows()
    )
    st.markdown(
        '<table class="metrics-table"><thead><tr><th>Model</th><th>MAE</th>'
        f"<th>RMSE</th><th>MAPE (%)</th></tr></thead><tbody>{table_rows}</tbody></table>",
        unsafe_allow_html=True,
    )
    st.caption("Model selection used training-only chronological cross-validation—not final test performance.")

st.info(
    "Holt-Winters is the primary model, selected using training-only chronological cross-validation. "
    "SARIMA is the bonus model and achieved the lowest observed test RMSE. "
    "The primary model was not selected using final test results."
)

st.divider()
st.subheader("Business Insights")
insight_columns = st.columns(2)
insights = [
    "Historical sales demonstrate long-term growth.",
    "Sales exhibit annual seasonal fluctuations.",
    "Forecast sales increase during March–June 2018.",
    "Retailers can use forecasts to plan inventory, staffing, purchasing and budgets.",
]
for index, insight in enumerate(insights):
    with insight_columns[index % 2]:
        st.markdown(f"- {insight}")

st.divider()
st.subheader("Methodology and Limitations")
method_columns = st.columns(3)
method_items = [
    ("Dataset", "Kaggle Store Item Demand Forecasting Challenge"),
    ("Original dataset", "913,000 daily records"),
    ("Aggregated dataset", f"{len(historical)} monthly observations"),
    ("Training / test split", "54 / 6 months"),
    ("Primary model", "Holt-Winters"),
    ("Bonus model", "SARIMA"),
]
for row_start in (0, 3):
    for column, (label, value) in zip(st.columns(3), method_items[row_start : row_start + 3]):
        with column:
            st.markdown(
                f'<div class="info-card"><div class="info-label">{label}</div>'
                f'<div class="info-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

st.warning(
    "The July–December 2017 test period was examined during earlier project development. "
    "It is not a strictly untouched independent holdout; interpret the test metrics accordingly."
)
