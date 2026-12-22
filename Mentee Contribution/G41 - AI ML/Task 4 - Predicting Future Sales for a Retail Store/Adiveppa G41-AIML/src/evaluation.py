"""Independent model evaluation, prediction interval analysis, and forecast visualizations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

try:
    from src.data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
    from src.model_validation import calculate_mae, calculate_mape, calculate_rmse
except ModuleNotFoundError:
    from data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
    from model_validation import calculate_mae, calculate_mape, calculate_rmse

DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_VIZ_DIR = Path("visualizations")
MODEL_NAMES = (
    "Naive Forecasting",
    "Moving Average",
    "ARIMA",
    "Holt-Winters",
    "SARIMA",
)

MODEL_NOTES: Dict[str, Dict[str, str]] = {
    "Naive Forecasting": {
        "Strengths": "Zero-parameter baseline; fast, transparent, and sets a minimum benchmark.",
        "Weaknesses": "Flat forecast ignores both the +31.6% upward trend and strong 12-month seasonality.",
    },
    "Moving Average": {
        "Strengths": "Smooths short-term month-to-month noise using recent training observations.",
        "Weaknesses": "Recursive 3-month average converges to a flat level and misses seasonal peaks and drops.",
    },
    "ARIMA": {
        "Strengths": "Captures short-lag autocorrelation and mean-reverting dynamics in non-seasonal series.",
        "Weaknesses": "Without seasonal terms (P,D,Q,12), it fails to anticipate the recurring summer peak and December drop.",
    },
    "Holt-Winters": {
        "Strengths": "Explicitly models trend and multiplicative seasonality; achieved lowest internal CV RMSE (21,295.85).",
        "Weaknesses": "Additive damped trend slightly under-predicted late-2017 seasonal levels relative to SARIMA.",
    },
    "SARIMA": {
        "Strengths": "Models both trend (d=1) and annual seasonality (D=1, s=12); lowest test MAE, RMSE, and MAPE with 95% CIs.",
        "Weaknesses": "Sensitive to small sample size (n=54) after seasonal differencing; higher CV RMSE than Holt-Winters on earlier folds.",
    },
}


@dataclass(frozen=True)
class IntervalAnalysisSummary:
    """Summary metrics for SARIMA 95% prediction interval diagnostics."""

    n_test: int
    n_covered: int
    empirical_coverage_pct: float
    all_bounds_ordered: bool
    mean_width: float
    min_width: float
    max_width: float


def _configure_plot_style() -> None:
    """Apply consistent readable styling across evaluation figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.dpi": 150,
        }
    )


def _sales_formatter(x: float, _pos: int) -> str:
    """Format sales values cleanly as K or M."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def load_phase4_outputs(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load saved Phase 4 predictions, comparison CSV, and parameter report without retraining."""
    out_root = Path(output_dir)
    pred_path = out_root / "test_predictions.csv"
    comp_path = out_root / "model_comparison.csv"
    params_path = out_root / "model_parameters.txt"

    for p in (pred_path, comp_path, params_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Phase 4 output file not found: '{p}'.")

    pred_df = pd.read_csv(pred_path, parse_dates=["date"]).sort_values("date").set_index("date")
    comp_df = pd.read_csv(comp_path)
    params_text = params_path.read_text(encoding="utf-8")
    return pred_df, comp_df, params_text


def parse_cv_rmse_from_parameters(params_text: str) -> Dict[str, Optional[float]]:
    """Extract training-only CV validation RMSE and configurations from model_parameters.txt."""
    cv_scores: Dict[str, Optional[float]] = {name: None for name in MODEL_NAMES}
    current_model: Optional[str] = None
    for line in params_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            candidate = stripped[1:-1]
            current_model = candidate if candidate in cv_scores else None
        elif current_model and stripped.startswith("Training CV RMSE:"):
            cv_scores[current_model] = float(stripped.split(":", 1)[1].strip().replace(",", ""))
        elif current_model and stripped.startswith("Configuration:"):
            match = re.search(r"CV RMSE=([\d,]+\.\d+)", stripped)
            if match:
                cv_scores[current_model] = float(match.group(1).replace(",", ""))
    return cv_scores


def verify_metrics_against_predictions(
    pred_df: pd.DataFrame,
    saved_comp_df: pd.DataFrame,
    tolerance: float = 0.02,
) -> pd.DataFrame:
    """Independently recalculate MAE, RMSE, and MAPE from test_predictions.csv and verify match."""
    if "actual" not in pred_df.columns:
        raise ValueError("Column 'actual' missing from test_predictions.csv.")
    if len(pred_df) != 6:
        raise ValueError(f"Expected exactly 6 test rows, found {len(pred_df)}.")
    if not pred_df.index.is_monotonic_increasing:
        raise ValueError("Test predictions are not sorted chronologically.")

    actual = pred_df["actual"].astype(float).values
    if not np.all(np.isfinite(actual)):
        raise ValueError("Actual test values contain NaN or infinity.")
    all_nonzero = bool(np.all(actual != 0))

    recomputed_rows: List[Dict[str, float | str]] = []
    for model_name in MODEL_NAMES:
        if model_name not in pred_df.columns:
            raise ValueError(f"Model column '{model_name}' missing from test_predictions.csv.")
        preds = pred_df[model_name].astype(float).values
        if len(preds) != 6 or not np.all(np.isfinite(preds)):
            raise ValueError(f"Model '{model_name}' predictions invalid or incomplete.")

        mae = round(calculate_mae(actual, preds), 2)
        rmse = round(calculate_rmse(actual, preds), 2)
        mape = round(calculate_mape(actual, preds), 2) if all_nonzero else float("nan")
        recomputed_rows.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape,
            }
        )

    recomputed_df = pd.DataFrame(recomputed_rows)

    # Verify exact consistency with Phase 4 model_comparison.csv.
    merged = recomputed_df.merge(saved_comp_df, on="Model", suffixes=("_calc", "_saved"))
    if len(merged) != len(MODEL_NAMES):
        raise ValueError("Model names in model_comparison.csv do not match expected 5 models.")

    for _, row in merged.iterrows():
        for metric in ("MAE", "RMSE", "MAPE (%)"):
            diff = abs(float(row[f"{metric}_calc"]) - float(row[f"{metric}_saved"]))
            if diff > tolerance:
                raise ValueError(
                    f"Metric mismatch for {row['Model']} {metric}: "
                    f"calculated={row[f'{metric}_calc']} vs saved={row[f'{metric}_saved']}"
                )

    return recomputed_df


def build_detailed_evaluation_table(
    recomputed_df: pd.DataFrame,
    cv_scores: Dict[str, Optional[float]],
) -> pd.DataFrame:
    """Combine test metrics, training CV RMSE, rank, strengths, and weaknesses."""
    detailed = recomputed_df.copy()
    detailed["Training_CV_RMSE"] = detailed["Model"].map(cv_scores)
    detailed["Test_RMSE_Rank"] = detailed["RMSE"].rank(method="min").astype(int)
    detailed["Strengths"] = detailed["Model"].map(lambda m: MODEL_NOTES[m]["Strengths"])
    detailed["Weaknesses"] = detailed["Model"].map(lambda m: MODEL_NOTES[m]["Weaknesses"])
    return detailed


def analyze_sarima_prediction_intervals(
    pred_df: pd.DataFrame,
) -> tuple[pd.DataFrame, IntervalAnalysisSummary]:
    """Validate SARIMA 95% prediction intervals, widths, and empirical test coverage."""
    required = ("actual", "SARIMA", "SARIMA_lower_95", "SARIMA_upper_95")
    for col in required:
        if col not in pred_df.columns:
            raise ValueError(f"Missing column '{col}' for prediction interval analysis.")

    pi_df = pred_df[list(required)].copy()
    pi_df["bounds_ordered"] = pi_df["SARIMA_lower_95"] < pi_df["SARIMA_upper_95"]
    pi_df["interval_width"] = pi_df["SARIMA_upper_95"] - pi_df["SARIMA_lower_95"]
    pi_df["forecast_error"] = pi_df["actual"] - pi_df["SARIMA"]
    pi_df["abs_error"] = pi_df["forecast_error"].abs()
    pi_df["within_95_ci"] = (
        (pi_df["actual"] >= pi_df["SARIMA_lower_95"])
        & (pi_df["actual"] <= pi_df["SARIMA_upper_95"])
    )

    if not bool(pi_df["bounds_ordered"].all()):
        raise ValueError("Found SARIMA prediction interval with lower bound >= upper bound.")

    n_test = len(pi_df)
    n_covered = int(pi_df["within_95_ci"].sum())
    summary = IntervalAnalysisSummary(
        n_test=n_test,
        n_covered=n_covered,
        empirical_coverage_pct=(n_covered / n_test) * 100.0,
        all_bounds_ordered=bool(pi_df["bounds_ordered"].all()),
        mean_width=float(pi_df["interval_width"].mean()),
        min_width=float(pi_df["interval_width"].min()),
        max_width=float(pi_df["interval_width"].max()),
    )
    return pi_df, summary


def _plot_single_model_vs_actual(
    history_tail: pd.Series,
    pred_df: pd.DataFrame,
    model_name: str,
    model_color: str,
    rmse_val: float,
    output_path: Path,
) -> Path:
    """Plot recent training history plus actual vs a single model's test forecast."""
    _configure_plot_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.plot(
        history_tail.index,
        history_tail.values,
        color="#555555",
        linewidth=1.8,
        marker="o",
        markersize=3.5,
        label="Recent Training Sales (Jul 2016 – Jun 2017)",
    )
    ax.plot(
        pred_df.index,
        pred_df["actual"].values,
        color="#1f77b4",
        linewidth=2.3,
        marker="o",
        markersize=5.5,
        label="Actual Test Sales (Jul – Dec 2017)",
    )
    ax.plot(
        pred_df.index,
        pred_df[model_name].values,
        color=model_color,
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=5.5,
        label=f"{model_name} Forecast (RMSE = {rmse_val:,.2f})",
    )

    test_start = pred_df.index.min()
    test_end = pred_df.index.max()
    ax.axvspan(test_start, test_end, color="#ffeaa7", alpha=0.25, label="Test Period (Jul – Dec 2017)")
    ax.axvline(test_start, color="#444444", linestyle=":", linewidth=1.3)

    ax.set_title(f"Actual vs {model_name} Forecast (Test Period: Jul–Dec 2017)")
    ax.set_xlabel("Date (Month Start)")
    ax.set_ylabel("Total Monthly Sales (Units)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="lower left")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_combined_models(
    history_tail: pd.Series,
    pred_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot actual test sales against all five models on a single figure."""
    _configure_plot_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = {
        "Naive Forecasting": ("#7f8c8d", ":", "v"),
        "Moving Average": ("#9b59b6", "-.", "^"),
        "ARIMA": ("#e67e22", "--", "D"),
        "Holt-Winters": ("#2ca02c", "-.", "P"),
        "SARIMA": ("#d62728", "--", "s"),
    }

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.plot(
        history_tail.index,
        history_tail.values,
        color="#555555",
        linewidth=1.7,
        label="Recent Training History",
    )
    ax.plot(
        pred_df.index,
        pred_df["actual"].values,
        color="#1f77b4",
        linewidth=2.8,
        marker="o",
        markersize=6.5,
        zorder=5,
        label="Actual Test Sales",
    )

    for model_name in MODEL_NAMES:
        color, ls, marker = styles[model_name]
        ax.plot(
            pred_df.index,
            pred_df[model_name].values,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            marker=marker,
            markersize=5,
            label=model_name,
        )

    ax.axvspan(pred_df.index.min(), pred_df.index.max(), color="#ffeaa7", alpha=0.22, label="Test Period (Jul – Dec 2017)")
    ax.axvline(pred_df.index.min(), color="#333333", linestyle=":", linewidth=1.2)
    ax.set_title("Actual vs All Five Forecasting Models (Test Period: Jul–Dec 2017)")
    ax.set_xlabel("Date (Month Start)")
    ax.set_ylabel("Total Monthly Sales (Units)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="lower left", ncol=2)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_metric_bar(
    comp_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    is_pct: bool,
    output_path: Path,
) -> Path:
    """Create a clean horizontal or vertical bar chart comparing models on a single metric."""
    _configure_plot_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = comp_df.sort_values(metric_col, ascending=True)
    best_model = ordered.iloc[0]["Model"]
    colors = ["#2ca02c" if m == best_model else "#4c72b0" for m in ordered["Model"]]

    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    bars = ax.bar(ordered["Model"], ordered[metric_col], color=colors, edgecolor="white", width=0.55)
    for bar, val in zip(bars, ordered[metric_col]):
        label = f"{val:.2f}%" if is_pct else f"{val:,.2f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.02,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title(title)
    ax.set_xlabel("Forecasting Model")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ordered[metric_col].max() * 1.16)
    if not is_pct:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_sarima_prediction_intervals(
    history_tail: pd.Series,
    pred_df: pd.DataFrame,
    pi_summary: IntervalAnalysisSummary,
    output_path: Path,
) -> Path:
    """Plot SARIMA point forecast and 95% prediction interval against actual observations."""
    _configure_plot_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    ax.plot(
        history_tail.index,
        history_tail.values,
        color="#555555",
        linewidth=1.8,
        marker="o",
        markersize=3.5,
        label="Recent Training Sales (Jul 2016 – Jun 2017)",
    )
    ax.plot(
        pred_df.index,
        pred_df["actual"].values,
        color="#1f77b4",
        linewidth=2.5,
        marker="o",
        markersize=6.0,
        zorder=5,
        label="Actual Test Sales",
    )
    ax.plot(
        pred_df.index,
        pred_df["SARIMA"].values,
        color="#d62728",
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=5.5,
        zorder=4,
        label="SARIMA Point Forecast",
    )
    ax.fill_between(
        pred_df.index,
        pred_df["SARIMA_lower_95"].values,
        pred_df["SARIMA_upper_95"].values,
        color="#d62728",
        alpha=0.18,
        label=f"95% Prediction Interval ({pi_summary.n_covered}/{pi_summary.n_test} actuals inside)",
    )

    ax.axvline(pred_df.index.min(), color="#333333", linestyle=":", linewidth=1.2)
    ax.set_title("SARIMA Forecast with 95% Prediction Intervals (Test Period: Jul–Dec 2017)")
    ax.set_xlabel("Date (Month Start)")
    ax.set_ylabel("Total Monthly Sales (Units)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="lower left")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_evaluation_plots(
    monthly_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    pi_summary: IntervalAnalysisSummary,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
) -> List[Path]:
    """Generate and save all ten Phase 5 evaluation visualizations."""
    viz_root = Path(viz_dir)
    history_tail = monthly_df["sales"].iloc[42:54]  # Jul 2016 - Jun 2017 training context
    rmse_by_model = dict(zip(comp_df["Model"], comp_df["RMSE"]))

    single_specs = [
        ("Naive Forecasting", "#7f8c8d", "08_actual_vs_naive.png"),
        ("Moving Average", "#9b59b6", "09_actual_vs_moving_average.png"),
        ("ARIMA", "#e67e22", "10_actual_vs_arima.png"),
        ("Holt-Winters", "#2ca02c", "11_actual_vs_holt_winters.png"),
        ("SARIMA", "#d62728", "12_actual_vs_sarima.png"),
    ]

    saved: List[Path] = []
    for model_name, color, fname in single_specs:
        saved.append(
            _plot_single_model_vs_actual(
                history_tail,
                pred_df,
                model_name,
                color,
                rmse_by_model[model_name],
                viz_root / fname,
            )
        )

    saved.append(_plot_combined_models(history_tail, pred_df, viz_root / "13_actual_vs_all_models.png"))
    saved.append(
        _plot_metric_bar(
            comp_df,
            "RMSE",
            "Model Comparison: Root Mean Squared Error (RMSE)",
            "RMSE (Sales Units)",
            False,
            viz_root / "14_model_rmse_comparison.png",
        )
    )
    saved.append(
        _plot_metric_bar(
            comp_df,
            "MAE",
            "Model Comparison: Mean Absolute Error (MAE)",
            "MAE (Sales Units)",
            False,
            viz_root / "15_model_mae_comparison.png",
        )
    )
    saved.append(
        _plot_metric_bar(
            comp_df,
            "MAPE (%)",
            "Model Comparison: Mean Absolute Percentage Error (MAPE %)",
            "MAPE (%)",
            True,
            viz_root / "16_model_mape_comparison.png",
        )
    )
    saved.append(
        _plot_sarima_prediction_intervals(
            history_tail,
            pred_df,
            pi_summary,
            viz_root / "17_sarima_prediction_intervals.png",
        )
    )
    return saved


def build_evaluation_summary_text(
    detailed_df: pd.DataFrame,
    pi_df: pd.DataFrame,
    pi_summary: IntervalAnalysisSummary,
) -> str:
    """Build statistical interpretation, PI analysis, and assignment Q&A report."""
    best_row = detailed_df.loc[detailed_df["RMSE"].idxmin()]
    hw_row = detailed_df.loc[detailed_df["Model"] == "Holt-Winters"].iloc[0]
    cv_rows = detailed_df[detailed_df["Training_CV_RMSE"].notna()]
    cv_winner = cv_rows.loc[cv_rows["Training_CV_RMSE"].idxmin()]

    lines = [
        "=== Model Evaluation Summary ===",
        "All metrics independently verified against outputs/test_predictions.csv (Jul-Dec 2017, n=6).",
        "",
        detailed_df[["Model", "MAE", "RMSE", "MAPE (%)", "Training_CV_RMSE", "Test_RMSE_Rank"]].to_string(index=False),
        "",
        f"Best Model by Test RMSE: {best_row['Model']} (RMSE={best_row['RMSE']:,.2f}, MAE={best_row['MAE']:,.2f}, MAPE={best_row['MAPE (%)']:.2f}%)",
        "",
        "=== Statistical Interpretation ===",
        f"1. Why SARIMA performed best on the test period: SARIMA(2,1,0)(0,1,0,12) combines first-order "
        f"differencing (d=1) for upward trend drift with 12-month seasonal differencing (D=1) to preserve "
        f"the peak-to-trough pattern (Jul peak to Dec drop), yielding RMSE={best_row['RMSE']:,.2f} and MAPE={best_row['MAPE (%)']:.2f}%.",
        f"2. Internal Validation vs. Final Test Results: {cv_winner['Model']} was selected as primary by training-only "
        f"expanding CV (lowest mean CV RMSE={cv_winner['Training_CV_RMSE']:,.2f}). SARIMA had the lowest test "
        f"RMSE ({best_row['RMSE']:,.2f}) while Holt-Winters had test RMSE={hw_row['RMSE']:,.2f}.",
        "   The test period was examined earlier in project development and is not claimed as a completely "
        "untouched independent holdout; a new unseen dataset or future period is required for strictly independent assessment.",
        "3. Why Naive and Moving Average struggled: Both produce flat or rapidly flattening trajectories from "
        "June 2017 (1,064,624) and cannot anticipate the July surge (1,171,393) or the sharp December decline (695,170).",
        "4. Why non-seasonal ARIMA(2,0,2) underperformed: Without a 12-month seasonal mechanism, ARIMA decays "
        "smoothly toward its unconditional mean (~778,800) and misses monthly seasonal turning points.",
        "5. Sample-size limitation: Because the test period has only 6 observations (Jul-Dec 2017), a small-sample "
        "ranking difference between two strong seasonal models (SARIMA and Holt-Winters) should be interpreted cautiously.",
        "",
        "=== SARIMA 95% Prediction Interval Analysis ===",
        f"Bounds ordered (lower < upper): {pi_summary.all_bounds_ordered}",
        f"Empirical test coverage: {pi_summary.n_covered}/{pi_summary.n_test} ({pi_summary.empirical_coverage_pct:.1f}%)",
        f"Interval width (min / mean / max): {pi_summary.min_width:,.2f} / {pi_summary.mean_width:,.2f} / {pi_summary.max_width:,.2f}",
        "Interpretation note: A 95% prediction interval quantifies forecast uncertainty under the fitted SARIMA "
        "model's assumptions (Gaussian white-noise innovations and fixed structure). Observing 6/6 test actuals "
        "inside the intervals on a 6-month holdout does NOT guarantee 95% future empirical coverage.",
        "",
        pi_df.round(2).to_string(),
        "",
        "=== Seven Assignment Questions (Grounded in Project Findings) ===",
        "Q1. What makes time series data different from traditional datasets?",
        "  Time series observations are sequentially ordered in time and exhibit temporal dependence "
        "(autocorrelation, trend, and seasonality). Unlike i.i.d. tabular rows, past values directly influence future values.",
        "Q2. Does the dataset exhibit seasonality or an increasing trend?",
        "  Yes, both. Annual sales increased each year from 7.94M (2013) to 10.73M (2017), and multiplicative "
        "decomposition shows strong 12-month seasonality peaking in July (factor 1.3002) and dipping in Jan-Feb (~0.722) and Dec (0.7394).",
        "Q3. Is the time series stationary? How was this determined?",
        "  No, the raw training series is non-stationary. While constant-only ADF gave p=0.0017 due to 11 autoregressive lags, "
        "trend-aware ADF ('ct') yielded ADF=-2.4602 (p=0.3481 >= 0.05) and d=1 alone gave p=0.6197. Combining first-order "
        "and seasonal differencing (d=1, D=1, s=12) achieved strong stationarity (ADF=-5.9196, p<0.0001).",
        "Q4. Why should time series data not be randomly shuffled?",
        "  Random shuffling destroys chronological ordering, autocorrelation structure, and seasonal continuity, and leaks "
        "future observations into training—producing artificially optimistic evaluation scores.",
        "Q5. Which forecasting model performed best, and why?",
        f"  The primary model is {cv_winner['Model']}, selected only by training-only CV RMSE "
        f"({cv_winner['Training_CV_RMSE']:,.2f}). SARIMA(2,1,0)(0,1,0,12) had the lowest observed 6-month test RMSE "
        f"(RMSE={best_row['RMSE']:,.2f}, MAE={best_row['MAE']:,.2f}, MAPE={best_row['MAPE (%)']:.2f}%); test RMSE did not select or tune the primary model.",
        "Q6. Can a model perform well on historical data but poorly on future data?",
        "  Yes. Overfitting historical noise, failing to capture structural seasonality (as seen with ARIMA(2,0,2)), or "
        "regime shifts between past and future periods can cause strong in-sample fit but poor out-of-sample generalization.",
        "Q7. How can a retail store use these predictions to make business decisions?",
        "  Stores can align inventory procurement ahead of the May-August summer surge, scale seasonal staffing up for peak "
        "summer demand and down during Jan-Feb/Dec troughs, and use 95% prediction interval bounds for safety-stock planning.",
    ]
    return "\n".join(lines)


def run_evaluation(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, IntervalAnalysisSummary, List[Path]]:
    """Execute independent Phase 5 evaluation without retraining any model."""
    monthly_df = load_monthly_data(monthly_path)
    pred_df, saved_comp_df, params_text = load_phase4_outputs(output_dir)

    recomputed_df = verify_metrics_against_predictions(pred_df, saved_comp_df)
    cv_scores = parse_cv_rmse_from_parameters(params_text)
    detailed_df = build_detailed_evaluation_table(recomputed_df, cv_scores)
    pi_df, pi_summary = analyze_sarima_prediction_intervals(pred_df)

    out_root = Path(output_dir)
    detailed_df.to_csv(out_root / "detailed_model_evaluation.csv", index=False)
    pi_df.to_csv(out_root / "prediction_interval_analysis.csv", index=True, index_label="date")

    summary_text = build_evaluation_summary_text(detailed_df, pi_df, pi_summary)
    (out_root / "evaluation_summary.txt").write_text(summary_text, encoding="utf-8")

    saved_plots = generate_all_evaluation_plots(
        monthly_df, pred_df, recomputed_df, pi_summary, viz_dir=viz_dir
    )
    return detailed_df, pi_df, pi_summary, saved_plots


def main(
    monthly_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    viz_dir: Optional[str] = None,
) -> None:
    """CLI entry point for Phase 5 evaluation."""
    detailed_df, pi_df, pi_summary, saved_plots = run_evaluation(
        monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        viz_dir=viz_dir or DEFAULT_VIZ_DIR,
    )
    print("=== Verified Model Evaluation Table ===")
    print(detailed_df[["Model", "MAE", "RMSE", "MAPE (%)", "Training_CV_RMSE", "Test_RMSE_Rank"]].to_string(index=False))
    print("\n=== SARIMA 95% Prediction Interval Analysis ===")
    print(pi_df.round(2).to_string())
    print(
        f"\nCoverage: {pi_summary.n_covered}/{pi_summary.n_test} ({pi_summary.empirical_coverage_pct:.1f}%) | "
        f"Mean Width: {pi_summary.mean_width:,.2f}"
    )
    print("\nSaved evaluation visualizations:")
    for path in saved_plots:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
