"""Augmented Dickey-Fuller (ADF) stationarity testing and differencing diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from statsmodels.tsa.stattools import adfuller

try:
    from src.data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
except ModuleNotFoundError:
    from data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data

DEFAULT_VIZ_DIR = Path("visualizations")
DEFAULT_TRAIN_SIZE = 54
SIGNIFICANCE_LEVEL = 0.05


@dataclass(frozen=True)
class ADFTestResult:
    """Structured output of a single Augmented Dickey-Fuller test."""

    series_name: str
    regression: str
    adf_statistic: float
    p_value: float
    lags_used: int
    n_obs: int
    critical_values: Dict[str, float]
    alpha: float
    is_stationary: bool
    conclusion: str


def run_adf_test(
    series: pd.Series,
    series_name: str = "Series",
    regression: str = "c",
    alpha: float = SIGNIFICANCE_LEVEL,
    autolag: str = "AIC",
) -> ADFTestResult:
    """Execute the Augmented Dickey-Fuller test on a 1D time series.

    Args:
        series: Time series values (NaNs are dropped after validation).
        series_name: Human-readable label for reporting.
        regression: Trend specification (``'c'`` constant, ``'ct'`` constant + trend).
        alpha: Significance threshold for rejecting the unit-root null hypothesis.
        autolag: Lag selection criterion passed to ``adfuller``.

    Returns:
        ADFTestResult with test statistic, p-value, lag order, critical values, and conclusion.
    """
    clean_series = series.dropna().astype(float)
    if len(clean_series) < 12:
        raise ValueError(
            f"Series '{series_name}' has too few non-null observations ({len(clean_series)}) for ADF test."
        )

    adf_stat, p_val, used_lag, n_obs, crit_vals, _ = adfuller(
        clean_series,
        regression=regression,
        autolag=autolag,
        result_object=False,
    )
    is_stationary = bool(p_val < alpha)

    if is_stationary:
        conclusion = (
            f"Reject H0 at alpha={alpha:.2f} (p={p_val:.4f} < {alpha:.2f}). "
            "Evidence indicates STATIONARITY (no unit root under this specification)."
        )
    else:
        conclusion = (
            f"Fail to reject H0 at alpha={alpha:.2f} (p={p_val:.4f} >= {alpha:.2f}). "
            "Evidence indicates NON-STATIONARITY (unit root / trend non-stationarity present)."
        )

    return ADFTestResult(
        series_name=series_name,
        regression=regression,
        adf_statistic=float(adf_stat),
        p_value=float(p_val),
        lags_used=int(used_lag),
        n_obs=int(n_obs),
        critical_values={k: float(v) for k, v in crit_vals.items()},
        alpha=alpha,
        is_stationary=is_stationary,
        conclusion=conclusion,
    )


def analyze_stationarity_and_differencing(
    train_series: pd.Series,
    seasonal_period: int = 12,
    alpha: float = SIGNIFICANCE_LEVEL,
) -> tuple[List[ADFTestResult], Dict[str, pd.Series]]:
    """Test raw training series and examine differencing only when indicated by diagnostics.

    Both constant-only (``'c'``) and trend-aware (``'ct'``) ADF tests are evaluated on the
    raw series because a trending seasonal series can appear spuriously stationary under
    constant-only lag selection while remaining trend-non-stationary under ``'ct'``.
    Differencing stages are triggered only when either specification fails to confirm
    stationarity.
    """
    results: List[ADFTestResult] = []
    stages: Dict[str, pd.Series] = {}

    raw_label = "Original Training Series (d=0, D=0)"
    raw_c = run_adf_test(train_series, series_name=raw_label, regression="c", alpha=alpha)
    raw_ct = run_adf_test(train_series, series_name=raw_label, regression="ct", alpha=alpha)
    results.extend([raw_c, raw_ct])
    stages[raw_label] = train_series

    # Examine raw test outcomes before applying differencing.
    raw_fully_stationary = raw_c.is_stationary and raw_ct.is_stationary
    if not raw_fully_stationary:
        diff1 = train_series.diff(1).dropna()
        diff1_label = "First-Order Differenced (d=1, D=0)"
        diff1_res = run_adf_test(diff1, series_name=diff1_label, regression="c", alpha=alpha)
        results.append(diff1_res)
        stages[diff1_label] = diff1

        # Investigate seasonal differencing when annual seasonality persists.
        if len(train_series) > seasonal_period + 12:
            seas_diff = train_series.diff(seasonal_period).dropna()
            seas_label = f"Seasonal Differenced (d=0, D=1, s={seasonal_period})"
            seas_res = run_adf_test(seas_diff, series_name=seas_label, regression="c", alpha=alpha)
            results.append(seas_res)
            stages[seas_label] = seas_diff

            comb_diff = seas_diff.diff(1).dropna()
            if len(comb_diff) >= 12 and (not diff1_res.is_stationary or not seas_res.is_stationary):
                comb_label = f"First + Seasonal Differenced (d=1, D=1, s={seasonal_period})"
                comb_res = run_adf_test(comb_diff, series_name=comb_label, regression="c", alpha=alpha)
                results.append(comb_res)
                stages[comb_label] = comb_diff

    return results, stages


def plot_stationarity_diagnostics(
    stages: Dict[str, pd.Series],
    results: List[ADFTestResult],
    output_path: Path | str = DEFAULT_VIZ_DIR / "07_stationarity_differencing.png",
) -> Path:
    """Plot each tested stationarity/differencing stage with rolling mean & std."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer trend-aware ('ct') status for the raw series panel if present.
    result_by_name: Dict[str, ADFTestResult] = {}
    for res in results:
        if res.series_name not in result_by_name or res.regression == "ct":
            result_by_name[res.series_name] = res

    n_panels = len(stages)
    fig, axes = plt.subplots(n_panels, 1, figsize=(12.5, 3.1 * n_panels), sharex=False)
    if n_panels == 1:
        axes = [axes]

    for ax, (name, series) in zip(axes, stages.items()):
        roll_win = min(12, max(3, len(series) // 4))
        roll_mean = series.rolling(window=roll_win).mean()
        roll_std = series.rolling(window=roll_win).std()

        ax.plot(series.index, series.values, color="#1f77b4", linewidth=1.6, label="Series")
        ax.plot(roll_mean.index, roll_mean.values, color="#e67e22", linewidth=1.8, linestyle="--", label=f"Rolling Mean (w={roll_win})")
        ax.plot(roll_std.index, roll_std.values, color="#2ca02c", linewidth=1.5, linestyle=":", label=f"Rolling Std (w={roll_win})")

        res = result_by_name[name]
        status_tag = "STATIONARY" if res.is_stationary else "NON-STATIONARY"
        ax.set_title(
            f"{name}  |  ADF ({res.regression}) = {res.adf_statistic:.4f}, p = {res.p_value:.4f} [{status_tag}]",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Sales / Diff")
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _p: f"{x / 1_000:.0f}K" if abs(x) >= 1_000 else f"{x:.0f}")
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_facecolor("#FAFAFA")
        ax.legend(loc="upper left", ncol=3, fontsize=8.5)

    axes[-1].set_xlabel("Date (Month Start)", fontsize=11)
    fig.suptitle(
        "Stationarity Diagnostics & Differencing Effects (Training Set Only)",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def explain_stationarity_and_differencing() -> str:
    """Return a concise explanation of differencing and why stationarity matters."""
    return (
        "Why Stationarity Matters for ARIMA/SARIMA:\n"
        "  ARIMA and SARIMA assume that after differencing, the series has a constant mean,\n"
        "  constant variance, and time-invariant autocovariance. Modeling a non-stationary trending\n"
        "  or seasonal series directly can yield unstable AR/MA coefficients, spurious relationships,\n"
        "  and exploding or biased multi-step forecasts.\n"
        "Purpose of Differencing:\n"
        "  - First-order differencing (y_t - y_{t-1}, d=1) removes linear trend drift.\n"
        "  - Seasonal differencing (y_t - y_{t-12}, D=1) removes repeating 12-month seasonal cycles."
    )


def format_adf_report(results: List[ADFTestResult]) -> str:
    """Format ADF test results across all evaluated transformations."""
    lines = ["=== Augmented Dickey-Fuller (ADF) Stationarity Results (Training Set Only) ==="]
    for res in results:
        crit_str = ", ".join(f"{k}: {v:.4f}" for k, v in res.critical_values.items())
        lines.extend(
            [
                f"\n--- {res.series_name} [regression='{res.regression}'] ---",
                f"  ADF Statistic : {res.adf_statistic:.4f}",
                f"  p-value       : {res.p_value:.4f}",
                f"  Lags Used     : {res.lags_used}",
                f"  Observations  : {res.n_obs}",
                f"  Critical Vals : {crit_str}",
                f"  Conclusion    : {res.conclusion}",
            ]
        )
    return "\n".join(lines)


def run_stationarity_analysis(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
    train_size: int = DEFAULT_TRAIN_SIZE,
) -> tuple[List[ADFTestResult], Path]:
    """Run training-set ADF stationarity tests and save diagnostic visualization."""
    df = load_monthly_data(monthly_path)
    if len(df) <= train_size:
        raise ValueError(f"Dataset length ({len(df)}) must exceed train_size ({train_size}).")

    train_series = df["sales"].iloc[:train_size]
    results, stages = analyze_stationarity_and_differencing(train_series)
    plot_path = plot_stationarity_diagnostics(
        stages,
        results,
        output_path=Path(viz_dir) / "07_stationarity_differencing.png",
    )
    return results, plot_path


def main(
    monthly_path: Optional[str] = None,
    viz_dir: Optional[str] = None,
) -> None:
    """CLI entry point for stationarity testing."""
    results, plot_path = run_stationarity_analysis(
        monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
        viz_dir=viz_dir or DEFAULT_VIZ_DIR,
    )
    print(format_adf_report(results))
    print("\n" + explain_stationarity_and_differencing())
    print(f"\nSaved stationarity diagnostic plot: {plot_path}")


if __name__ == "__main__":
    main()
