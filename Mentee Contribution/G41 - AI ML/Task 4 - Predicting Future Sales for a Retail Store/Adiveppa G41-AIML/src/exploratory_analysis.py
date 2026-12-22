"""Exploratory Data Analysis (EDA) and visualization utilities for monthly retail sales."""

from __future__ import annotations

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
except ModuleNotFoundError:
    from data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data

DEFAULT_VIZ_DIR = Path("visualizations")


@dataclass(frozen=True)
class EDASummary:
    """Computed descriptive statistics and outlier diagnostics for monthly sales."""

    n_months: int
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    mean_sales: float
    median_sales: float
    std_sales: float
    min_sales: float
    min_date: pd.Timestamp
    max_sales: float
    max_date: pd.Timestamp
    q1: float
    q3: float
    iqr: float
    lower_fence: float
    upper_fence: float
    outlier_dates: List[pd.Timestamp]
    annual_totals: Dict[int, float]
    yoy_growth_pct: Dict[int, float]
    avg_by_month: Dict[int, float]


def _configure_plot_style() -> None:
    """Apply a consistent, readable Matplotlib style across all EDA figures."""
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
    """Format large sales values cleanly as K or M."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.0f}"


def compute_eda_summary(df: pd.DataFrame) -> EDASummary:
    """Compute summary statistics, annual growth, seasonal averages, and IQR outliers.

    Args:
        df: Monthly sales DataFrame indexed by ``date`` with column ``sales``.

    Returns:
        EDASummary populated from actual observations.
    """
    if "sales" not in df.columns or df.empty:
        raise ValueError("Input DataFrame must be non-empty and contain a 'sales' column.")

    series = df["sales"].astype(float)
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outlier_mask = (series < lower_fence) | (series > upper_fence)

    annual_series = series.groupby(series.index.year).sum()
    annual_totals = {int(year): float(val) for year, val in annual_series.items()}

    yoy_growth_pct: Dict[int, float] = {}
    years = sorted(annual_totals.keys())
    for idx in range(1, len(years)):
        prev_year, curr_year = years[idx - 1], years[idx]
        prev_val = annual_totals[prev_year]
        if prev_val != 0:
            yoy_growth_pct[curr_year] = ((annual_totals[curr_year] - prev_val) / prev_val) * 100.0

    month_avg_series = series.groupby(series.index.month).mean()
    avg_by_month = {int(month): float(val) for month, val in month_avg_series.items()}

    return EDASummary(
        n_months=len(series),
        start_date=series.index.min(),
        end_date=series.index.max(),
        mean_sales=float(series.mean()),
        median_sales=float(series.median()),
        std_sales=float(series.std(ddof=1)),
        min_sales=float(series.min()),
        min_date=series.idxmin(),
        max_sales=float(series.max()),
        max_date=series.idxmax(),
        q1=q1,
        q3=q3,
        iqr=iqr,
        lower_fence=lower_fence,
        upper_fence=upper_fence,
        outlier_dates=list(series[outlier_mask].index),
        annual_totals=annual_totals,
        yoy_growth_pct=yoy_growth_pct,
        avg_by_month=avg_by_month,
    )


def plot_historical_monthly_sales(
    df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "01_historical_monthly_sales.png",
) -> Path:
    """Plot the complete historical monthly total sales series and save to disk."""
    _configure_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    series = df["sales"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(series.index, series.values, color="#1f77b4", linewidth=2.0, marker="o", markersize=4, label="Monthly Total Sales")

    mean_val = series.mean()
    ax.axhline(mean_val, color="#d62728", linestyle="--", linewidth=1.3, label=f"Historical Mean ({mean_val:,.0f})")

    # Annotate global minimum and peak points directly from observed values.
    max_dt, max_val = series.idxmax(), series.max()
    min_dt, min_val = series.idxmin(), series.min()
    ax.annotate(
        f"Peak: {max_val:,.0f}\n({max_dt.strftime('%b %Y')})",
        xy=(max_dt, max_val),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff8dc", ec="#d4a017", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#555555"),
    )
    ax.annotate(
        f"Low: {min_val:,.0f}\n({min_dt.strftime('%b %Y')})",
        xy=(min_dt, min_val),
        xytext=(38, -18),
        textcoords="offset points",
        ha="left",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef5ff", ec="#1f77b4", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#555555"),
    )

    ax.set_title("Historical Monthly Retail Sales (2013–2017)")
    ax.set_xlabel("Date (Month Start)")
    ax.set_ylabel("Total Monthly Sales (Units)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(bottom=0, top=max_val * 1.15)
    ax.legend(loc="upper left")
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rolling_averages(
    df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "02_rolling_averages.png",
) -> Path:
    """Plot monthly sales overlaid with 3-month and 6-month rolling averages."""
    _configure_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    series = df["sales"]
    roll_3 = series.rolling(window=3).mean()
    roll_6 = series.rolling(window=6).mean()

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(series.index, series.values, color="#7f8c8d", alpha=0.65, linewidth=1.4, label="Actual Monthly Sales")
    ax.plot(roll_3.index, roll_3.values, color="#e67e22", linewidth=2.2, label="3-Month Rolling Average")
    ax.plot(roll_6.index, roll_6.values, color="#2c3e50", linewidth=2.4, linestyle="-.", label="6-Month Rolling Average")

    ax.set_title("Monthly Retail Sales with 3-Month and 6-Month Rolling Averages")
    ax.set_xlabel("Date (Month Start)")
    ax.set_ylabel("Total Monthly Sales (Units)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left")
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sales_distribution(
    df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "03_monthly_sales_distribution.png",
) -> Path:
    """Plot histogram of monthly sales alongside average sales by calendar month."""
    _configure_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    series = df["sales"]
    month_avg = series.groupby(series.index.month).mean()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left panel: Overall monthly sales distribution.
    ax_hist = axes[0]
    ax_hist.hist(series.values, bins=12, color="#3498db", edgecolor="white", alpha=0.85, label="Monthly Frequency")
    mean_val = series.mean()
    median_val = series.median()
    ax_hist.axvline(mean_val, color="#e74c3c", linestyle="--", linewidth=2.0, label=f"Mean: {mean_val:,.0f}")
    ax_hist.axvline(median_val, color="#2ecc71", linestyle=":", linewidth=2.2, label=f"Median: {median_val:,.0f}")
    ax_hist.set_title("Distribution of Monthly Total Sales")
    ax_hist.set_xlabel("Monthly Sales (Units)")
    ax_hist.set_ylabel("Number of Months")
    ax_hist.xaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax_hist.legend(loc="upper right")

    # Right panel: Average sales by calendar month across 2013-2017.
    ax_bar = axes[1]
    colors = ["#e74c3c" if v == month_avg.max() else "#1abc9c" if v == month_avg.min() else "#5b84b1" for v in month_avg.values]
    ax_bar.bar(month_labels, month_avg.values, color=colors, edgecolor="white")
    ax_bar.set_title("Average Sales by Calendar Month (2013–2017)")
    ax_bar.set_xlabel("Calendar Month")
    ax_bar.set_ylabel("Average Monthly Sales (Units)")
    ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_yearly_comparison(
    df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "04_year_wise_sales_comparison.png",
) -> Path:
    """Plot year-over-year monthly seasonal trajectories and annual total sales."""
    _configure_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    work["year"] = work.index.year
    work["month"] = work.index.month
    pivot = work.pivot(index="month", columns="year", values="sales")
    annual_totals = work.groupby("year")["sales"].sum()

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left panel: Month-by-month trajectories for each year.
    ax_line = axes[0]
    for idx, year in enumerate(pivot.columns):
        ax_line.plot(
            range(1, 13),
            pivot[year].values,
            marker="o",
            markersize=4,
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=str(year),
        )
    ax_line.set_title("Seasonal Sales Curves by Year")
    ax_line.set_xlabel("Month")
    ax_line.set_ylabel("Monthly Sales (Units)")
    ax_line.set_xticks(range(1, 13))
    ax_line.set_xticklabels(month_labels)
    ax_line.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax_line.legend(title="Year", loc="upper left")

    # Right panel: Annual total sales bar chart with exact labels.
    ax_bar = axes[1]
    bars = ax_bar.bar(annual_totals.index.astype(str), annual_totals.values, color=palette[: len(annual_totals)], edgecolor="white")
    for bar, val in zip(bars, annual_totals.values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() * 1.015,
            f"{val / 1_000_000:.2f}M",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax_bar.set_title("Total Annual Retail Sales (2013–2017)")
    ax_bar.set_xlabel("Year")
    ax_bar.set_ylabel("Annual Sales (Units)")
    ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    ax_bar.set_ylim(0, annual_totals.max() * 1.15)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_outlier_boxplots(
    df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "05_outlier_analysis_boxplots.png",
) -> Path:
    """Plot boxplots by year and calendar month to assess fluctuations and potential outliers."""
    _configure_plot_style()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    work = df.copy()
    work["year"] = work.index.year
    work["month"] = work.index.month

    years = sorted(work["year"].unique())
    year_groups = [work.loc[work["year"] == y, "sales"].values for y in years]
    month_groups = [work.loc[work["month"] == m, "sales"].values for m in range(1, 13)]
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left panel: Annual distribution & IQR spread.
    bp1 = axes[0].boxplot(
        year_groups,
        labels=[str(y) for y in years],
        patch_artist=True,
        boxprops=dict(facecolor="#a6cee3", color="#1f78b4"),
        medianprops=dict(color="#e31a1c", linewidth=2),
        flierprops=dict(marker="o", markerfacecolor="#e31a1c", markersize=6, alpha=0.8),
    )
    _ = bp1
    axes[0].set_title("Monthly Sales Spread & Outliers by Year")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Monthly Sales (Units)")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))

    # Right panel: Calendar month spread across 5 years.
    bp2 = axes[1].boxplot(
        month_groups,
        labels=month_labels,
        patch_artist=True,
        boxprops=dict(facecolor="#b2df8a", color="#33a02c"),
        medianprops=dict(color="#e31a1c", linewidth=2),
        flierprops=dict(marker="o", markerfacecolor="#e31a1c", markersize=6, alpha=0.8),
    )
    _ = bp2
    axes[1].set_title("Monthly Sales Spread by Calendar Month")
    axes[1].set_xlabel("Calendar Month")
    axes[1].set_ylabel("Monthly Sales (Units)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def run_exploratory_analysis(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
) -> tuple[EDASummary, List[Path]]:
    """Run complete EDA computations and save all five EDA visualizations."""
    df = load_monthly_data(monthly_path)
    summary = compute_eda_summary(df)
    viz_root = Path(viz_dir)

    saved_paths = [
        plot_historical_monthly_sales(df, viz_root / "01_historical_monthly_sales.png"),
        plot_rolling_averages(df, viz_root / "02_rolling_averages.png"),
        plot_sales_distribution(df, viz_root / "03_monthly_sales_distribution.png"),
        plot_yearly_comparison(df, viz_root / "04_year_wise_sales_comparison.png"),
        plot_outlier_boxplots(df, viz_root / "05_outlier_analysis_boxplots.png"),
    ]
    return summary, saved_paths


def format_eda_summary(summary: EDASummary) -> str:
    """Format computed EDA statistics into a human-readable summary string."""
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    peak_month = max(summary.avg_by_month, key=summary.avg_by_month.get)
    trough_month = min(summary.avg_by_month, key=summary.avg_by_month.get)

    lines = [
        "=== Exploratory Data Analysis Summary ===",
        f"Observations: {summary.n_months} months ({summary.start_date.strftime('%Y-%m-%d')} to {summary.end_date.strftime('%Y-%m-%d')})",
        f"Mean monthly sales: {summary.mean_sales:,.2f} | Median: {summary.median_sales:,.2f} | Std Dev: {summary.std_sales:,.2f}",
        f"Min monthly sales: {summary.min_sales:,.0f} ({summary.min_date.strftime('%Y-%m')})",
        f"Max monthly sales: {summary.max_sales:,.0f} ({summary.max_date.strftime('%Y-%m')})",
        f"IQR bounds: Q1={summary.q1:,.2f}, Q3={summary.q3:,.2f}, IQR={summary.iqr:,.2f} "
        f"[Fences: {summary.lower_fence:,.0f} to {summary.upper_fence:,.0f}]",
        f"Global IQR outliers detected: {len(summary.outlier_dates)} "
        f"({[d.strftime('%Y-%m') for d in summary.outlier_dates]})",
        f"Highest seasonal average month: {month_names[peak_month]} ({summary.avg_by_month[peak_month]:,.0f})",
        f"Lowest seasonal average month: {month_names[trough_month]} ({summary.avg_by_month[trough_month]:,.0f})",
        "Annual Totals & YoY Growth:",
    ]
    for year in sorted(summary.annual_totals):
        growth = summary.yoy_growth_pct.get(year)
        growth_str = f" (YoY: +{growth:.2f}%)" if growth is not None and growth >= 0 else (f" (YoY: {growth:.2f}%)" if growth is not None else "")
        lines.append(f"  {year}: {summary.annual_totals[year]:,.0f}{growth_str}")
    return "\n".join(lines)


def main(
    monthly_path: Optional[str] = None,
    viz_dir: Optional[str] = None,
) -> None:
    """CLI entry point for exploratory data analysis."""
    summary, saved_paths = run_exploratory_analysis(
        monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
        viz_dir=viz_dir or DEFAULT_VIZ_DIR,
    )
    print(format_eda_summary(summary))
    print("\nSaved EDA visualizations:")
    for path in saved_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
