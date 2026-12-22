"""Time series seasonal decomposition using Statsmodels on training sales data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import DecomposeResult, seasonal_decompose

try:
    from src.data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
except ModuleNotFoundError:
    from data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data

DEFAULT_VIZ_DIR = Path("visualizations")
DEFAULT_TRAIN_SIZE = 54
SEASONAL_PERIOD = 12


@dataclass(frozen=True)
class DecompositionDiagnostics:
    """Computed decomposition comparison and component characteristics (training period)."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_train: int
    period: int
    additive_resid_rmse: float
    multiplicative_resid_rmse: Optional[float]
    recommended_model: str
    trend_start: float
    trend_end: float
    trend_change_pct: float
    seasonal_factors: Dict[int, float]
    peak_month: int
    trough_month: int


def _sales_formatter(x: float, _pos: int) -> str:
    """Format sales values cleanly as K or M."""
    if abs(x) >= 1_000_000:
        return f"{x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"{x / 1_000:.0f}K"
    return f"{x:.2f}" if abs(x) < 10 else f"{x:.0f}"


def decompose_series(
    series: pd.Series,
    model: str = "multiplicative",
    period: int = SEASONAL_PERIOD,
) -> DecomposeResult:
    """Run Statsmodels seasonal_decompose with validation.

    Args:
        series: Chronologically ordered monthly sales series.
        model: ``"additive"`` or ``"multiplicative"``.
        period: Seasonal period (default 12 for monthly data).

    Returns:
        Statsmodels ``DecomposeResult``.

    Raises:
        ValueError: If series is too short, invalid model name, or non-positive for multiplicative.
    """
    if model not in ("additive", "multiplicative"):
        raise ValueError(f"Unsupported decomposition model '{model}'. Choose 'additive' or 'multiplicative'.")
    if len(series) < 2 * period:
        raise ValueError(
            f"Series length ({len(series)}) must be at least 2 * period ({2 * period}) for decomposition."
        )
    if model == "multiplicative" and (series <= 0).any():
        raise ValueError("Multiplicative decomposition requires strictly positive values.")

    return seasonal_decompose(series, model=model, period=period, extrapolate_trend=0)


def _reconstruction_rmse(result: DecomposeResult, model: str) -> float:
    """Compute reconstruction error in original sales units over non-NaN trend window."""
    valid = result.trend.notna()
    obs = result.observed[valid]
    if model == "additive":
        recon = result.trend[valid] + result.seasonal[valid]
    else:
        recon = result.trend[valid] * result.seasonal[valid]
    return float(np.sqrt(np.mean((obs - recon) ** 2)))


def analyze_decomposition(
    series: pd.Series,
    period: int = SEASONAL_PERIOD,
) -> tuple[DecompositionDiagnostics, DecomposeResult, Optional[DecomposeResult]]:
    """Compare additive and multiplicative decomposition on the provided series.

    Note:
        For model selection and diagnostics, pass only the training series (first 54 months)
        so test observations never influence model assumptions.
    """
    add_res = decompose_series(series, model="additive", period=period)
    add_rmse = _reconstruction_rmse(add_res, "additive")

    mult_res: Optional[DecomposeResult] = None
    mult_rmse: Optional[float] = None
    if (series > 0).all():
        mult_res = decompose_series(series, model="multiplicative", period=period)
        mult_rmse = _reconstruction_rmse(mult_res, "multiplicative")

    if mult_res is not None and mult_rmse is not None and mult_rmse <= add_rmse:
        recommended = "multiplicative"
        chosen = mult_res
    else:
        recommended = "additive"
        chosen = add_res

    valid_trend = chosen.trend.dropna()
    trend_start = float(valid_trend.iloc[0])
    trend_end = float(valid_trend.iloc[-1])
    trend_change_pct = ((trend_end - trend_start) / trend_start) * 100.0 if trend_start != 0 else 0.0

    seasonal_by_month = chosen.seasonal.groupby(chosen.seasonal.index.month).mean()
    seasonal_factors = {int(m): float(v) for m, v in seasonal_by_month.items()}
    peak_month = max(seasonal_factors, key=seasonal_factors.get)
    trough_month = min(seasonal_factors, key=seasonal_factors.get)

    diagnostics = DecompositionDiagnostics(
        train_start=series.index.min(),
        train_end=series.index.max(),
        n_train=len(series),
        period=period,
        additive_resid_rmse=add_rmse,
        multiplicative_resid_rmse=mult_rmse,
        recommended_model=recommended,
        trend_start=trend_start,
        trend_end=trend_end,
        trend_change_pct=trend_change_pct,
        seasonal_factors=seasonal_factors,
        peak_month=peak_month,
        trough_month=trough_month,
    )
    return diagnostics, add_res, mult_res


def plot_decomposition(
    result: DecomposeResult,
    model_name: str,
    output_path: Path | str = DEFAULT_VIZ_DIR / "06_seasonal_decomposition.png",
    subtitle_note: str = "Training Period (First 54 Months: Jan 2013 – Jun 2017)",
) -> Path:
    """Generate and save a four-panel time series decomposition plot."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 9.5), sharex=True)
    panels = [
        (result.observed, "Observed Sales", "#1f77b4", "Sales"),
        (result.trend, "Trend Component", "#2ca02c", "Trend"),
        (result.seasonal, f"Seasonal Component ({model_name.title()})", "#ff7f0e", "Seasonal"),
        (result.resid, "Residual Component", "#d62728", "Residual"),
    ]

    for ax, (comp, title, color, ylabel) in zip(axes, panels):
        ax.plot(comp.index, comp.values, color=color, linewidth=1.8)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_facecolor("#FAFAFA")
        if "Residual" in title:
            ref_val = 1.0 if model_name == "multiplicative" else 0.0
            ax.axhline(ref_val, color="#444444", linestyle="--", linewidth=1.1)
        elif "Seasonal" in title and model_name == "multiplicative":
            ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
        elif "Seasonal" in title and model_name == "additive":
            ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)

        if "Observed" in title or "Trend" in title or (model_name == "additive"):
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].set_xlabel("Date (Month Start)", fontsize=11)

    fig.suptitle(
        f"Time Series {model_name.title()} Decomposition (Period = 12)\n{subtitle_note}",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def plot_additive_vs_multiplicative_comparison(
    add_res: DecomposeResult,
    mult_res: DecomposeResult,
    output_path: Path | str = DEFAULT_VIZ_DIR / "06b_decomposition_additive_vs_multiplicative.png",
) -> Path:
    """Compare additive vs multiplicative residuals on the training period."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    valid = add_res.trend.notna() & mult_res.trend.notna()
    add_err = add_res.observed[valid] - (add_res.trend[valid] + add_res.seasonal[valid])
    mult_err = mult_res.observed[valid] - (mult_res.trend[valid] * mult_res.seasonal[valid])

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True)
    axes[0].plot(add_err.index, add_err.values, color="#1f77b4", marker="o", markersize=3.5, label="Additive Reconstruction Error")
    axes[0].axhline(0, color="#444444", linestyle="--", linewidth=1.0)
    axes[0].set_title(f"Additive Residual Error (RMSE = {np.sqrt(np.mean(add_err ** 2)):,.0f})", fontweight="bold")
    axes[0].set_ylabel("Sales Error")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left")

    axes[1].plot(mult_err.index, mult_err.values, color="#2ca02c", marker="o", markersize=3.5, label="Multiplicative Reconstruction Error")
    axes[1].axhline(0, color="#444444", linestyle="--", linewidth=1.0)
    axes[1].set_title(f"Multiplicative Residual Error (RMSE = {np.sqrt(np.mean(mult_err ** 2)):,.0f})", fontweight="bold")
    axes[1].set_ylabel("Sales Error")
    axes[1].set_xlabel("Date (Month Start)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_sales_formatter))
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper left")

    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Additive vs Multiplicative Decomposition Residual Comparison (Training Set)", fontsize=13, fontweight="bold")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def run_decomposition(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
    train_size: int = DEFAULT_TRAIN_SIZE,
    period: int = SEASONAL_PERIOD,
) -> tuple[DecompositionDiagnostics, List[Path]]:
    """Run training-set seasonal decomposition and save diagnostic visualizations."""
    df = load_monthly_data(monthly_path)
    if len(df) <= train_size:
        raise ValueError(f"Dataset length ({len(df)}) must exceed train_size ({train_size}).")

    train_series = df["sales"].iloc[:train_size]
    diagnostics, add_res, mult_res = analyze_decomposition(train_series, period=period)

    viz_root = Path(viz_dir)
    saved_paths: List[Path] = []
    chosen_result = mult_res if diagnostics.recommended_model == "multiplicative" and mult_res is not None else add_res
    saved_paths.append(
        plot_decomposition(
            chosen_result,
            model_name=diagnostics.recommended_model,
            output_path=viz_root / "06_seasonal_decomposition.png",
            subtitle_note=f"Training Period ({diagnostics.train_start.strftime('%b %Y')} – {diagnostics.train_end.strftime('%b %Y')}, n={diagnostics.n_train})",
        )
    )
    if mult_res is not None:
        saved_paths.append(
            plot_additive_vs_multiplicative_comparison(
                add_res,
                mult_res,
                output_path=viz_root / "06b_decomposition_additive_vs_multiplicative.png",
            )
        )
    return diagnostics, saved_paths


def format_decomposition_report(diag: DecompositionDiagnostics) -> str:
    """Format decomposition diagnostics into a readable summary."""
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    mult_str = f"{diag.multiplicative_resid_rmse:,.2f}" if diag.multiplicative_resid_rmse is not None else "N/A"
    lines = [
        "=== Seasonal Decomposition Diagnostics (Training Set Only) ===",
        f"Training window: {diag.train_start.strftime('%Y-%m-%d')} to {diag.train_end.strftime('%Y-%m-%d')} ({diag.n_train} months)",
        f"Seasonal period: {diag.period}",
        f"Additive reconstruction RMSE (sales units): {diag.additive_resid_rmse:,.2f}",
        f"Multiplicative reconstruction RMSE (sales units): {mult_str}",
        f"Recommended decomposition model: {diag.recommended_model.upper()}",
        f"Centered trend level: {diag.trend_start:,.0f} -> {diag.trend_end:,.0f} (+{diag.trend_change_pct:.2f}%)",
        f"Seasonal peak month: {month_names[diag.peak_month]} (factor={diag.seasonal_factors[diag.peak_month]:.4f})",
        f"Seasonal trough month: {month_names[diag.trough_month]} (factor={diag.seasonal_factors[diag.trough_month]:.4f})",
        "Monthly seasonal indices:",
    ]
    for m in range(1, 13):
        lines.append(f"  {month_names[m]}: {diag.seasonal_factors[m]:.4f}")
    return "\n".join(lines)


def main(
    monthly_path: Optional[str] = None,
    viz_dir: Optional[str] = None,
) -> None:
    """CLI entry point for seasonal decomposition."""
    diag, saved_paths = run_decomposition(
        monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
        viz_dir=viz_dir or DEFAULT_VIZ_DIR,
    )
    print(format_decomposition_report(diag))
    print("\nSaved decomposition visualizations:")
    for path in saved_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
