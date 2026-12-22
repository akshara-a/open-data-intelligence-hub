"""Five time-series forecasting models with leakage-free chronological validation."""

from __future__ import annotations

import argparse
import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from src.data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
    from src.model_validation import (
        DEFAULT_TEST_SIZE,
        DEFAULT_TRAIN_SIZE,
        ValidationFold,
        chronological_train_test_split,
        evaluate_candidate_cv,
        evaluate_forecast,
        generate_expanding_cv_folds,
    )
except ModuleNotFoundError:
    from data_preprocessing import DEFAULT_MONTHLY_PATH, load_monthly_data
    from model_validation import (
        DEFAULT_TEST_SIZE,
        DEFAULT_TRAIN_SIZE,
        ValidationFold,
        chronological_train_test_split,
        evaluate_candidate_cv,
        evaluate_forecast,
        generate_expanding_cv_folds,
    )

DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_VIZ_DIR = Path("visualizations")
SEASONAL_PERIOD = 12
SELECTED_SARIMA_ORDER = (2, 1, 0)
SELECTED_SARIMA_SEASONAL_ORDER = (0, 1, 0, 12)


@dataclass
class ModelForecastResult:
    """Container for a single model's configuration, validation score, and forecast."""

    model_name: str
    predictions: pd.Series
    config_summary: str
    cv_val_rmse: Optional[float] = None
    lower_ci: Optional[pd.Series] = None
    upper_ci: Optional[pd.Series] = None
    model_summary_text: Optional[str] = None
    extra_metadata: Optional[Dict[str, Any]] = None


def build_forecast_index(train_series: pd.Series, steps: int) -> pd.DatetimeIndex:
    """Construct Month-Start DatetimeIndex immediately following ``train_series``."""
    if not isinstance(train_series.index, pd.DatetimeIndex):
        raise ValueError("Training series must have a DatetimeIndex.")
    start_date = train_series.index[-1] + pd.offsets.MonthBegin(1)
    return pd.date_range(start=start_date, periods=steps, freq="MS")


def forecast_naive(train_series: pd.Series, steps: int = DEFAULT_TEST_SIZE) -> ModelForecastResult:
    """Model 1: Naive baseline repeating the final training observation."""
    if train_series.empty:
        raise ValueError("Training series cannot be empty for Naive forecasting.")

    last_val = float(train_series.iloc[-1])
    forecast_idx = build_forecast_index(train_series, steps)
    preds = pd.Series(np.full(steps, last_val, dtype=float), index=forecast_idx, name="Naive Forecasting")

    return ModelForecastResult(
        model_name="Naive Forecasting",
        predictions=preds,
        config_summary=f"Last observed training value ({train_series.index[-1].strftime('%Y-%m')}: {last_val:,.0f})",
        extra_metadata={"last_value": last_val},
    )


def forecast_moving_average(
    train_series: pd.Series,
    steps: int = DEFAULT_TEST_SIZE,
    window: int = 3,
) -> ModelForecastResult:
    """Model 2: Recursive 3-month moving average without using actual test values.

    Each forecasted month is computed as the mean of the trailing ``window`` values,
    appending prior forecasts into the trailing buffer for steps > 1 so test actuals
    never enter the calculation.
    """
    if len(train_series) < window:
        raise ValueError(f"Training series length ({len(train_series)}) < MA window ({window}).")

    history = list(train_series.iloc[-window:].astype(float).values)
    forecast_vals: List[float] = []
    for _ in range(steps):
        next_val = float(np.mean(history[-window:]))
        forecast_vals.append(next_val)
        history.append(next_val)

    forecast_idx = build_forecast_index(train_series, steps)
    preds = pd.Series(forecast_vals, index=forecast_idx, name="Moving Average")

    return ModelForecastResult(
        model_name="Moving Average",
        predictions=preds,
        config_summary=f"Recursive {window}-month moving average (no test actuals used)",
        extra_metadata={"window": window, "method": "recursive"},
    )


def _fit_predict_arima(
    series: pd.Series,
    steps: int,
    order: Tuple[int, int, int],
) -> tuple[pd.Series, Any]:
    """Fit Statsmodels ARIMA and return forecast series plus fitted result."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        model = ARIMA(series, order=order)
        fitted = model.fit()

    converged = True
    if hasattr(fitted, "mle_retvals") and isinstance(fitted.mle_retvals, dict):
        converged = bool(fitted.mle_retvals.get("converged", True))
    if not converged:
        raise RuntimeError(f"ARIMA{order} did not converge.")

    fc = fitted.forecast(steps=steps)
    forecast_idx = build_forecast_index(series, steps)
    preds = pd.Series(np.asarray(fc, dtype=float), index=forecast_idx, name="ARIMA")
    if not np.all(np.isfinite(preds.values)):
        raise ValueError(f"ARIMA{order} produced non-finite predictions.")
    return preds, fitted


def tune_and_fit_arima(
    train_series: pd.Series,
    folds: List[ValidationFold],
    steps: int = DEFAULT_TEST_SIZE,
    p_values: Tuple[int, ...] = (0, 1, 2, 3),
    d_values: Tuple[int, ...] = (0, 1),
    q_values: Tuple[int, ...] = (0, 1, 2),
) -> ModelForecastResult:
    """Model 3: Tune ARIMA(p,d,q) via chronological CV within training data, then forecast."""
    candidates = [
        (p, d, q)
        for p, d, q in itertools.product(p_values, d_values, q_values)
        if (p + q) > 0
    ]

    best_order: Optional[Tuple[int, int, int]] = None
    best_cv_rmse = float("inf")
    leaderboard: List[Tuple[Tuple[int, int, int], float]] = []

    for order in candidates:
        ok, mean_rmse, _ = evaluate_candidate_cv(
            folds,
            lambda tr, h, ord_tuple=order: _fit_predict_arima(tr, h, ord_tuple)[0],
        )
        if ok:
            leaderboard.append((order, mean_rmse))
            if mean_rmse < best_cv_rmse:
                best_cv_rmse = mean_rmse
                best_order = order

    if best_order is None:
        raise RuntimeError("All ARIMA candidate models failed during chronological validation.")

    leaderboard.sort(key=lambda x: x[1])
    preds, fitted = _fit_predict_arima(train_series, steps, best_order)

    return ModelForecastResult(
        model_name="ARIMA",
        predictions=preds,
        config_summary=f"ARIMA{best_order} (selected via expanding CV RMSE={best_cv_rmse:,.2f})",
        cv_val_rmse=best_cv_rmse,
        model_summary_text=str(fitted.summary()),
        extra_metadata={"order": best_order, "top_candidates": leaderboard[:5]},
    )


def _fit_predict_holt_winters(
    series: pd.Series,
    steps: int,
    trend: Optional[str],
    damped_trend: bool,
    seasonal: str,
    seasonal_periods: int = SEASONAL_PERIOD,
) -> tuple[pd.Series, Any]:
    """Fit Statsmodels ExponentialSmoothing with safety checks for multiplicative components."""
    if (trend == "mul" or seasonal == "mul") and (series <= 0).any():
        raise ValueError("Multiplicative ExponentialSmoothing requires strictly positive values.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        model = ExponentialSmoothing(
            series,
            trend=trend,
            damped_trend=damped_trend if trend is not None else False,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        fitted = model.fit(optimized=True)

    fc = fitted.forecast(steps=steps)
    forecast_idx = build_forecast_index(series, steps)
    preds = pd.Series(np.asarray(fc, dtype=float), index=forecast_idx, name="Holt-Winters")

    max_reasonable = float(series.max()) * 5.0
    if not np.all(np.isfinite(preds.values)) or np.any(preds.values <= 0) or np.any(preds.values > max_reasonable):
        raise ValueError("Holt-Winters forecast outside valid numerical range.")

    return preds, fitted


def tune_and_fit_holt_winters(
    train_series: pd.Series,
    folds: List[ValidationFold],
    steps: int = DEFAULT_TEST_SIZE,
    seasonal_periods: int = SEASONAL_PERIOD,
) -> ModelForecastResult:
    """Model 4: Tune Holt-Winters trend/seasonal configurations using training-only CV."""
    is_strictly_positive = bool((train_series > 0).all())
    seasonal_opts = ("add", "mul") if is_strictly_positive else ("add",)
    trend_configs: List[Tuple[Optional[str], bool]] = [
        (None, False),
        ("add", False),
        ("add", True),
    ]
    if is_strictly_positive:
        trend_configs.extend([("mul", False), ("mul", True)])

    candidates = [
        (trend, damped, seas)
        for (trend, damped), seas in itertools.product(trend_configs, seasonal_opts)
    ]

    best_cfg: Optional[Tuple[Optional[str], bool, str]] = None
    best_cv_rmse = float("inf")
    leaderboard: List[Tuple[Tuple[Optional[str], bool, str], float]] = []

    for cfg in candidates:
        trend, damped, seas = cfg
        ok, mean_rmse, _ = evaluate_candidate_cv(
            folds,
            lambda tr, h, c=cfg: _fit_predict_holt_winters(
                tr, h, trend=c[0], damped_trend=c[1], seasonal=c[2], seasonal_periods=seasonal_periods
            )[0],
        )
        if ok:
            leaderboard.append((cfg, mean_rmse))
            if mean_rmse < best_cv_rmse:
                best_cv_rmse = mean_rmse
                best_cfg = cfg

    if best_cfg is None:
        raise RuntimeError("All Holt-Winters candidate configurations failed validation.")

    leaderboard.sort(key=lambda x: x[1])
    trend, damped, seas = best_cfg
    preds, fitted = _fit_predict_holt_winters(
        train_series, steps, trend=trend, damped_trend=damped, seasonal=seas, seasonal_periods=seasonal_periods
    )

    return ModelForecastResult(
        model_name="Holt-Winters",
        predictions=preds,
        config_summary=(
            f"ExponentialSmoothing(trend={trend}, damped_trend={damped}, "
            f"seasonal={seas}, seasonal_periods={seasonal_periods}) | CV RMSE={best_cv_rmse:,.2f}"
        ),
        cv_val_rmse=best_cv_rmse,
        model_summary_text=str(fitted.summary()),
        extra_metadata={"config": best_cfg, "top_candidates": leaderboard[:5]},
    )


def _fit_predict_sarima(
    series: pd.Series,
    steps: int,
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
) -> tuple[pd.Series, pd.Series, pd.Series, Any]:
    """Fit Statsmodels SARIMAX and return forecast mean plus 95% confidence bounds."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        model = SARIMAX(
            series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        fitted = model.fit(disp=False)

    converged = True
    if hasattr(fitted, "mle_retvals") and isinstance(fitted.mle_retvals, dict):
        converged = bool(fitted.mle_retvals.get("converged", True))
    if not converged:
        raise RuntimeError(f"SARIMA{order}x{seasonal_order} did not converge.")

    fc_obj = fitted.get_forecast(steps=steps)
    fc_mean = fc_obj.predicted_mean
    conf_int = fc_obj.conf_int(alpha=0.05)

    forecast_idx = build_forecast_index(series, steps)
    preds = pd.Series(np.asarray(fc_mean, dtype=float), index=forecast_idx, name="SARIMA")
    lower = pd.Series(np.asarray(conf_int.iloc[:, 0], dtype=float), index=forecast_idx, name="SARIMA_lower_95")
    upper = pd.Series(np.asarray(conf_int.iloc[:, 1], dtype=float), index=forecast_idx, name="SARIMA_upper_95")

    if not (np.all(np.isfinite(preds.values)) and np.all(np.isfinite(lower.values)) and np.all(np.isfinite(upper.values))):
        raise ValueError(f"SARIMA{order}x{seasonal_order} produced non-finite predictions or intervals.")

    return preds, lower, upper, fitted


def tune_and_fit_sarima(
    train_series: pd.Series,
    folds: List[ValidationFold],
    steps: int = DEFAULT_TEST_SIZE,
    seasonal_period: int = SEASONAL_PERIOD,
) -> ModelForecastResult:
    """Model 5 (Bonus): Tune SARIMA(p,d,q)(P,D,Q,12) on training CV without excessive search."""
    # Compact, ADF-informed search space appropriate for 54 training observations.
    candidates: List[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]] = []
    for p, d, q, P, Q in itertools.product((0, 1, 2), (0, 1), (0, 1), (0, 1), (0, 1)):
        if (p + q + P + Q) == 0:
            continue
        candidates.append(((p, d, q), (P, 1, Q, seasonal_period)))

    # Also test D=0 with seasonal AR/MA terms for p, q in (0, 1) to verify D=1 improvement.
    for p, d, q, P, Q in itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)):
        if (P + Q) == 0:
            continue
        candidates.append(((p, d, q), (P, 0, Q, seasonal_period)))

    best_params: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]] = None
    best_cv_rmse = float("inf")
    leaderboard: List[Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]], float]] = []

    for order, s_order in candidates:
        ok, mean_rmse, _ = evaluate_candidate_cv(
            folds,
            lambda tr, h, o=order, so=s_order: _fit_predict_sarima(tr, h, o, so)[0],
        )
        if ok:
            leaderboard.append(((order, s_order), mean_rmse))
            if mean_rmse < best_cv_rmse:
                best_cv_rmse = mean_rmse
                best_params = (order, s_order)

    if best_params is None:
        raise RuntimeError("All SARIMA candidate models failed during chronological validation.")

    leaderboard.sort(key=lambda x: x[1])
    best_order, best_s_order = best_params
    preds, lower, upper, fitted = _fit_predict_sarima(train_series, steps, best_order, best_s_order)

    return ModelForecastResult(
        model_name="SARIMA",
        predictions=preds,
        lower_ci=lower,
        upper_ci=upper,
        config_summary=f"SARIMAX{best_order}x{best_s_order} | CV RMSE={best_cv_rmse:,.2f}",
        cv_val_rmse=best_cv_rmse,
        model_summary_text=str(fitted.summary()),
        extra_metadata={"order": best_order, "seasonal_order": best_s_order, "top_candidates": leaderboard[:5]},
    )


def run_all_models_on_split(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    train_size: int = DEFAULT_TRAIN_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
) -> tuple[pd.Series, pd.Series, List[ModelForecastResult], pd.DataFrame, pd.DataFrame]:
    """Split monthly data chronologically, run all 5 models, evaluate on test set, and save outputs."""
    df = load_monthly_data(monthly_path)
    train_series, test_series = chronological_train_test_split(
        df, train_size=train_size, test_size=test_size
    )
    folds = generate_expanding_cv_folds(train_series, horizon=test_size, min_train_size=36)

    naive_res = forecast_naive(train_series, steps=test_size)
    _, naive_cv_rmse, _ = evaluate_candidate_cv(
        folds,
        lambda tr, h: forecast_naive(tr, steps=h).predictions,
    )
    naive_res.cv_val_rmse = float(naive_cv_rmse)

    ma_res = forecast_moving_average(train_series, steps=test_size, window=3)
    _, ma_cv_rmse, _ = evaluate_candidate_cv(
        folds,
        lambda tr, h: forecast_moving_average(tr, steps=h, window=3).predictions,
    )
    ma_res.cv_val_rmse = float(ma_cv_rmse)

    results: List[ModelForecastResult] = [
        naive_res,
        ma_res,
        tune_and_fit_arima(train_series, folds=folds, steps=test_size),
        tune_and_fit_holt_winters(train_series, folds=folds, steps=test_size),
        tune_and_fit_sarima(train_series, folds=folds, steps=test_size),
    ]

    # Verify strict prediction alignment and validity for every model.
    pred_df = pd.DataFrame({"actual": test_series})
    comparison_rows: List[Dict[str, Any]] = []

    for res in results:
        if len(res.predictions) != test_size:
            raise ValueError(f"{res.model_name} returned {len(res.predictions)} predictions, expected {test_size}.")
        if not res.predictions.index.equals(test_series.index):
            raise ValueError(f"{res.model_name} prediction dates do not match test dates.")

        metrics = evaluate_forecast(test_series, res.predictions)
        comparison_rows.append(
            {
                "Model": res.model_name,
                "MAE": round(metrics["MAE"], 2),
                "RMSE": round(metrics["RMSE"], 2),
                "MAPE (%)": round(metrics["MAPE (%)"], 2),
            }
        )
        pred_df[res.model_name] = res.predictions.values
        if res.lower_ci is not None and res.upper_ci is not None:
            pred_df[f"{res.model_name}_lower_95"] = res.lower_ci.values
            pred_df[f"{res.model_name}_upper_95"] = res.upper_ci.values

    comparison_df = pd.DataFrame(comparison_rows)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_root / "test_predictions.csv", index=True, index_label="date")
    comparison_df.to_csv(out_root / "model_comparison.csv", index=False)

    params_text = _format_parameters_report(train_series, test_series, folds, results, comparison_df)
    (out_root / "model_parameters.txt").write_text(params_text, encoding="utf-8")

    return train_series, test_series, results, pred_df, comparison_df


def _format_parameters_report(
    train_series: pd.Series,
    test_series: pd.Series,
    folds: List[ValidationFold],
    results: List[ModelForecastResult],
    comparison_df: pd.DataFrame,
) -> str:
    """Create a reproducible text record of split dates, CV folds, and fitted model configs."""
    lines = [
        "=== Chronological Data Split ===",
        f"Training period: {train_series.index.min().strftime('%Y-%m-%d')} to {train_series.index.max().strftime('%Y-%m-%d')} (n={len(train_series)})",
        f"Testing period : {test_series.index.min().strftime('%Y-%m-%d')} to {test_series.index.max().strftime('%Y-%m-%d')} (n={len(test_series)})",
        "\n=== Internal Training-Only Expanding Validation Folds ===",
    ]
    for fold in folds:
        lines.append(
            f"  Fold {fold.fold_id}: train {fold.train.index.min().strftime('%Y-%m')}..{fold.train.index.max().strftime('%Y-%m')} (n={len(fold.train)}) "
            f"-> val {fold.val.index.min().strftime('%Y-%m')}..{fold.val.index.max().strftime('%Y-%m')} (n={len(fold.val)})"
        )

    lines.append("\n=== Selected Model Configurations ===")
    for res in results:
        lines.append(f"\n[{res.model_name}]")
        lines.append(f"  Configuration: {res.config_summary}")
        if res.cv_val_rmse is not None:
            lines.append(f"  Training CV RMSE: {res.cv_val_rmse:,.2f}")
        if res.extra_metadata and "top_candidates" in res.extra_metadata:
            lines.append("  Top CV candidates (RMSE):")
            for cand, score in res.extra_metadata["top_candidates"]:
                lines.append(f"    - {cand}: {score:,.2f}")
        if res.model_summary_text:
            lines.append("\n  Fitted Statsmodels Summary:")
            lines.append(res.model_summary_text)

    best_row = comparison_df.loc[comparison_df["RMSE"].idxmin()]
    lines.extend(
        [
            "\n=== Test Period Evaluation Summary (Jul 2017 – Dec 2017) ===",
            comparison_df.to_string(index=False),
            f"\nLowest Test RMSE Model: {best_row['Model']} (RMSE={best_row['RMSE']:,.2f}, MAE={best_row['MAE']:,.2f}, MAPE={best_row['MAPE (%)']:.2f}%)",
        ]
    )
    return "\n".join(lines)


def select_primary_model(results: List[ModelForecastResult]) -> ModelForecastResult:
    """Select the primary model by the lowest training-only chronological CV RMSE."""
    scored = [res for res in results if res.cv_val_rmse is not None and np.isfinite(res.cv_val_rmse)]
    if not scored:
        raise RuntimeError("No model has a valid training-only cross-validation RMSE.")
    return min(scored, key=lambda res: float(res.cv_val_rmse))


def generate_future_model_forecast(
    full_series: pd.Series,
    primary_result: ModelForecastResult,
    steps: int = DEFAULT_TEST_SIZE,
) -> tuple[pd.DataFrame, Any]:
    """Refit the CV-selected primary model on all 60 observations and forecast forward."""
    if len(full_series) < 24:
        raise ValueError("Full series is too short for a final seasonal model refit.")
    if not full_series.index.is_monotonic_increasing:
        raise ValueError("Historical series must be sorted chronologically.")
    if (full_series <= 0).any() or not np.all(np.isfinite(full_series.values)):
        raise ValueError("Historical series contains non-positive or non-finite values.")

    lower: Optional[pd.Series] = None
    upper: Optional[pd.Series] = None

    if primary_result.model_name == "Naive Forecasting":
        preds = forecast_naive(full_series, steps=steps).predictions
        fitted = None
    elif primary_result.model_name == "Moving Average":
        preds = forecast_moving_average(full_series, steps=steps, window=3).predictions
        fitted = None
    elif primary_result.model_name == "ARIMA":
        order = tuple(primary_result.extra_metadata["order"])
        preds, fitted = _fit_predict_arima(full_series, steps, order)
        try:
            fc_obj = fitted.get_forecast(steps=steps)
            ci = fc_obj.conf_int(alpha=0.05)
            lower = pd.Series(np.asarray(ci.iloc[:, 0], dtype=float), index=preds.index)
            upper = pd.Series(np.asarray(ci.iloc[:, 1], dtype=float), index=preds.index)
        except Exception:
            lower = upper = None
    elif primary_result.model_name == "Holt-Winters":
        trend, damped, seasonal = primary_result.extra_metadata["config"]
        preds, fitted = _fit_predict_holt_winters(
            full_series,
            steps,
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=SEASONAL_PERIOD,
        )
        try:
            rng = np.random.default_rng(42)
            simulations = np.asarray(
                fitted.simulate(
                    nsimulations=steps,
                    anchor="end",
                    repetitions=1000,
                    random_errors="bootstrap",
                    rng=rng,
                )
            )
            if simulations.ndim == 2 and simulations.shape[1] == steps:
                lower = pd.Series(np.quantile(simulations, 0.025, axis=0), index=preds.index)
                upper = pd.Series(np.quantile(simulations, 0.975, axis=0), index=preds.index)
            elif simulations.ndim == 2 and simulations.shape[0] == steps:
                lower = pd.Series(np.quantile(simulations, 0.025, axis=1), index=preds.index)
                upper = pd.Series(np.quantile(simulations, 0.975, axis=1), index=preds.index)
        except Exception:
            lower = upper = None
    elif primary_result.model_name == "SARIMA":
        order = tuple(primary_result.extra_metadata["order"])
        seasonal_order = tuple(primary_result.extra_metadata["seasonal_order"])
        preds, lower, upper, fitted = _fit_predict_sarima(full_series, steps, order, seasonal_order)
    else:
        raise ValueError(f"Unsupported primary model '{primary_result.model_name}'.")

    forecast_df = pd.DataFrame(
        {
            "predicted_sales": preds.values,
            "lower_95": lower.values if lower is not None else np.nan,
            "upper_95": upper.values if upper is not None else np.nan,
        },
        index=preds.index,
    )
    forecast_df["interval_width"] = forecast_df["upper_95"] - forecast_df["lower_95"]
    forecast_df.index.name = "date"

    expected_idx = build_forecast_index(full_series, steps)
    if len(forecast_df) != steps or not forecast_df.index.equals(expected_idx):
        raise ValueError("Generated forecast dates are not continuous or do not match expected horizon.")
    if not np.all(np.isfinite(forecast_df["predicted_sales"].values)):
        raise ValueError("Future forecast contains NaN or infinite values.")
    if (forecast_df["predicted_sales"] <= 0).any():
        raise ValueError("Future forecast contains non-positive sales predictions.")
    if lower is not None and upper is not None:
        if not bool((lower.values < upper.values).all()):
            raise ValueError("Invalid prediction interval: lower_95 >= upper_95.")
        if not bool(((lower.values <= preds.values) & (preds.values <= upper.values)).all()):
            raise ValueError("Point forecast lies outside its 95% prediction interval.")

    hist_min, hist_max = float(full_series.min()), float(full_series.max())
    if (forecast_df["predicted_sales"] < 0.25 * hist_min).any() or (forecast_df["predicted_sales"] > 3.0 * hist_max).any():
        raise ValueError("Future forecast values appear implausible relative to historical sales range.")

    return forecast_df, fitted


def generate_future_sarima_forecast(
    full_series: pd.Series,
    steps: int = DEFAULT_TEST_SIZE,
    order: Tuple[int, int, int] = SELECTED_SARIMA_ORDER,
    seasonal_order: Tuple[int, int, int, int] = SELECTED_SARIMA_SEASONAL_ORDER,
) -> tuple[pd.DataFrame, Any]:
    """Refit a SARIMA configuration on all historical months and forecast future sales.

    Args:
        full_series: Complete historical monthly sales series (60 months).
        steps: Forecast horizon in months (default 6: Jan-Jun 2018).
        order: Non-seasonal ARIMA order ``(p, d, q)``.
        seasonal_order: Seasonal ARIMA order ``(P, D, Q, s)``.

    Returns:
        Tuple of (forecast DataFrame indexed by ``date``, fitted SARIMAX result).
    """
    if len(full_series) < 24:
        raise ValueError(f"Full series length ({len(full_series)}) is too short for seasonal refit.")
    if not full_series.index.is_monotonic_increasing:
        raise ValueError("Historical series must be sorted chronologically.")
    if (full_series <= 0).any() or not np.all(np.isfinite(full_series.values)):
        raise ValueError("Historical series contains non-positive or non-finite values.")

    preds, lower, upper, fitted = _fit_predict_sarima(
        full_series.astype(float),
        steps=steps,
        order=order,
        seasonal_order=seasonal_order,
    )

    forecast_df = pd.DataFrame(
        {
            "predicted_sales": preds.values,
            "lower_95": lower.values,
            "upper_95": upper.values,
            "interval_width": upper.values - lower.values,
        },
        index=preds.index,
    )
    forecast_df.index.name = "date"

    # Strict forecast validation checks without modifying or clipping predictions.
    expected_idx = build_forecast_index(full_series, steps)
    if len(forecast_df) != steps or not forecast_df.index.equals(expected_idx):
        raise ValueError("Generated forecast dates are not continuous or do not match expected horizon.")
    if not np.all(np.isfinite(forecast_df.values)):
        raise ValueError("Future forecast contains NaN or infinite values.")
    if (forecast_df["predicted_sales"] <= 0).any():
        raise ValueError("Future forecast contains non-positive sales predictions.")
    if not bool((forecast_df["lower_95"] < forecast_df["upper_95"]).all()):
        raise ValueError("Invalid prediction interval: lower_95 >= upper_95.")
    if not bool(
        ((forecast_df["lower_95"] <= forecast_df["predicted_sales"]) & (forecast_df["predicted_sales"] <= forecast_df["upper_95"])).all()
    ):
        raise ValueError("Point forecast lies outside its 95% prediction interval.")

    hist_min, hist_max = float(full_series.min()), float(full_series.max())
    if (forecast_df["predicted_sales"] < 0.25 * hist_min).any() or (forecast_df["predicted_sales"] > 3.0 * hist_max).any():
        raise ValueError("Future forecast values appear implausible relative to historical sales range.")

    return forecast_df, fitted


def plot_future_six_month_forecast(
    full_series: pd.Series,
    forecast_df: pd.DataFrame,
    output_path: Path | str = DEFAULT_VIZ_DIR / "18_future_six_month_forecast.png",
    primary_name: str = "Primary",
) -> Path:
    """Plot all 60 historical months followed by the 6-month forecast and 95% intervals."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "figure.dpi": 150,
        }
    )

    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.plot(
        full_series.index,
        full_series.values,
        color="#1f77b4",
        linewidth=2.1,
        marker="o",
        markersize=3.8,
        label=f"Historical Monthly Sales ({full_series.index.min().strftime('%b %Y')} – {full_series.index.max().strftime('%b %Y')}, n={len(full_series)})",
    )

    # Subtle connector between final historical point and first forecast point for visual continuity.
    ax.plot(
        [full_series.index[-1], forecast_df.index[0]],
        [full_series.iloc[-1], forecast_df["predicted_sales"].iloc[0]],
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        alpha=0.7,
    )

    ax.plot(
        forecast_df.index,
        forecast_df["predicted_sales"].values,
        color="#d62728",
        linewidth=2.4,
        linestyle="--",
        marker="s",
        markersize=5.8,
        label=f"{primary_name} Forecast ({forecast_df.index.min().strftime('%b %Y')} – {forecast_df.index.max().strftime('%b %Y')})",
    )
    if forecast_df["lower_95"].notna().all() and forecast_df["upper_95"].notna().all():
        ax.fill_between(
            forecast_df.index,
            forecast_df["lower_95"].values,
            forecast_df["upper_95"].values,
            color="#d62728",
            alpha=0.18,
            label="95% Prediction Interval",
        )

    fc_start = forecast_df.index.min()
    fc_end = forecast_df.index.max()
    ax.axvspan(fc_start, fc_end, color="#ffeaa7", alpha=0.25, label="Forecast Horizon (Jan–Jun 2018)")
    ax.axvline(fc_start, color="#333333", linestyle=":", linewidth=1.4)

    ax.set_title(
        f"Retail Sales History (2013–2017) & Six-Month {primary_name} Forecast (Jan–Jun 2018)",
        fontsize=13.5,
        fontweight="bold",
    )
    ax.set_xlabel("Date (Month Start)", fontsize=11)
    ax.set_ylabel("Total Monthly Sales (Units)", fontsize=11)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(
            lambda x, _p: f"{x / 1_000_000:.2f}M" if abs(x) >= 1_000_000 else f"{x / 1_000:.0f}K"
        )
    )
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    upper_candidates = [float(full_series.max())]
    if forecast_df["upper_95"].notna().any():
        upper_candidates.append(float(forecast_df["upper_95"].max()))
    ax.set_ylim(bottom=0, top=max(upper_candidates) * 1.12)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_future_forecast_summary(
    full_series: pd.Series,
    forecast_df: pd.DataFrame,
    fitted_model: Any,
    order: Tuple[int, int, int] = SELECTED_SARIMA_ORDER,
    seasonal_order: Tuple[int, int, int, int] = SELECTED_SARIMA_SEASONAL_ORDER,
    primary_result: Optional[ModelForecastResult] = None,
) -> str:
    """Generate a data-grounded future forecast and business recommendations report."""
    # Compare Jan-Jun 2018 forecasts against the prior year's Jan-Jun 2017 actuals.
    prior_h1 = full_series.loc["2017-01-01":"2017-06-01"]
    fc_total = float(forecast_df["predicted_sales"].sum())
    prior_h1_total = float(prior_h1.sum())
    h1_yoy_pct = ((fc_total - prior_h1_total) / prior_h1_total) * 100.0

    fc_low_dt = forecast_df["predicted_sales"].idxmin()
    fc_high_dt = forecast_df["predicted_sales"].idxmax()
    fc_low_val = float(forecast_df.loc[fc_low_dt, "predicted_sales"])
    fc_high_val = float(forecast_df.loc[fc_high_dt, "predicted_sales"])
    min_width = float(forecast_df["interval_width"].min())
    max_width = float(forecast_df["interval_width"].max())

    yoy_lines: List[str] = []
    for dt, row in forecast_df.iterrows():
        prev_dt = dt - pd.DateOffset(years=1)
        prev_val = float(full_series.loc[prev_dt]) if prev_dt in full_series.index else float("nan")
        yoy_pct = ((float(row["predicted_sales"]) - prev_val) / prev_val) * 100.0 if np.isfinite(prev_val) and prev_val != 0 else float("nan")
        yoy_lines.append(
            f"  {dt.strftime('%Y-%m')}: Forecast={row['predicted_sales']:,.2f} "
            f"[95% CI: {row['lower_95']:,.2f} .. {row['upper_95']:,.2f}, width={row['interval_width']:,.2f}] "
            f"| Prior Year ({prev_dt.strftime('%Y-%m')}): {prev_val:,.0f} (YoY: {yoy_pct:+.2f}%)"
        )

    primary_name = primary_result.model_name if primary_result is not None else f"SARIMA{order}x{seasonal_order}"
    primary_cv = (
        f"{primary_result.cv_val_rmse:,.2f}"
        if primary_result is not None and primary_result.cv_val_rmse is not None
        else "not available"
    )
    lines = [
        "=== Future Six-Month Retail Sales Forecast Summary (Jan 2018 – Jun 2018) ===",
        f"Selected Primary Model: {primary_name}",
        f"Training-Only Chronological CV RMSE: {primary_cv}",
        f"Training Data Used for Final Refit: Complete historical dataset ({full_series.index.min().strftime('%Y-%m-%d')} to {full_series.index.max().strftime('%Y-%m-%d')}, n={len(full_series)} months)",
        "",
        "Model-Selection Limitation Note:",
        f"  {primary_name} was selected only after comparing mean RMSE across chronological expanding",
        "  windows inside the 54-month training period. The final Jul-Dec 2017 test period was not used",
        "  for model selection or tuning in the revised implementation and is retained as a comparative",
        "  evaluation. Because these test results were examined during earlier project development,",
        "  the holdout is not claimed as completely untouched or strictly independent.",
        "",
        "=== Six-Month Point Forecasts & 95% Prediction Intervals ===",
        *yoy_lines,
        "",
        f"Forecasted H1 2018 Total (Jan-Jun 2018): {fc_total:,.2f} units",
        f"Actual H1 2017 Total (Jan-Jun 2017)    : {prior_h1_total:,.0f} units",
        f"Projected H1 Year-over-Year Change     : {h1_yoy_pct:+.2f}%",
        f"Projected H1 2018 Low Month            : {fc_low_dt.strftime('%B %Y')} ({fc_low_val:,.2f} units)",
        f"Projected H1 2018 Peak Month           : {fc_high_dt.strftime('%B %Y')} ({fc_high_val:,.2f} units)",
        f"95% Interval Width Range               : {min_width:,.2f} (Jan 2018) to {max_width:,.2f} (Jun 2018)",
        "",
        "=== Business Insights & Operational Recommendations ===",
        "1. Trend & Seasonal Trajectory:",
        f"   - Total H1 2018 sales are projected at {fc_total:,.0f} units ({h1_yoy_pct:+.2f}% vs H1 2017's {prior_h1_total:,.0f}),",
        "     continuing the multi-year upward trajectory observed from 2013 (7.94M) through 2017 (10.73M).",
        f"   - Consistent with 2013-2017 seasonal indices (Jan 0.7226, Feb 0.7220, Jul 1.3002), winter demand remains",
        f"     subdued in {fc_low_dt.strftime('%B')} ({fc_low_val:,.0f}) before rebounding sharply in March and climbing",
        f"     toward {fc_high_dt.strftime('%B')} ({fc_high_val:,.0f}).",
        "2. Inventory Management & Purchasing Decisions:",
        "   - Keep Q1 winter inventory lean in Jan-Feb to reduce carrying costs and markdowns after December's dip.",
        "   - Begin ramping supplier purchase orders in February ahead of the sharp March spring inflection, and build",
        "     buffer stock in April-June ahead of the annual July peak.",
        "3. Workforce & Staffing Planning:",
        "   - Maintain baseline core staffing during the slower Jan-Feb winter trough.",
        "   - Schedule seasonal/part-time hiring and shift expansions starting in March and scaling through June-July.",
        "4. Budget Planning & Cash Flow:",
        "   - Align monthly revenue projections, working capital, and supplier payment schedules with the ~70%+ volume",
        "     expansion from Jan-Feb lows to June-July summer highs rather than flat monthly budgets.",
        "5. Reducing Overstocking & Stockouts via Uncertainty Bounds:",
        f"   - Use the 95% prediction interval widths ({min_width:,.0f} to {max_width:,.0f} units) to size safety stock:",
        "     hold extra safety inventory up to upper_95 for fast-moving items entering May-June, while avoiding",
        "     over-ordering above point forecasts during slower Jan-Feb months.",
        "",
        f"=== Refitted {primary_name} Model Summary (n=60) ===",
        str(fitted_model.summary()) if fitted_model is not None else "Model summary not applicable.",
    ]
    return "\n".join(lines)


def run_future_forecast(
    monthly_path: Path | str = DEFAULT_MONTHLY_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    viz_dir: Path | str = DEFAULT_VIZ_DIR,
    steps: int = DEFAULT_TEST_SIZE,
) -> tuple[pd.DataFrame, Path, Path]:
    """Select the primary model by training-only CV, refit it on all 60 observations, and save forecasts."""
    df = load_monthly_data(monthly_path)
    full_series = df["sales"].astype(float)

    _, _, results, _, _ = run_all_models_on_split(
        monthly_path=monthly_path,
        output_dir=output_dir,
        train_size=DEFAULT_TRAIN_SIZE,
        test_size=DEFAULT_TEST_SIZE,
    )
    primary_result = select_primary_model(results)
    forecast_df, fitted_model = generate_future_model_forecast(full_series, primary_result, steps=steps)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "future_forecast.csv"
    forecast_df.to_csv(csv_path, index=True, index_label="date")

    summary_text = build_future_forecast_summary(
        full_series,
        forecast_df,
        fitted_model,
        order=SELECTED_SARIMA_ORDER,
        seasonal_order=SELECTED_SARIMA_SEASONAL_ORDER,
        primary_result=primary_result,
    )
    summary_path = out_root / "future_forecast_summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    # Also keep outputs/forecast_summary.txt aligned with the project folder structure specification.
    (out_root / "forecast_summary.txt").write_text(summary_text, encoding="utf-8")

    plot_path = plot_future_six_month_forecast(
        full_series,
        forecast_df,
        output_path=Path(viz_dir) / "18_future_six_month_forecast.png",
        primary_name=primary_result.model_name,
    )
    return forecast_df, csv_path, plot_path


def main(
    monthly_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    future_only: bool = False,
) -> None:
    """CLI entry point for Phase 4 modeling or Phase 6 full-history future forecasting."""
    if future_only:
        forecast_df, csv_path, plot_path = run_future_forecast(
            monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
            output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        )
        print("Primary model: selected only by training-only chronological cross-validation RMSE")
        print("\nFuture Six-Month Forecast (Jan 2018 – Jun 2018):")
        print(forecast_df.round(2).to_string())
        print(f"\nSaved CSV: {csv_path}")
        print(f"Saved Plot: {plot_path}")
        return

    train_series, test_series, results, pred_df, comparison_df = run_all_models_on_split(
        monthly_path=monthly_path or DEFAULT_MONTHLY_PATH,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR,
    )
    print(f"Train: {train_series.index.min().strftime('%Y-%m-%d')} to {train_series.index.max().strftime('%Y-%m-%d')} (n={len(train_series)})")
    print(f"Test : {test_series.index.min().strftime('%Y-%m-%d')} to {test_series.index.max().strftime('%Y-%m-%d')} (n={len(test_series)})")
    print("\nModel Configurations:")
    for res in results:
        print(f"  - {res.model_name}: {res.config_summary}")
    print("\nSix-Month Test Predictions:")
    print(pred_df.round(2).to_string())
    print("\nTest Set Model Comparison:")
    print(comparison_df.to_string(index=False))
    best_row = comparison_df.loc[comparison_df["RMSE"].idxmin()]
    print(f"\nBest Model by Test RMSE: {best_row['Model']} (RMSE={best_row['RMSE']:,.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retail sales forecasting models and future predictions.")
    parser.add_argument(
        "--future",
        action="store_true",
        help="Select by training CV, refit the CV winner on all 60 months, and generate Jan-Jun 2018 forecast.",
    )
    args = parser.parse_args()
    main(future_only=args.future)
