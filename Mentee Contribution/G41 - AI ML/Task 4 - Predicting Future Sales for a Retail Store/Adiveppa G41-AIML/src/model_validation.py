"""Chronological splitting, evaluation metrics, and expanding-window validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

DEFAULT_TRAIN_SIZE = 54
DEFAULT_TEST_SIZE = 6


@dataclass(frozen=True)
class ValidationFold:
    """Represents one chronological train/validation fold strictly inside training data."""

    fold_id: int
    train: pd.Series
    val: pd.Series


def chronological_train_test_split(
    df: pd.DataFrame,
    train_size: int = DEFAULT_TRAIN_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
    target_col: str = "sales",
) -> tuple[pd.Series, pd.Series]:
    """Split a chronologically ordered DataFrame without shuffling.

    Args:
        df: Monthly sales DataFrame indexed by Month-Start datetime.
        train_size: Number of initial observations for training (default 54).
        test_size: Number of final observations for testing (default 6).
        target_col: Target column name.

    Returns:
        Tuple of ``(train_series, test_series)``.

    Raises:
        ValueError: If length or chronological ordering constraints fail.
    """
    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not found in DataFrame.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Dataset index must be sorted chronologically before splitting.")

    expected_min_len = train_size + test_size
    if len(df) < expected_min_len:
        raise ValueError(
            f"Dataset has {len(df)} rows, fewer than required {expected_min_len} "
            f"(train={train_size}, test={test_size})."
        )

    series = df[target_col].astype(float)
    train_series = series.iloc[:train_size].copy()
    test_series = series.iloc[train_size : train_size + test_size].copy()

    if len(train_series) != train_size or len(test_series) != test_size:
        raise ValueError("Train/test split sizes do not match requested dimensions.")
    if train_series.index.max() >= test_series.index.min():
        raise ValueError("Data leakage check failed: training dates overlap or exceed test dates.")

    return train_series, test_series


def generate_expanding_cv_folds(
    train_series: pd.Series,
    horizon: int = DEFAULT_TEST_SIZE,
    min_train_size: int = 36,
) -> List[ValidationFold]:
    """Create chronological expanding-window validation folds strictly within training data.

    With ``train_size=54``, ``horizon=6``, and ``min_train_size=36``, this produces 3 folds:
      - Fold 1: train [0:36] -> validate [36:42]
      - Fold 2: train [0:42] -> validate [42:48]
      - Fold 3: train [0:48] -> validate [48:54]
    """
    if len(train_series) < min_train_size + horizon:
        raise ValueError(
            f"Training series length ({len(train_series)}) is too short for "
            f"min_train_size={min_train_size} and horizon={horizon}."
        )

    folds: List[ValidationFold] = []
    fold_id = 1
    cutoff = min_train_size
    while cutoff + horizon <= len(train_series):
        fold_train = train_series.iloc[:cutoff].copy()
        fold_val = train_series.iloc[cutoff : cutoff + horizon].copy()
        folds.append(ValidationFold(fold_id=fold_id, train=fold_train, val=fold_val))
        fold_id += 1
        cutoff += horizon

    return folds


def calculate_mae(y_true: Sequence[float] | pd.Series, y_pred: Sequence[float] | pd.Series) -> float:
    """Compute Mean Absolute Error (MAE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    _validate_prediction_arrays(y_t, y_p)
    return float(mean_absolute_error(y_t, y_p))


def calculate_rmse(y_true: Sequence[float] | pd.Series, y_pred: Sequence[float] | pd.Series) -> float:
    """Compute Root Mean Squared Error (RMSE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    _validate_prediction_arrays(y_t, y_p)
    return float(np.sqrt(mean_squared_error(y_t, y_p)))


def calculate_mape(y_true: Sequence[float] | pd.Series, y_pred: Sequence[float] | pd.Series) -> float:
    """Compute Mean Absolute Percentage Error (MAPE %) only when all actuals are nonzero."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    _validate_prediction_arrays(y_t, y_p)
    if np.any(y_t == 0):
        raise ValueError("Cannot compute MAPE when actual values contain zero.")
    return float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0)


def _validate_prediction_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Verify matching shapes and absence of NaN or infinite values."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}.")
    if y_true.size == 0:
        raise ValueError("Evaluation arrays cannot be empty.")
    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        raise ValueError("Evaluation arrays contain NaN or infinite values.")


def evaluate_forecast(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> Dict[str, float]:
    """Compute MAE, RMSE, and MAPE (%) for aligned actual vs predicted series."""
    if not y_true.index.equals(y_pred.index):
        raise ValueError("Actual and predicted series indices must match exactly.")

    mae = calculate_mae(y_true.values, y_pred.values)
    rmse = calculate_rmse(y_true.values, y_pred.values)
    mape = calculate_mape(y_true.values, y_pred.values) if np.all(y_true.values != 0) else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape}


def evaluate_candidate_cv(
    folds: List[ValidationFold],
    fit_predict_fn: Callable[[pd.Series, int], pd.Series],
) -> Tuple[bool, float, List[float]]:
    """Run expanding-window CV for a candidate configuration using validation RMSE.

    Args:
        folds: Precomputed chronological ValidationFold objects inside training data.
        fit_predict_fn: Callable ``(fold_train, steps) -> forecast_series``.

    Returns:
        Tuple of ``(success, mean_val_rmse, per_fold_rmses)``.
    """
    fold_rmses: List[float] = []
    for fold in folds:
        try:
            preds = fit_predict_fn(fold.train, len(fold.val))
            if len(preds) != len(fold.val) or not np.all(np.isfinite(preds.values)):
                return False, float("inf"), []
            fold_rmse = calculate_rmse(fold.val.values, preds.values)
            fold_rmses.append(fold_rmse)
        except Exception:
            return False, float("inf"), []

    return True, float(np.mean(fold_rmses)), fold_rmses
