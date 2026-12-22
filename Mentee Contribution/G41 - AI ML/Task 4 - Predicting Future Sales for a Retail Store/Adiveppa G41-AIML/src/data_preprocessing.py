"""Data loading, validation, and monthly aggregation for retail sales forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

REQUIRED_COLUMNS = ("date", "store", "item", "sales")
DEFAULT_RAW_PATH = Path("dataset/train.csv")
DEFAULT_MONTHLY_PATH = Path("dataset/monthly_sales.csv")


@dataclass(frozen=True)
class DataQualityReport:
    """Summary of raw dataset checks performed prior to monthly aggregation."""

    shape: tuple[int, int]
    dtypes: Dict[str, str]
    missing_values: Dict[str, int]
    exact_duplicates: int
    key_duplicates: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    unique_dates: int
    unique_stores: int
    unique_items: int
    missing_months_count: int
    monthly_observations: int


def load_raw_data(file_path: Path | str = DEFAULT_RAW_PATH) -> pd.DataFrame:
    """Load the raw daily retail sales CSV and validate required schema.

    Args:
        file_path: Path to the raw CSV file (e.g. ``dataset/train.csv``).

    Returns:
        DataFrame with parsed ``date`` column sorted chronologically.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If the CSV is empty, missing required columns, or has invalid dates.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. Please place train.csv in '{path.parent}'."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Raw dataset at '{path}' is empty.") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Raw dataset at '{path}' contains zero rows.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Raw dataset is missing required columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.copy()
    try:
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError):
        # Fall back to flexible parsing if date strings vary in format.
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        if df["date"].isna().any():
            invalid_count = int(df["date"].isna().sum())
            raise ValueError(f"Found {invalid_count} unparseable date values in '{path}'.")

    return df


def handle_missing_and_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, int]]:
    """Inspect and clean missing values and duplicate rows without altering source files.

    Args:
        df: Raw daily sales DataFrame with parsed ``date`` column.

    Returns:
        Tuple of (cleaned DataFrame sorted chronologically, quality counts dict).

    Raises:
        ValueError: If missing values exist in critical columns after validation.
    """
    cleaned = df.copy()
    missing_counts = {col: int(cleaned[col].isna().sum()) for col in REQUIRED_COLUMNS}
    total_missing = sum(missing_counts.values())

    if total_missing > 0:
        # Drop rows missing critical identifiers/targets only if unavoidable, and validate numeric sales.
        cleaned = cleaned.dropna(subset=list(REQUIRED_COLUMNS)).copy()
        if cleaned.empty:
            raise ValueError("All rows contained missing values in required columns.")

    exact_dups = int(cleaned.duplicated().sum())
    if exact_dups > 0:
        cleaned = cleaned.drop_duplicates().copy()

    key_dups = int(cleaned.duplicated(subset=["date", "store", "item"]).sum())
    if key_dups > 0:
        # Aggregate conflicting duplicate (date, store, item) entries by summing sales.
        cleaned = (
            cleaned.groupby(["date", "store", "item"], as_index=False)["sales"]
            .sum()
        )

    cleaned["sales"] = pd.to_numeric(cleaned["sales"], errors="raise")
    cleaned = cleaned.sort_values(["date", "store", "item"]).reset_index(drop=True)

    counts = {
        "exact_duplicates": exact_dups,
        "key_duplicates": key_dups,
        "total_missing": total_missing,
    }
    return cleaned, counts


def aggregate_to_monthly_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Aggregate daily store-item sales into a continuous Month-Start (MS) series.

    Args:
        df: Cleaned daily DataFrame sorted chronologically.

    Returns:
        Tuple of (monthly DataFrame indexed by ``date`` with ``MS`` frequency,
        count of missing monthly periods detected prior to handling).

    Raises:
        ValueError: If the resulting monthly series is empty or contains invalid values.
    """
    if df.empty:
        raise ValueError("Cannot aggregate an empty DataFrame to monthly sales.")

    # Use explicit Month periods first so missing months appear as NaN rather than silent zeros.
    monthly_period = df.groupby(df["date"].dt.to_period("M"))["sales"].sum()
    full_period_index = pd.period_range(
        start=monthly_period.index.min(),
        end=monthly_period.index.max(),
        freq="M",
    )
    monthly_period = monthly_period.reindex(full_period_index)

    missing_months_count = int(monthly_period.isna().sum())
    if missing_months_count > 0:
        # Linearly interpolate internal gaps if any monthly period has no observations.
        monthly_period = monthly_period.interpolate(method="linear")

    monthly_df = monthly_period.to_frame(name="sales")
    monthly_df.index = monthly_df.index.to_timestamp(how="start")
    monthly_df.index.name = "date"
    monthly_df = monthly_df.asfreq("MS")

    if monthly_df["sales"].isna().any():
        raise ValueError("Monthly sales series still contains NaN values after handling.")

    # Preserve integer total when all daily sales are exact integers and no interpolation occurred.
    if missing_months_count == 0 and pd.api.types.is_integer_dtype(df["sales"]):
        monthly_df["sales"] = monthly_df["sales"].astype("int64")

    return monthly_df, missing_months_count


def save_monthly_sales(
    monthly_df: pd.DataFrame,
    output_path: Path | str = DEFAULT_MONTHLY_PATH,
) -> Path:
    """Save the monthly time series DataFrame to CSV with ``date`` index.

    Args:
        monthly_df: Monthly sales DataFrame indexed by Month-Start datetime.
        output_path: Destination CSV path.

    Returns:
        Resolved Path to the written CSV file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    monthly_df.to_csv(path, index=True, index_label="date")
    return path


def load_monthly_data(file_path: Path | str = DEFAULT_MONTHLY_PATH) -> pd.DataFrame:
    """Load the preprocessed monthly sales CSV with an MS-frequency DatetimeIndex.

    Args:
        file_path: Path to ``monthly_sales.csv``.

    Returns:
        DataFrame indexed by ``date`` (``DatetimeIndex``, freq ``MS``) with column ``sales``.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If schema or monthly continuity checks fail.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Monthly sales dataset not found at '{path}'.")

    df = pd.read_csv(path, parse_dates=["date"])
    if "date" not in df.columns or "sales" not in df.columns:
        raise ValueError(f"Expected columns ['date', 'sales'] in '{path}', got {list(df.columns)}.")

    df = df.sort_values("date").set_index("date")
    df = df.asfreq("MS")
    if df["sales"].isna().any():
        raise ValueError(f"Monthly series in '{path}' has missing monthly periods.")

    return df


def run_preprocessing(
    raw_path: Path | str = DEFAULT_RAW_PATH,
    output_path: Path | str = DEFAULT_MONTHLY_PATH,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Execute the full preprocessing pipeline from daily CSV to monthly CSV.

    Args:
        raw_path: Path to the raw daily dataset (``dataset/train.csv``).
        output_path: Destination path for ``dataset/monthly_sales.csv``.

    Returns:
        Tuple of (monthly sales DataFrame, DataQualityReport).
    """
    raw_df = load_raw_data(raw_path)
    raw_shape = raw_df.shape
    raw_dtypes = {col: str(dtype) for col, dtype in raw_df.dtypes.items()}
    raw_missing = {col: int(raw_df[col].isna().sum()) for col in REQUIRED_COLUMNS}

    cleaned_df, dup_counts = handle_missing_and_duplicates(raw_df)
    monthly_df, missing_months = aggregate_to_monthly_sales(cleaned_df)
    save_monthly_sales(monthly_df, output_path)

    report = DataQualityReport(
        shape=raw_shape,
        dtypes=raw_dtypes,
        missing_values=raw_missing,
        exact_duplicates=dup_counts["exact_duplicates"],
        key_duplicates=dup_counts["key_duplicates"],
        date_min=cleaned_df["date"].min(),
        date_max=cleaned_df["date"].max(),
        unique_dates=int(cleaned_df["date"].nunique()),
        unique_stores=int(cleaned_df["store"].nunique()),
        unique_items=int(cleaned_df["item"].nunique()),
        missing_months_count=missing_months,
        monthly_observations=len(monthly_df),
    )
    return monthly_df, report


def format_quality_report(report: DataQualityReport) -> str:
    """Format a DataQualityReport into a readable multi-line summary."""
    lines = [
        "=== Raw Dataset Quality Report ===",
        f"Shape: {report.shape[0]:,} rows x {report.shape[1]} columns",
        f"Data types: {report.dtypes}",
        f"Missing values: {report.missing_values}",
        f"Exact duplicate rows: {report.exact_duplicates}",
        f"Duplicate (date, store, item) keys: {report.key_duplicates}",
        f"Date range: {report.date_min.strftime('%Y-%m-%d')} to {report.date_max.strftime('%Y-%m-%d')}",
        f"Unique dates: {report.unique_dates:,} | Stores: {report.unique_stores} | Items: {report.unique_items}",
        f"Missing monthly periods detected: {report.missing_months_count}",
        f"Monthly observations generated (MS): {report.monthly_observations}",
    ]
    return "\n".join(lines)


def main(
    raw_path: Optional[str] = None,
    output_path: Optional[str] = None,
) -> None:
    """CLI entry point for preprocessing daily sales into monthly sales."""
    monthly_df, report = run_preprocessing(
        raw_path=raw_path or DEFAULT_RAW_PATH,
        output_path=output_path or DEFAULT_MONTHLY_PATH,
    )
    print(format_quality_report(report))
    print("\n=== Monthly Dataset Summary ===")
    print(f"Monthly shape: {monthly_df.shape}")
    print(f"Index frequency: {monthly_df.index.freqstr}")
    print(f"Total sales sum: {monthly_df['sales'].sum():,}")
    print("\nFirst 5 monthly observations:")
    print(monthly_df.head())
    print("\nLast 5 monthly observations:")
    print(monthly_df.tail())


if __name__ == "__main__":
    main()
