"""Data cleaning and preparation for the M5 dataset."""

from __future__ import annotations

import pandas as pd

from m5_timestral.config import Settings
from m5_timestral.utils.logging import get_logger

logger = get_logger(__name__)

# Columns shared by every row of the wide sales tables (non day columns).
_SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def read_data(path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame."""
    return pd.read_csv(path)


def load_raw_data(settings: Settings) -> dict[str, pd.DataFrame]:
    """Load the raw M5 CSV files used by the forecasting pipeline.

    Only ``calendar`` and ``sales_train_validation`` are needed for the sales
    forecast. ``sell_prices`` is loaded on demand via :func:`build_sell_price_series`
    for price-forecasting use cases.
    """
    raw = settings.raw_dir
    return {
        "calendar": read_data(raw / settings.data.calendar_file),
        "sales_validation": read_data(raw / settings.data.sales_train_validation_file),
    }


def build_sell_price_series(
    sell_prices: pd.DataFrame, calendar: pd.DataFrame
) -> pd.DataFrame:
    """Merge sell prices with the calendar and shape a long time series.

    Produces a long DataFrame with ``unique_id``, ``ds`` and ``y`` (price).
    """
    df = sell_prices.merge(calendar, on="wm_yr_wk", how="inner")
    df["unique_id"] = df["item_id"].astype(str) + "_" + df["store_id"].astype(str)
    df["ds"] = pd.to_datetime(df["date"])
    df["y"] = df["sell_price"]
    return df[["unique_id", "ds", "y"]].drop_duplicates().sort_values(["unique_id", "ds"])


def transpose_sales(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Melt a wide sales table (``d_1``...``d_N`` columns) into long format.

    The resulting DataFrame keeps the metadata columns and adds ``date`` and ``y``
    (daily units sold) joined from the calendar.
    """
    d_cols = [c for c in df.columns if c.startswith("d_")]
    id_cols = [c for c in _SALES_ID_COLS if c in df.columns]
    long_df = df.melt(
        id_vars=id_cols,
        value_vars=d_cols,
        var_name="d",
        value_name="y",
    )
    calendar_map = calendar[["d", "date"]].copy()
    calendar_map["date"] = pd.to_datetime(calendar_map["date"])
    return long_df.merge(calendar_map, on="d", how="inner")


def prepare_forecast_data(
    sales_long: pd.DataFrame, settings: Settings
) -> pd.DataFrame:
    """Shape the long sales table into ``(unique_id, ds, y)`` for forecasting.

    Optionally subsample the number of item-store series (``n_series``) and
    truncate the history (``history_length``).
    """
    df = sales_long[["id", "date", "y"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"id": "unique_id", "date": "ds"})

    unique_ids = sorted(df["unique_id"].unique())
    n_series = settings.data.n_series
    if n_series and n_series > 0:
        unique_ids = unique_ids[:n_series]
        df = df[df["unique_id"].isin(unique_ids)]

    history_length = settings.data.history_length
    if history_length and history_length > 0:
        cutoff = df["ds"].max() - pd.Timedelta(days=history_length)
        df = df[df["ds"] > cutoff]

    df = df.groupby(["unique_id", "ds"], as_index=False)["y"].sum()
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame, horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test keeping the last ``horizon`` days as the test set."""
    test = df.groupby("unique_id").tail(horizon)
    train = df.drop(test.index).reset_index(drop=True)
    return train, test


def aggregate_by(df: pd.DataFrame, level: str) -> pd.DataFrame:
    """Aggregate daily sales by a metadata level (store, item, dept, state)."""
    out = (
        df.groupby([level, "date"], as_index=False)["y"]
        .sum()
        .rename(columns={level: "unique_id", "date": "ds"})
    )
    out["ds"] = pd.to_datetime(out["ds"])
    return out
