"""Exploratory data analysis and visualisation helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-friendly backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from m5_timestral.utils.logging import get_logger

logger = get_logger(__name__)


def plot_rolling_sales_by_store(sales_long: pd.DataFrame, plot_dir: Path) -> Path:
    """90-day rolling average of total daily sales, one line per store."""
    daily = (
        sales_long.groupby(["store_id", "date"], as_index=False)["y"].sum()
    )
    daily["date"] = pd.to_datetime(daily["date"])

    fig = go.Figure()
    for store, group in daily.groupby("store_id"):
        group = group.sort_values("date")
        rolling = group["y"].rolling(90, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=group["date"],
                y=rolling,
                mode="lines",
                name=str(store),
            )
        )
    fig.update_layout(
        title="Rolling Average Sales vs. Time (per store)",
        xaxis_title="Time",
        yaxis_title="Sales (90-day rolling mean)",
        template="plotly_white",
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    out = plot_dir / "rolling_sales_by_store.png"
    fig.write_image(out, width=1200, height=600)
    logger.info(f"Plot saved: {out}")
    return out


def _series_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a DataFrame to the (unique_id, ds, y) schema expected by plot_series."""
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    return df


def plot_series_grid(
    df: pd.DataFrame,
    title: str,
    plot_dir: Path,
    forecasts_df: pd.DataFrame | None = None,
    max_insample_length: int | None = None,
    max_ids: int = 12,
) -> Path:
    """Plot a grid of series (and optionally their forecasts) using utilsforecast."""
    from utilsforecast.plotting import plot_series

    data = _series_df(df)
    ids = data["unique_id"].unique()[:max_ids] if max_ids else data["unique_id"].unique()
    data = data[data["unique_id"].isin(ids)]
    if forecasts_df is not None:
        forecasts_df = forecasts_df[forecasts_df["unique_id"].isin(ids)]

    fig = plot_series(
        df=data,
        forecasts_df=forecasts_df,
        ids=list(ids),
        plot_random=False,
        max_ids=len(ids),
        max_insample_length=max_insample_length,
        engine="matplotlib",
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    safe_title = "".join(c if c.isalnum() else "_" for c in title.lower())
    out = plot_dir / f"{safe_title}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close("all")
    logger.info(f"Plot saved: {out}")
    return out
