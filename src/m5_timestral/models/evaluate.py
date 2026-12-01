"""Forecast evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denominator = np.where(denominator == 0, 1e-8, denominator)
    return float(np.mean(np.abs(y_true - y_pred) / denominator) * 100.0)


def evaluate_forecast(test: pd.DataFrame, preds: pd.DataFrame, model_col: str) -> dict[str, float]:
    """Evaluate a single forecast column against the held-out test set."""
    merged = test.merge(
        preds[["unique_id", "ds", model_col]], on=["unique_id", "ds"], how="inner"
    )
    if merged.empty:
        return {"mae": float("nan"), "rmse": float("nan"), "smape": float("nan")}
    y_true = merged["y"].to_numpy(dtype=float)
    y_pred = merged[model_col].to_numpy(dtype=float)
    return {
        "mae": _mae(y_true, y_pred),
        "rmse": _rmse(y_true, y_pred),
        "smape": _smape(y_true, y_pred),
    }


def evaluate_all_models(test: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Evaluate every forecast column present in ``preds`` and return a table."""
    model_cols = [c for c in preds.columns if c not in ("unique_id", "ds")]
    rows: list[dict] = []
    for col in model_cols:
        metrics = evaluate_forecast(test, preds, col)
        rows.append({"model": col, **metrics})
    return pd.DataFrame(rows).sort_values("mae")
