"""End-to-end forecasting pipeline for the M5 dataset."""

from __future__ import annotations

import pandas as pd

from m5_timestral.analysis.plots import plot_rolling_sales_by_store, plot_series_grid
from m5_timestral.config import Settings, load_settings
from m5_timestral.data.cleaning import (
    aggregate_by,
    load_raw_data,
    prepare_forecast_data,
    split_train_test,
    transpose_sales,
)
from m5_timestral.models.evaluate import evaluate_all_models
from m5_timestral.models.statsforecast_models import (
    advanced_models,
    baseline_models,
    fit_predict,
)
from m5_timestral.models.timestral_model import TimestralForecaster
from m5_timestral.utils.logging import get_logger

logger = get_logger(__name__)


def run_forecast_pipeline(settings: Settings | None = None) -> dict:
    settings = settings or load_settings()
    logger.info("=" * 60)
    logger.info("M5 Timestral - forecasting pipeline")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Data cleaning
    # ------------------------------------------------------------------
    logger.info("[1/4] Loading raw data")
    raw = load_raw_data(settings)

    logger.info("[1/4] Transposing sales into long format")
    sales_long = transpose_sales(raw["sales_validation"], raw["calendar"])

    logger.info("[1/4] Preparing forecast data")
    forecast_df = prepare_forecast_data(sales_long, settings)
    n_series = forecast_df["unique_id"].nunique()
    logger.info(f"[1/4] Forecast dataset ready: {len(forecast_df):,} rows, {n_series} series")

    # ------------------------------------------------------------------
    # 2. Data analysis (plots)
    # ------------------------------------------------------------------
    logger.info("[2/4] Generating EDA plots")
    plots: dict[str, str] = {}
    plots["rolling_store"] = str(plot_rolling_sales_by_store(sales_long, settings.plot_dir))
    for level in ("item", "dept", "state", "store"):
        agg = aggregate_by(sales_long, f"{level}_id")
        plots[f"series_{level}"] = str(
            plot_series_grid(agg, title=f"daily_sales_by_{level}", plot_dir=settings.plot_dir)
        )

    # ------------------------------------------------------------------
    # 3. Models
    # ------------------------------------------------------------------
    horizon = settings.model.horizon
    freq = settings.model.freq
    train, test = split_train_test(forecast_df, horizon)
    logger.info(f"[3/4] Train/test split: {len(train):,} train, {len(test):,} test rows")

    logger.info("[3/4] Fitting StatsForecast baseline models")
    baseline_preds = fit_predict(train, horizon, freq, models=baseline_models())

    # ARIMA / SARIMA are expensive: demo on a tiny subset with a short history.
    arima_ids = train["unique_id"].unique()[:2]
    small_train = train[train["unique_id"].isin(arima_ids)]
    small_train = small_train[small_train["ds"] > small_train["ds"].max() - pd.Timedelta(days=90)]
    logger.info("[3/4] Fitting ARIMA/SARIMA on 2 series (last 90 days)")
    arima_preds = fit_predict(small_train, horizon, freq, models=advanced_models())
    small_test = test[test["unique_id"].isin(arima_ids)]

    # ------------------------------------------------------------------
    # 4. Evaluation
    # ------------------------------------------------------------------
    logger.info("[4/4] Evaluating models")
    evaluation = evaluate_all_models(test, baseline_preds)
    logger.info(f"Baseline models (MAE/RMSE/sMAPE):\n{evaluation.to_string()}")
    arima_evaluation = evaluate_all_models(small_test, arima_preds)
    logger.info(f"ARIMA/SARIMA models (MAE/RMSE/sMAPE):\n{arima_evaluation.to_string()}")

    plots["forecast"] = str(
        plot_series_grid(
            train,
            title="forecast_baseline",
            plot_dir=settings.plot_dir,
            forecasts_df=baseline_preds,
            max_insample_length=56,
            max_ids=8,
        )
    )

    # Timestral (zero-shot foundation model)
    timestral_eval = _run_timestral(settings, train, test, horizon, freq, plots)

    return {
        "n_series": n_series,
        "horizon": horizon,
        "train_rows": len(train),
        "test_rows": len(test),
        "evaluation": evaluation,
        "arima_evaluation": arima_evaluation,
        "timestral": timestral_eval,
        "plots": plots,
    }


def _run_timestral(
    settings: Settings,
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon: int,
    freq: str,
    plots: dict,
) -> dict | None:
    logger.info("[4/4] Attempting Timestral zero-shot forecast")
    if not TimestralForecaster.is_available():
        logger.warning(
            "Timestral SDK not available. Install with: "
            "pip install git+https://github.com/mistralai/timestral.git "
            "(requires torch). Skipping Timestral."
        )
        return None

    model = TimestralForecaster(settings)
    try:
        timestral_train = train[train["unique_id"].isin(train["unique_id"].unique()[:3])]
        timestral_preds = model.forecast(timestral_train, horizon)
        from m5_timestral.models.evaluate import evaluate_all_models

        timestral_eval = evaluate_all_models(test, timestral_preds)
        logger.info(f"\n{timestral_eval.to_string()}")
        plots["timestral_forecast"] = str(
            plot_series_grid(
                timestral_train,
                title="forecast_timestral",
                plot_dir=settings.plot_dir,
                forecasts_df=timestral_preds,
                max_insample_length=56,
                max_ids=3,
            )
        )
        return timestral_eval.to_dict("records")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Timestral forecast failed: {exc}")
        return None
