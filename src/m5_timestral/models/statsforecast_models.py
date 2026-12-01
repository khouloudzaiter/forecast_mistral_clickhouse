"""StatsForecast baseline models (Naive, seasonal, ARIMA...)."""

from __future__ import annotations

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoARIMA,
    HistoricAverage,
    Naive,
    SeasonalNaive,
    WindowAverage,
)

from m5_timestral.config import Settings
from m5_timestral.utils.logging import get_logger

logger = get_logger(__name__)


def baseline_models() -> list:
    return [
        Naive(),
        HistoricAverage(),
        WindowAverage(window_size=28),
        SeasonalNaive(season_length=28),
    ]


def advanced_models() -> list:
    return [
        AutoARIMA(seasonal=False, alias="ARIMA"),
        AutoARIMA(season_length=28, alias="SARIMA"),
    ]


def fit_predict(
    train: pd.DataFrame,
    horizon: int,
    freq: str,
    models: list | None = None,
) -> pd.DataFrame:
    """Fit StatsForecast models on ``train`` and predict ``horizon`` steps ahead."""
    models = models or baseline_models()
    sf = StatsForecast(models=models, freq=freq)
    sf.fit(train)
    preds = sf.predict(h=horizon)
    return preds


def cross_validate(
    df: pd.DataFrame,
    horizon: int,
    freq: str,
    models: list | None = None,
    n_windows: int = 5,
    step_size: int | None = None,
    refit: bool = True,
) -> pd.DataFrame:
    models = models or baseline_models()
    sf = StatsForecast(models=models, freq=freq)
    return sf.cross_validation(
        h=horizon,
        df=df,
        n_windows=n_windows,
        step_size=step_size or horizon,
        refit=refit,
    )
