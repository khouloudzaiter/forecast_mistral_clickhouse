"""Timestral zero-shot forecaster wrapper.

Timestral is a family of time-series foundation models from Mistral AI
(https://github.com/mistralai/timestral). The SDK officially requires
``torch>=2.4``; on Intel macOS (where PyTorch stops at 2.2.2) it still runs
when installed with ``--no-deps``. This wrapper fails gracefully when the SDK
is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from m5_timestral.config import Settings
from m5_timestral.utils.logging import get_logger

logger = get_logger(__name__)


class TimestralForecaster:
    """Thin wrapper around the official ``timestral.TimestralForecaster``.

    Keeps the ``fit``/``forecast`` interface used across the pipeline while
    adapting to the SDK's ``forecast(context, prediction_length)`` API.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.checkpoint = settings.model.timestral_checkpoint
        self.device = settings.model.device
        self._model = None

    @staticmethod
    def is_available() -> bool:
        try:
            import torch  # noqa: F401
            import timestral  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from timestral import TimestralForecaster as _Timestral

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = _Timestral.from_pretrained(self.checkpoint, device=device)
        except ImportError as exc:
            raise RuntimeError(
                "Timestral SDK not installed. Run: "
                "pip install git+https://github.com/mistralai/timestral.git "
                "(see README for the Intel-macOS setup)."
            ) from exc

    def fit(self, df: pd.DataFrame) -> None:
        self._ensure_model()

    def forecast(self, df: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
        self._ensure_model()
        horizon = horizon or self.settings.model.horizon
        rows: list[dict] = []
        for unique_id, group in df.groupby("unique_id"):
            group = group.sort_values("ds")
            context = group["y"].to_numpy(dtype=float)
            if context.size == 0:
                continue
            forecast = self._model.forecast(context, prediction_length=horizon)
            median = np.asarray(forecast.median).ravel()
            last_ds = group["ds"].max()
            freq = pd.infer_freq(group["ds"]) or self.settings.model.freq
            future = pd.date_range(last_ds, periods=horizon + 1, freq=freq)[1:]
            for ds, value in zip(future, median):
                rows.append(
                    {
                        "unique_id": unique_id,
                        "ds": ds,
                        "Timestral": float(value),
                    }
                )
        return pd.DataFrame(rows)

    def save(self, path: str | Path) -> None:
        self._ensure_model()
        Path(path).mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(path)

    def load(self, path: str | Path) -> None:
        from timestral import TimestralForecaster as _Timestral

        self._model = _Timestral.from_pretrained(str(path), device=self.device)
