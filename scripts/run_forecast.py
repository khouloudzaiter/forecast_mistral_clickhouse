"""Run the forecasting pipeline from the CLI (parity with ``main.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.forecast_pipeline import run_forecast_pipeline  # noqa: E402


def main() -> None:
    run_forecast_pipeline()


if __name__ == "__main__":
    main()
