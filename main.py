"""Main entry point for the M5 Timestral forecasting project.

Runs the full pipeline: data cleaning -> analysis -> models -> evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from m5_timestral.utils.logging import get_logger
from pipelines.forecast_pipeline import run_forecast_pipeline

logger = get_logger(__name__)


def main() -> None:
    result = run_forecast_pipeline()

    logger.info("=" * 60)
    logger.info("Pipeline finished")
    logger.info(f"  series    : {result['n_series']}")
    logger.info(f"  horizon   : {result['horizon']} days")
    logger.info(f"  train/test: {result['train_rows']:,} / {result['test_rows']:,} rows")
    logger.info("  plots     :")
    for name, path in result["plots"].items():
        logger.info(f"    - {name}: {path}")
    if result["timestral"] is None:
        logger.info("  Timestral : skipped (SDK unavailable on this machine)")
    else:
        logger.info("  Timestral : forecast generated and evaluated")


if __name__ == "__main__":
    main()
