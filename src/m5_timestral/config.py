from pathlib import Path

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DataConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    sell_prices_file: str = "sell_prices.csv"
    calendar_file: str = "calendar.csv"
    sales_train_validation_file: str = "sales_train_validation.csv"
    sales_train_evaluation_file: str = "sales_train_evaluation.csv"
    n_series: int = 0
    history_length: int = 0


class ModelConfig(BaseModel):
    name: str = "timestral"
    timestral_checkpoint: str = "mistralai/Timestral-5M"
    device: str = "auto"
    horizon: int = 28
    freq: str = "D"
    artifacts_dir: str = "artifacts"


class AnalysisConfig(BaseModel):
    output_dir: str = "data/processed/plots"
    plot_format: str = "png"


class Settings(BaseModel):
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    analysis: AnalysisConfig = AnalysisConfig()

    @property
    def raw_dir(self) -> Path:
        return self._resolve(self.data.raw_dir)

    @property
    def processed_dir(self) -> Path:
        return self._resolve(self.data.processed_dir)

    @property
    def plot_dir(self) -> Path:
        return self._resolve(self.analysis.output_dir)

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings(path: str | Path | None = None) -> Settings:
    config_path = (
        Path(path) if path else PROJECT_ROOT / "config" / "settings.yaml"
    )
    raw: dict = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text()) or {}
    return Settings.model_validate(raw)
