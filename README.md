# M5 Timestral

Forecasting des ventes **M5** avec des baselines **StatsForecast** et le foundation
model **Timestral** (Mistral AI).

## Architecture

```
m5-timestral/
├── config/
│   └── settings.yaml              # Configuration (data, modèle, analyse)
├── data/
│   ├── raw/                       # Symlinks vers les CSV M5
│   └── processed/
│       └── plots/                 # Sortie des graphiques
├── src/m5_timestral/
│   ├── config.py                  # Chargement config (pydantic + yaml)
│   ├── data/
│   │   └── cleaning.py            # Data cleaning / préparation
│   ├── analysis/
│   │   └── plots.py               # Analyse + graphiques (EDA)
│   ├── models/
│   │   ├── statsforecast_models.py# Baselines (Naive, Seasonal, ARIMA...)
│   │   ├── timestral_model.py     # Wrapper Timestral
│   │   └── evaluate.py            # MAE / RMSE / sMAPE
│   └── utils/
│       └── logging.py
├── pipelines/
│   └── forecast_pipeline.py       # Orchestration de bout en bout
├── main.py                        # Point d'entrée (appelle la pipeline)
├── pyproject.toml
└── tests/
```

## Installation

```bash
# dépendances de base (StatsForecast baseline)
pip install -e .

# (optionnel) Timestral — foundation model zero-shot de Mistral AI
pip install "torch==2.2.2"                                    # dernier wheel macOS Intel
pip install --no-deps git+https://github.com/mistralai/timestral.git
pip install "huggingface_hub>=0.23,<1.0" "safetensors>=0.4"
```

> **Note macOS Intel :** PyTorch a arrêté de publier des wheels macOS x86_64
> après `torch 2.2.2`, alors que Timestral déclare `torch>=2.4`. En pratique le
> SDK fonctionne avec `torch 2.2.2` (installé avec `--no-deps` ci-dessus). Le
> wrapper échoue proprement et bascule sur les baselines si Timestral est absent.

## Utilisation

```bash
python main.py
```

La pipeline exécute dans l'ordre :

1. **Data cleaning** — chargement des CSV, mise en forme longue des ventes,
   construction des séries de prix ;
2. **Analyse** — moyenne glissante par magasin + grilles de séries par
   item / département / état / magasin ;
3. **Modèles** — baselines StatsForecast (Naive, HistoricAverage, WindowAverage,
   SeasonalNaive) + ARIMA/SARIMA sur un sous-ensemble ;
4. **Évaluation** — MAE / RMSE / sMAPE sur le hold-out de 28 jours + forecast
   Timestral (si disponible).

## Configuration

`config/settings.yaml` :

| Clé                     | Rôle                                             |
|-------------------------|--------------------------------------------------|
| `data.n_series`         | Nombre de séries à garder (0 = tout, ~30k)       |
| `data.history_length`   | Tronquer l'historique (jours, 0 = complet)       |
| `model.horizon`         | Horizon de prévision (jours, défaut 28)          |
| `model.timestral_checkpoint` | Checkpoint Timestral HF (5M/28M/123M/209M)   |
| `analysis.output_dir`   | Dossier de sortie des graphiques                 |
