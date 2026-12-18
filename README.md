# Delhi PM2.5 forecast

Forecasts the daily average PM2.5 in Delhi for the next 7 days, with a calibrated range. The final model is an equal-weight ensemble of gradient boosting (LightGBM), a small neural network (PyTorch) and a dynamic harmonic regression.

## Install

Python 3.12:

```
pip install -r requirements.txt
```

## Run

The scripts read input tables from `data/processed/`. This repository does not include the data. Sources: CPCB station data (through OpenAQ and public mirrors) and Open-Meteo weather.

Fit one model at a first origin and forecast forward, 1 to 7 days ahead:

```
python -I src/run_ml.py <gbm|mlp|dhr|naive> --root <folder with data/processed> --out <output folder> --first 2026-12-15
```

Input tables for `run_ml.py`: `target_core_daily.parquet`, `weather_obs_daily.parquet`, `weather_fc_daily_jma_seamless.parquet`.

## Files

| File | Purpose |
|---|---|
| `src/pm25bt.py` | Backtest framework (no look-ahead), benchmarks, scores |
| `src/pm25stat.py` | Statistical models: TSLM, ETS, STL + ETS, ARIMA, DHR |
| `src/gbm3c.py` | GBM model |
| `src/c3nn_models.py`, `src/ml_common.py` | MLP model and shared features |
| `src/run_ml.py` | Fit once, roll forward |
| `src/build_*.py` | Data tables from raw files |

## More

- Method, results and limits: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Daily report data: [hippomasters/delhi-pm25-data](https://github.com/hippomasters/delhi-pm25-data)

## License

MIT. See [LICENSE](LICENSE).
