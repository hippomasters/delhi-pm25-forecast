![Delhi PM2.5 Forecast](docs/img/banner.svg)

Every winter, Delhi's air reaches Very poor or Severe levels on most days. This project forecasts the daily PM2.5 level for the next 7 days, so people can plan around the worst days.

![Example forecast](docs/img/forecast_example.svg)

## What it does

- Gets new PM2.5 data from 25 CPCB monitoring stations and new weather data every day.
- Forecasts the daily average PM2.5 for each of the next 7 days, with a likely range.
- Publishes the forecast as data tables in [`report/`](report/). A Power BI report reads them.

## How it works

![How it works](docs/img/pipeline.svg)

| Part | Method |
|---|---|
| Data | Hourly PM2.5 from CPCB stations (2018–2026), cleaned for stuck and capped sensor values. Observed weather (ERA5) and weather forecasts (JMA, through Open-Meteo). |
| Models | **GBM** (LightGBM), **MLP** (PyTorch) and **DHR** (dynamic harmonic regression), each trained on Delhi data. |
| Ensemble | The three forecasts are averaged. Conformal calibration sets the likely range. |
| Testing | Rolling-origin backtest over 2022–2026 with 11,620 forecasts. Each forecast uses only data available on its day. |

## Results

- **33 % lower forecast error** than a last-value forecast (CRPS, 2022–2026 backtest).
- Better in each of the 4 winters tested.
- The 90 % range contains the actual value 91 % of the time.

Full method and results: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Use the daily forecast

The newest forecast is in [`report/forecast.csv`](report/forecast.csv). It changes every day.

```python
import pandas as pd
url = "https://raw.githubusercontent.com/hippomasters/delhi-pm25-forecast/main/report/forecast.csv"
print(pd.read_csv(url)[["Date", "PM25"]])
```

| File | Content |
|---|---|
| `report/forecast.csv` | Forecast for the next 7 days (µg/m³) and the usual range for each date |
| `report/city_daily.csv` | Delhi daily average, last 90 days |
| `report/stations.csv` | Each station on the newest complete day, with coordinates |
| `report/station_daily.csv` | Each station, last 30 days |

## Run the model

Install (Python 3.12):

```
pip install -r requirements.txt
```

The model reads three tables from `<root>/data/processed/`. They are not in this repository. Each table has one row per day (index `date_ist`):

| Table | Columns |
|---|---|
| `target_core_daily.parquet` | `flat_6`: daily PM2.5 average of the 25 stations (µg/m³) |
| `weather_obs_daily.parquet` | `t2m`, `rh`, `ws`, `u`, `v`, `sp`, `precip`, `wd`: observed daily weather |
| `weather_fc_daily_jma_seamless.parquet` | `<var>_L1` … `<var>_L7`: weather forecast for that day, made 1–7 days before |

Fit one model at a first origin and forecast forward:

```
python -I src/run_ml.py gbm --root <root> --out out --first 2026-12-15
```

Models: `gbm`, `mlp`, `dhr`, `naive`. Output in `out/`: `holdout_fc_<model>.parquet` (point forecast and 19 quantiles for each origin and horizon) and a run-info JSON. By default the script also runs a leak test (it changes future data and checks that the first forecast stays the same). Add `--no-leaktest` to skip it.

## Project structure

```
src/
  pm25bt.py           backtest framework (no look-ahead), benchmarks, scores
  pm25stat.py         statistical models: TSLM, ETS, STL + ETS, ARIMA, DHR
  gbm3c.py            gradient boosting model
  c3nn_models.py      neural network model
  ml_common.py        shared features for the ML models
  run_ml.py           fit once, roll forward
  build_*.py          data tables from raw station and weather files
report/               daily forecast and data (updated every day)
docs/                 technical report and figures
```

Built with Python, pandas, LightGBM, PyTorch, statsmodels, GitHub Actions and Power BI.

## Data sources

CPCB station data through [OpenAQ](https://openaq.org). Weather from [Open-Meteo](https://open-meteo.com).

## License

MIT. See [LICENSE](LICENSE).
