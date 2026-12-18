# Delhi PM2.5 forecast

A 7-day forecast of daily average PM2.5 in Delhi. Each forecast has a single value and a calibrated 90 % range. A scheduled job makes a new forecast every day from new station and weather data.

![How it works](docs/img/pipeline.svg)

## What it does

- Gets hourly PM2.5 from 25 CPCB monitoring stations (through OpenAQ) and weather from Open-Meteo.
- Makes the daily Delhi average from the 25 stations. It removes capped values and stuck sensor runs.
- Forecasts days 1 to 7 with three models: gradient boosting (LightGBM), a small neural network (PyTorch) and a dynamic harmonic regression. The forecast is their average. A conformal step sets the width of the 90 % range.
- Writes the result to `report/` every day. A Power BI report reads these files.

## Why it matters

Winter air in Delhi is Very poor or Severe on most days from November to January.

![Delhi PM2.5 through the year](docs/img/typical_year.svg)

## How well it forecasts

Backtest 2022–2026 (11,620 forecasts on days the models had not seen):

![Average forecast error by days ahead](docs/img/error_by_horizon.svg)

![Range coverage](docs/img/range_coverage.svg)

Limit: on an untouched test (9 Nov – 15 Dec 2026), a winter much cleaner than usual, the model did not beat the last-value forecast. Details: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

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

## More

- Method, all results and limits: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Data: CPCB through [OpenAQ](https://openaq.org), weather from [Open-Meteo](https://open-meteo.com)

## License

MIT. See [LICENSE](LICENSE).
