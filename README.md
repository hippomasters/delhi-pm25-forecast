<p align="center">
  <img src="docs/img/hero.png" alt="Delhi daily PM2.5 since 2018, coloured by air quality, followed by the 7-day forecast" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16181D" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/python-3.12-16181D" alt="Python 3.12">
  <img src="https://img.shields.io/github/last-commit/hippomasters/delhi-pm25-forecast?label=data%20updated&color=D8433C" alt="Data updated">
</p>

Every winter, Delhi's air reaches Very poor or Severe levels on most days. This project forecasts the daily PM2.5 level for the next 7 days, so people can plan around the worst days. A new forecast is made every morning.

<img src="docs/img/forecast.png" alt="Example 7-day forecast" width="100%">

## How it works

<img src="docs/img/pipeline.png" alt="Collect, forecast, publish: one run every morning" width="100%">

| | |
|---|---|
| **Data** | Hourly PM2.5 from 25 CPCB stations, 2018 to today, cleaned for stuck and capped sensor values. Observed weather (ERA5) and weather forecasts (JMA). |
| **Models** | Gradient boosting (LightGBM), a neural network (PyTorch) and a dynamic harmonic regression, each trained on Delhi data. |
| **Ensemble** | The three forecasts are averaged. Conformal calibration sets the likely range. |
| **Testing** | Rolling-origin backtest over 2022–2026, 11,620 forecasts. Each forecast uses only data available on its day. |

## Results

- **33 % lower forecast error** than a last-value forecast (CRPS, 2022–2026 backtest)
- Better in each of the 4 winters tested
- The 90 % range contains the actual value 91 % of the time

Full method and results: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)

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

<details>
<summary><b>Run the model yourself</b></summary>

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

</details>

<details>
<summary><b>Project structure</b></summary>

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

</details>

## Data sources

CPCB station data through [OpenAQ](https://openaq.org). Weather from [Open-Meteo](https://open-meteo.com).

## License

MIT. See [LICENSE](LICENSE).
