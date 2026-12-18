# Delhi PM2.5 Forecast

An end-to-end machine learning project that forecasts Delhi's air pollution (PM2.5) for the next 7 days, updated every morning from 25 government monitoring stations.

<p>
  <img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fhippomasters%2Fdelhi-pm25-forecast%2Fmain%2Freport%2Fstatus.json" alt="Forecast dates">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-16181D" alt="Code licence MIT"></a>
</p>

**[See today’s forecast](#next-7-days)** · [Technical report](docs/TECHNICAL_REPORT.md)

<img src="docs/img/hero.png" alt="Delhi’s pollution history since 2018 and the latest seven-day outlook" width="100%">

## Next 7 days

<!-- forecast:start -->
Forecast for 18 Dec – 24 Dec 2026, made from data up to 17 Dec (dates in IST).

| Day | PM2.5 (µg/m³) | Category | Likely range |
|---|---|---|---|
| Fri 18 Dec | **152** | Very poor | 97–237 |
| Sat 19 Dec | **156** | Very poor | 90–262 |
| Sun 20 Dec | **161** | Very poor | 87–268 |
| Mon 21 Dec | **156** | Very poor | 85–277 |
| Tue 22 Dec | **179** | Very poor | 84–278 |
| Wed 23 Dec | **164** | Very poor | 80–283 |
| Thu 24 Dec | **164** | Very poor | 80–275 |
<!-- forecast:end -->

<img src="docs/img/forecast.png" alt="Latest seven-day PM2.5 forecasts with their uncertainty ranges" width="100%">

These are **PM2.5-based categories**, not the full multi-pollutant AQI. **Category** uses the CPCB breakpoints for daily PM2.5: Good 0–30, Satisfactory 31–60, Moderate 61–90, Poor 91–120, Very poor 121–250, Severe above 250 µg/m³. **Likely range**: the actual value falls inside it on about 9 days in 10.

## Why it matters

Last winter (Nov 2025 – Feb 2026), the project’s 25-station Delhi daily mean fell in the Very poor or Severe PM2.5 bands on 93 of 120 days. A forecast lets people plan around the worst days.

## How it works

<img src="docs/img/pipeline.png" alt="Collect at 07:00 IST, forecast, publish the daily tables" width="100%">

Around 07:00 IST a scheduled job collects hourly PM2.5 from 25 CPCB stations (through OpenAQ) and weather data from Open-Meteo. It makes the forecast and updates this page and [`report/`](report/). The Power BI report reloads at 09:00 IST.

| Model | What it is |
|---|---|
| Gradient boosting (LightGBM) | Learns from past PM2.5, the season and weather forecasts |
| Neural network (PyTorch) | A small network on the same inputs |
| Dynamic harmonic regression | A statistical model of the yearly cycle |

The final forecast is the average of these three. A calibration step sets the likely range. Simpler models (TSLM, ETS, ARIMA) were also tested as benchmarks.

## How accurate it is

Tested on 2022–2026: each day, the model forecast the next 7 days using only data available on that day (11,620 forecasts).

| Days ahead | Typical miss | Typical miss if you assume "same as today" |
|---|---|---|
| 1 | 17 µg/m³ | 21 µg/m³ |
| 3 | 21 µg/m³ | 31 µg/m³ |
| 7 | 23 µg/m³ | 37 µg/m³ |

In the backtest, the actual value fell inside the 90% range on about 91 of 100 forecasts. These are average absolute errors, not guaranteed limits on a single day. No comparison with SAFAR, CAMS or another operational forecast has been run. Full method, results and limits: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Use the data

```python
import pandas as pd
url = "https://raw.githubusercontent.com/hippomasters/delhi-pm25-forecast/main/report/forecast.csv"
print(pd.read_csv(url)[["Date", "PM25", "Category", "Low90", "High90"]])
```

<details>
<summary><b>Columns of report/forecast.csv</b></summary>

All dates are IST. PM2.5 values are daily averages in µg/m³ over the 25 core stations.

| Column | Meaning |
|---|---|
| `Day` | Days ahead, 1 to 7 |
| `Date` | The day the forecast is for |
| `DayLabel` | Short label, e.g. `Fri 18` |
| `PM25` | Forecast |
| `Category` | CPCB category of the forecast |
| `Low90`, `High90` | Likely range (5th and 95th percentile) |
| `UsualP10`, `UsualP50`, `UsualP90` | Usual level for this date in 2018–2025 (10th, 50th, 90th percentile of the 7-day average) |
| `forecast_issued` | Actual generation timestamp in IST, including the UTC+05:30 offset |
| `DataUntil` | Last day of data the forecast uses. If it is more than 2 days old, the file is stale. |
| `Issued` | `DataUntil` as a short label |

Other files: `city_daily.csv` (Delhi daily average, last 90 days), `stations.csv` (each station on the newest complete day, with coordinates), `station_daily.csv` (each station, last 30 days).

</details>

<details>
<summary><b>Run the model yourself</b></summary>

Install (Python 3.12): `pip install -r requirements.txt`

The model reads three daily tables from `<root>/data/processed/`. They are not in this repository.

| Table | Content |
|---|---|
| `target_core_daily.parquet` | Column `flat_6`: daily PM2.5 average of the 25 stations, after removing stuck sensor readings (the same value 6 hours or more in a row) |
| `weather_obs_daily.parquet` | Observed daily weather: `t2m`, `rh`, `ws`, `u`, `v`, `sp`, `precip`, `wd` |
| `weather_fc_daily_jma_seamless.parquet` | Weather forecast for each day, made 1–7 days before (`<var>_L1` … `<var>_L7`) |

```
python -I src/run_ml.py gbm --root <root> --out out --first 2026-12-15
```

Models: `gbm`, `mlp`, `dhr`, `naive`. The output has the forecast and 19 quantiles for each day and lead. By default the script runs a leak test: it changes all data after the first day and checks that the first forecast stays the same, which tests for future-data leakage in that case. Add `--no-leaktest` to skip it.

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

</details>

## Data sources and licence

- PM2.5: CPCB monitoring stations, through [OpenAQ](https://openaq.org).
- Weather: [Open-Meteo](https://open-meteo.com) (ERA5 reanalysis and JMA forecasts), data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The code is MIT-licensed ([LICENSE](LICENSE)). The tables in `report/` are derived from the sources above. If you reuse them, credit CPCB, OpenAQ and Open-Meteo and follow their terms. Open-Meteo’s [free-API access](https://open-meteo.com/en/terms) is restricted to non-commercial use; that restriction is not the CC BY data licence. OpenAQ requires compliance with [the original providers’ terms](https://docs.openaq.org/about/terms). These are derived forecasts and aggregates, not raw measurements; MIT does not relicense the source data.

## Author

Aditya Gadwal ([@hippomasters](https://github.com/hippomasters)). Questions or problems: [open an issue](https://github.com/hippomasters/delhi-pm25-forecast/issues).
