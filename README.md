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

## Repository

| Path | Content |
|---|---|
| [`src/`](src/) | Backtest framework, statistical models, GBM, MLP and data builders |
| [`report/`](report/) | Daily forecast and data tables (updated every day) |
| [`docs/`](docs/) | Technical report and figures |

Built with Python, pandas, LightGBM, PyTorch, statsmodels, GitHub Actions and Power BI.

## License

MIT. See [LICENSE](LICENSE).
