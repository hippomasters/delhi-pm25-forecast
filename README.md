# Delhi PM2.5 forecast

A 7-day forecast of daily PM2.5 in Delhi, with a calibrated range. It runs every day on new station and weather data.

![How it works](docs/img/pipeline.svg)

## The problem

Winter air in Delhi is Very poor or Severe on most days. People need to know which days ahead are the worst.

![Delhi PM2.5 through the year](docs/img/typical_year.svg)

## How well it forecasts

![Average forecast error by days ahead](docs/img/error_by_horizon.svg)

![Range coverage](docs/img/range_coverage.svg)

On an untouched test (9 Nov – 15 Dec 2026), a winter much cleaner than usual, the model did not beat the last-value forecast. Full results and limits: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Files

| Folder or file | Content |
|---|---|
| `src/` | Model and backtest code (Python: LightGBM, PyTorch, statsmodels) |
| `report/` | Daily forecast and data tables, updated every day |
| `docs/TECHNICAL_REPORT.md` | Method, results and limits |

## License

MIT. See [LICENSE](LICENSE).
