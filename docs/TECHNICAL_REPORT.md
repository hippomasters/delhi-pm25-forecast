# Delhi PM2.5 forecast: technical report

## Result

Final model: an equal-weight ensemble of three models, with calibrated intervals:

- **GBM**: gradient boosting (LightGBM) on lagged PM2.5, calendar terms and weather.
- **MLP**: a small neural network (PyTorch) on the same inputs.
- **DHR**: dynamic harmonic regression (ARIMA errors with Fourier terms for the year).

Weather inputs: observed weather (ERA5) and fixed-lead weather forecasts (JMA, through Open-Meteo). A forecast uses only data that was available at the forecast time.

| Test | Ensemble CRPS | Last-value forecast CRPS | Difference |
|---|---|---|---|
| Rolling backtest 2022–2026, all seasons | 16.14 | 24.19 | 33.3 % lower |
| Rolling backtest 2022–2026, Nov–Feb | 30.69 | 46.17 | 33.5 % lower (better in each of 4 winters, Diebold–Mariano p < 0.001) |
| Untouched hold-out, 9 Nov – 15 Dec 2026 | 33.21 | 32.48 | Not separable (p = 0.67) |

CRPS: continuous ranked probability score in µg/m³ (lower is better). It scores the full forecast distribution.

**Limit:** in the hold-out the ensemble did not beat the last-value forecast. That winter was 32 % cleaner than the 2018–2025 mean, and the models forecast the normal seasonal level.

## Method

1. **Data.** Hourly PM2.5 from the CPCB stations (2018–2026). The target is the daily mean of 25 stations with a long, complete record. The cleaning removes capped values (≥ 999) and stuck sensor runs (6 h or more).
2. **Test design.** A rolling-origin backtest with an expanding window. Each model uses the same origins, the same 1–7 day horizons and the same scores (CRPS, MAE, interval coverage). Diebold–Mariano tests compare the models.
3. **Models, simple to complex.** Benchmarks (mean, naive, seasonal naive, drift), ETS, ARIMA and DHR, regression with weather, GBM, MLP, and pre-trained time-series models for comparison.
4. **Calibration.** Conformalized quantile regression (multiplicative, expanding window) sets the interval width.
5. **Hold-out.** The protocol was frozen before any hold-out value was downloaded. The test ran once.
