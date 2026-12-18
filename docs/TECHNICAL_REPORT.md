# Delhi PM2.5 forecast: technical report

Daily PM2.5 forecasts for Delhi, 1 to 7 days ahead, with calibrated 90 % intervals.

## Contents

1. [Summary](#1-summary)
2. [Problem and target](#2-problem-and-target)
3. [Data](#3-data)
4. [Exploratory findings that drove the design](#4-exploratory-findings-that-drove-the-design)
5. [Evaluation design](#5-evaluation-design)
6. [Models tried](#6-models-tried)
7. [Final model](#7-final-model)
8. [Untouched hold-out test](#8-untouched-hold-out-test)
9. [Limits](#9-limits)
10. [Reproducibility](#10-reproducibility)

## Metrics used in this report

All errors are in µg/m³ of PM2.5 unless a column says otherwise. Lower is better, except for coverage.

| Metric | Definition |
|---|---|
| **MAE** | Mean absolute error of the point forecast. |
| **CRPS** | Continuous ranked probability score. It scores the full forecast distribution. This project uses the quantile approximation: 2 × the mean pinball loss over 19 quantile levels (0.05, 0.10, … 0.95). It is not the exact CRPS. |
| **cover90** | Share of observed values that fall between the 5 % and the 95 % forecast quantile. The target is 0.90. |
| **MASE** | MAE divided by a fixed scale of 24.50 µg/m³ (the in-sample one-step naive MAE to 2021-12-31). A MASE above 1 means a worse error than a one-step naive forecast. |
| **DM test** | Diebold–Mariano test of equal forecast loss, with the Harvey–Leybourne–Newbold small-sample correction. A negative mean difference means the first model is better. |
| **Naive** | The last observed daily value, repeated for all horizons. Its intervals come from its own earlier errors on the log scale. |

"Nov–Feb" means target days in November, December, January and February. This is the high-pollution season.

---

## 1. Summary

**Task.** Forecast the daily mean PM2.5 of Delhi for the next 7 days, with an honest uncertainty range.

**Final model.** An equal-weight ensemble of three models, with conformalized intervals:

- **GBM**: LightGBM, log transform, one point model and 19 quantile models for each horizon.
- **MLP**: a small PyTorch network with a quantile output, log transform.
- **DHR**: dynamic harmonic regression (yearly Fourier terms and ARMA(2,1) errors), log transform.

Inputs are the PM2.5 history, calendar terms, ERA5 observed weather up to the forecast origin, and JMA weather forecasts at a fixed lead. Intervals are calibrated with multiplicative conformalized quantile regression on an expanding window.

**Backtest result** (rolling origin, 11,620 forecasts, origins 2022-04-12 to 2026-11-07):

| Metric | Ensemble | Naive | Change |
|---|---|---|---|
| CRPS, all seasons | 16.14 | 24.19 | −33.3 % |
| CRPS, Nov–Feb | 30.69 | 46.17 | −33.5 % |
| MAE, all seasons | 21.14 | 31.49 | −32.9 % |
| MAE, Nov–Feb | 40.00 | 59.63 | −32.9 % |
| cover90, all seasons | 0.910 | 0.909 | |

The ensemble beats naive in each of the 4 winters (CRPS gain 28 % to 39 %; DM p < 0.0005 in each). It beats each of its three members.

**Untouched hold-out result** (9 Nov – 15 Dec 2026, one run, protocol frozen before the data were downloaded):

| Metric | Ensemble | Naive |
|---|---|---|
| CRPS | 33.21 | 32.48 |
| MAE | 45.74 | 42.62 |
| cover90 | 0.808 | 0.893 |

The two are not separable (DM p = 0.67). That winter was 32 % cleaner than the 2018–2025 mean for the same dates. The models forecast a normal seasonal level and were too high. The backtest gain did not carry over to this window. Section 8 gives the evidence and section 9 gives the limits.

---

## 2. Problem and target

**Forecast question.** At the end of day *t*, give a forecast distribution of the Delhi PM2.5 level for each of days *t*+1 … *t*+7.

**Target.** The daily mean PM2.5 of 25 core CPCB stations in Delhi (IST days).

- The **core set** is the 25 stations that have at least 85 % valid hours in every year 2019–2025. A fixed set keeps the station mix stable. The station count in the data grows from 37 (2018) to 59 (2026), so a mean over all stations would change its composition over time. In 2026 the all-station mean is 73.35 µg/m³ and the core mean is 75.86 µg/m³.
- An hour value is the mean of the core stations with a valid value in that hour. A day value is the mean of its hour values if at least 18 hours are valid. Otherwise the day is missing. The target has 3,234 days from 2018-01-01 to 2026-11-08, and 5 of them are missing.

**Why a city mean.** One station has a naive relative MAE 8 % to 12 % higher than the city mean at the daily horizons tested (ratios 1.08 to 1.12). Stations agree closely: the daily correlation between core stations has a median of 0.933 (minimum 0.737). Each station against the mean of the other 24 has a median daily correlation of 0.967.

**Horizon and resolution.** The model forecasts daily means for 1 to 7 days. Section 4 gives the evidence.

---

## 3. Data

### 3.1 PM2.5 sources

| Period | Source | Notes |
|---|---|---|
| 2018–2025 | CPCB data, public GitHub mirror of the CPCB CCR repository (15-minute values) | 37 to 40 Delhi stations with PM2.5 per year |
| 2026 to 2026-11-08 | xKDR India Air Quality database (hourly, from CPCB CAAQMS) | 59 Delhi stations listed; 19 started in 2026 |
| 2026-11-09 to 2026-12-15 (hold-out only) | OpenAQ v3 hourly values of the same CPCB stations | xKDR has no data after 2026-11-08. See section 8. |

The official CPCB portal could not be read (a human check blocks access), so no value was checked against the portal.

The training data start on 2018-01-01. Before 2018 the network has only 1 to 17 stations and a high missing share. The hourly table has 2,776,485 valid station-hours. The missing share inside a station's own service span is 7.27 %.

### 3.2 Timestamp check

The mirror labels its timestamps UTC. Two tests showed that the labels are in fact IST wall time:

1. **Temperature test.** The hourly median of station air temperature in 2024 was compared with the Open-Meteo archive temperature at 28.61 N, 77.21 E. Shifting the labels by −5 h gave the best correlation (0.942). Taking the label as true UTC gave 0.837. The station temperature peaks at the labelled hours 13–14, which is the local afternoon.
2. **Hour rule.** Reading the label as IST, the mean of the four 15-minute slots labelled hh:00, hh:15, hh:30 and hh:45 equals the xKDR value for hour hh. In 2024 all 317,627 station-hours match (mean absolute difference 0.0008 µg/m³). In 2025 the two sources agree on 324,819 station-hours with correlation 0.99996 and mean absolute difference 0.017 µg/m³.

The 2018–2025 to 2026 splice therefore has no level shift in the overlap year. The −5 h shift that an earlier comparison needed came from reading the label as UTC first.

### 3.3 Cleaning

Flags are columns. The build never deletes a row. The model target applies these rules:

| Rule | Effect |
|---|---|
| Drop an hourly value if a 15-minute slot is at or above 999 (the CPCB cap is 1000) | 93 station-hours (0.003 %) |
| Drop an hourly value in a run of 6 or more identical hourly values at one station | 5,203 station-hours (0.187 %) |
| Spike flags (Hampel test, 25 h window), low values and cross-station outliers | Flagged and kept. Real short peaks look the same as false ones. |

The flat-run limit comes from a test (section 4.4). The 6-hour limit changes the daily target on 246 of 3,234 days against a 4-hour limit (mean absolute change 0.017 µg/m³).

### 3.4 Weather inputs

| Input | Source | Use |
|---|---|---|
| Observed weather | ERA5 family archive from Open-Meteo, one point at 28.61 N, 77.21 E: temperature, humidity, wind speed and direction, pressure, precipitation | Past values up to the forecast origin |
| Forecast weather | Open-Meteo Previous Runs API, model `jma_seamless`, leads 1 to 7 days | The forecast for target day *t*+*h* issued about *h* days before |

**Fixed-lead forecasts.** Column `<var>_L<K>` for target day D is the forecast for D issued about K days before. At origin *t*, target day *t*+*h* may use only leads K ≥ *h*. Shorter leads are issued after the origin and are hidden. The daily value uses IST hours 00–22 only (23 hours). The last hour of the day belongs to a model run that is not yet available at the origin.

**Forecast skill against ERA5-family daily values** (JMA):

| Variable | Lead 1 correlation | Lead 7 correlation | Lead 1 RMSE | Lead 7 RMSE |
|---|---|---|---|---|
| Temperature (°C) | 0.97 | 0.95 | 1.87 | 2.51 |
| Relative humidity (%) | 0.82 | 0.75 | 16.7 | 20.3 |
| Wind speed (m/s) | 0.64 | 0.41 | 1.01 | 1.15 |
| Precipitation (mm/day) | 0.58 | 0.30 | 6.4 | 8.8 |

![Correlation of forecast and ERA5 by lead](img/report/wfc_corr_by_lead.png)

*Figure 1. Correlation of the JMA and GFS forecasts with ERA5 daily values, by lead. Wind and precipitation lose most skill with lead.*

JMA has the lower RMSE than GFS for temperature, humidity, wind and pressure at all leads on the same days (from 2024-01-20). GFS has a bias of +4.3 °C in temperature and −27 % in humidity. The cause was not found. JMA is the default because it has the longest history (all variables from 2021-03).

**Observed-weather source fix.** A check found a step in the wind series: from 2024-11-12 the observed-weather feed used by an earlier version of the pipeline changed from ERA5 to a different ECMWF product. The step was −0.82 m/s (+0.21 m/s before, −0.61 m/s after, against ERA5). The observed weather was rebuilt from ERA5 only, and the GBM and MLP backtests were run again. The fix changed no score (section 7.5). The JMA forecast inputs show no break.

---

## 4. Exploratory findings that drove the design

### 4.1 Seasonality is the main signal

- Month means of the daily city mean (2018–2026): August 33.6 µg/m³ (lowest), November 218.2 (highest), a ratio of 6.5. The ratio of 1–15 November to September is 5.2 to 8.2 in every year.
- Seasonal strength of the yearly cycle (STL, robust, period 365) is 0.726 on the raw daily series and 0.803 on the log series. Trend strength is low (0.026 raw, 0.064 log).
- Weekly seasonality is weak. The day-of-week ratio to the 7-day mean is 0.979 to 1.009, and the weekly strength is 0.02.
- ACF of the daily series: 0.886 at lag 1, 0.657 at lag 7, 0.614 at lag 365. After the yearly STL component is removed, the ACF is 0.523 at lag 1, 0.232 at lag 2, 0.115 at lag 3 and 0.023 at lag 7. Most long-range correlation comes from the yearly cycle. The short memory outside the seasonal part is about 2–3 days.

![STL decomposition of the log series](img/report/stat_ident_stl_year.png)

*Figure 2. STL decomposition of log daily PM2.5 on the training data (to 2021-12-31): observed, trend, yearly seasonal component and remainder.*

This drove three choices: yearly Fourier terms (DHR) or calendar sine/cosine terms (GBM, MLP) in the models, no weekly terms (AICc rose by 2.6 or more when weekly Fourier terms were added to DHR), and a separate score for Nov–Feb.

### 4.2 Log transform

- The spread grows with the level. On 7-day and 28-day blocks the log–log slope of the block standard deviation on the block mean is 0.97 and 1.07. The correlation between monthly mean and monthly SD is 0.875 on the raw scale and 0.092 on the log scale.
- The Box–Cox λ by maximum likelihood is −0.054 for the daily city series, close to 0 (a log transform). The Guerrero λ for 7-day and 28-day blocks is −0.09 (using data to 2021 only).
- In a backtest of five benchmarks and a seasonal regression, log gives a lower pooled CRPS than no transform for the five methods that have a trend or season (DM p < 0.001). Example: seasonal regression CRPS 20.79 (none) against 19.18 (log). Log and Box–Cox(−0.085) give nearly the same scores. Log needs no parameter.
- Log does not help the Nov–Feb point forecast of the seasonal regression (MAE 47.28 none, 47.62 log). A log forecast is a median and it under-predicts the high winter values. It still gives a better interval (CRPS 37.12 to 35.76). The log transform is checked again for each model family in section 6.

### 4.3 Resolution and horizon

| Horizon | Naive relative MAE | Seasonal naive 364 | 7-day mean |
|---|---|---|---|
| 1 day | 0.214 | 0.393 | 0.268 |
| 3 days | 0.326 | 0.393 | 0.311 |
| 7 days | 0.382 | 0.392 | 0.347 |
| 14 days | 0.416 | 0.390 | 0.382 |
| 28 days | 0.478 | 0.388 | 0.446 |

Relative MAE is MAE divided by the mean level (94.7 µg/m³), city daily mean, origins from 2022-01-01.

- **Daily resolution.** The hourly city mean has a strong daily cycle (maximum/minimum ratio 1.84 in winter, 2.44 in spring). The naive error of the hourly series has a peak at 12 h (0.433) that is an effect of this cycle. A daily mean removes the cycle and keeps the information of the day. Both series can be built from the same hourly table.
- **1 to 7 days.** The naive error grows from 0.214 at 1 day to 0.382 at 7 days. After about 14 days the yearly seasonal naive (0.39) beats naive, so a day-level model has little to add beyond 7 days from persistence. The Open-Meteo Previous Runs API gives forecast weather at leads of 1 to 7 days. No fixed-lead forecast source for longer leads was found.
- **Weather timing.** The relation of log PM2.5 to wind is strongest on the same day (−0.219) and one day before (−0.199). It is weak for weather after the target day (−0.103 at +1 day, −0.047 at +2 days). Same-day observed weather is not known at the origin, so a model needs forecast weather for the target day.
- **Winter is the hard season.** The naive absolute error at 1 day is 36.7 µg/m³ in Nov–Feb and 8.5 µg/m³ in Jun–Sep.
- **Weather in winter.** In Nov–Feb only wind speed (−0.44 with ERA5) and precipitation (−0.19) keep a clear relation with log PM2.5. Temperature, humidity and pressure have |r| below 0.1.

### 4.4 Cleaning tests

**Flat runs.** A run is two or more equal hourly values at one station. The test found 29,524 runs of length 2 or more. Each run has a control window at the same station. A real calm period makes the neighbouring stations move less. A sensor fault leaves the neighbours moving as usual while the station disagrees with them.

| Run length ≥ L (h) | Runs | Excess disagreement (95 % interval) | Signature |
|---|---|---|---|
| 2 | 29,524 | 0.02 (0.02 to 0.03) | calm |
| 3 | 1,695 | 0.11 (0.08 to 0.14) | calm |
| 4 | 312 | 0.34 (0.26 to 0.44) | fault |
| 6 | 131 | 0.45 (0.29 to 0.61) | fault |
| 12 | 65 | 0.43 (0.27 to 0.61) | fault |

Runs of 2 and 3 hours are real calm values. From 4 hours the fault pattern appears. At 4 hours the neighbour-range interval still includes 0 (−0.015 to +0.096). The calm signature is rejected from 6 hours on (+0.107, interval 0.012 to 0.213). The final target uses the stricter limit of **6 hours**. The two limits differ little in the target.

**2020 lockdown.** The mean PM2.5 of 25 March – 31 May was 49.0 µg/m³ in 2020 against 68.4 to 93.9 in other years (ratio 0.60 to the mean of the others). A seasonal regression with the window kept, flagged by a dummy, or dropped scored the same from 2022 onward (log CRPS 19.18, 19.18 and 19.20; MAE difference at most 0.05 µg/m³). No variant differed from "keep" at the 5 % level at h = 1, 4 or 7. The window is **kept**. The check was repeated for GBM (MAE keep 22.31, dummy 22.30, drop 22.35; no MAE cell with p < 0.05; "drop" is worse in CRPS at h = 1 to 3). "Keep" stays.

---

## 5. Evaluation design

### 5.1 Rolling-origin backtest

- **Origin.** The origin *o* is the end of IST day *o*. A model sees the target up to day *o*, the observed weather up to day *o*, and the fixed-lead weather forecasts with lead K ≥ *h* for target day *o*+*h*.
- **Expanding window.** Every model is trained on all data up to the origin. Models are refitted at set intervals, and between refits the state (history, lags, weather) is updated. Refit every 14 origins for GBM and MLP, 91 for ARIMA-family and DHR, 7 for TSLM, 28 for ETS.
- **Origins and horizons.** One origin per day from 2022-01-01 to 2026-11-07 (1,772 origins), horizons 1 to 7, which gives 12,348 forecasts per model. The final ensemble starts at 2022-04-12, because the calibration needs 100 past scores. All final-table rows use the same 11,620 forecasts (3,423 in Nov–Feb).
- **Output.** A long table with columns origin, h, target date, observed value, point forecast, and the 19 quantiles.
- **Scoring.** MAE, RMSE, MASE, CRPS and cover90, pooled over horizons 1–7, by horizon, by season (Nov–Feb against Mar–Oct) and by winter.
- **Four winters.** The test period contains four full Nov–Feb winters: 2022–23, 2023–24, 2024–25 and 2025–26. Winter 2022–23 is the lowest of 2018–2025.

### 5.2 Diebold–Mariano tests

- On models: DM on absolute error and DM on CRPS, per horizon, with the Harvey–Leybourne–Newbold correction. The loss series is one value per origin and horizon.
- On the final model: the pooled test uses one loss per origin (the mean CRPS over horizons 1–7) for 1,671 origins.
- No correction for multiple tests was applied. For one model, 42 cells (7 horizons × 3 season groups × 2 losses) give about 2 cells with p < 0.05 by chance if the models are equal.

### 5.3 Leakage controls

| Control | What it tests |
|---|---|
| Data cut in `pm25bt.py` | The framework passes the model only the data known at the origin. The model cannot reach the future. |
| 24 framework checks | Data cut for target, observed weather and forecast weather. Shorter leads are hidden. Forecasts of every benchmark do not change when all later data are replaced by random numbers. |
| Poison tests per model family | The target, observed weather and later forecast rows after the origin are replaced by random numbers. The forecast at the origin must not change. Run for statistical, GBM, MLP and pre-trained models. All pass. |
| Calibration poison test | Target values from the origin on are replaced by random numbers. The calibrated quantiles up to that origin did not change (20 of 20 checks pass). A power control changed later origins, so the test can see a leak. |
| Calibration scores | Only forecasts whose target date is strictly before the origin enter the calibration. |
| Tuning | GBM and MLP hyper-parameters come from a time-series cross-validation inside each training window. The statistical orders come from data to 2021-12-31. The pre-trained settings come from 2021 data. |
| Discarded run | A first Chronos-3 run leaked through batch cross-learning (MAE 4.09). Those rows are discarded. The corrected run has a batch-independence test. |

One known assumption is open: the daily forecast-weather value assumes a delivery lag of 4 hours for model runs. This is documented for GFS and **not verified for JMA**.

---

## 6. Models tried

All rows use the same target, origins (2022-01-01 to 2026-11-07), horizons and score code. Results pool horizons 1–7 over 12,348 forecasts per model (Nov–Feb: 3,808). The old weather inputs (a mixed source, section 3.4) are used in this section. The final model is re-scored with the fixed inputs in section 7.

### 6.1 Results table

| Family | Model | MAE all | CRPS all | cover90 all | MAE Nov–Feb | CRPS Nov–Feb |
|---|---|---|---|---|---|---|
| Benchmark | Naive (log intervals) | 32.00 | 24.62 | 0.908 | 59.13 | 45.75 |
| Benchmark | Seasonal naive 7 | 37.41 | 28.72 | 0.912 | 70.69 | 54.43 |
| Benchmark | Seasonal naive 364 | 37.99 | 28.50 | 0.933 | 70.71 | 52.67 |
| Benchmark | Drift | 32.00 | 24.82 | 0.910 | 59.16 | 46.19 |
| Statistical | ETS(A,N,N) log | 31.25 | 24.77 | 0.943 | 57.82 | 46.08 |
| Statistical | ARIMA(2,0,2) log | 28.32 | 21.55 | 0.911 | 51.81 | 39.46 |
| Statistical | TSLM log (Fourier + lags) | 24.96 | 18.73 | 0.910 | 45.83 | 34.47 |
| Statistical | **DHR log** (K = 6, ARMA(2,1)) | 24.42 | 18.48 | 0.923 | 44.21 | 33.40 |
| Machine learning | **GBM log** | **22.31** | **17.08** | 0.862 | 40.88 | 31.66 |
| Machine learning | GBM none (no transform) | 22.82 | 17.26 | 0.855 | 40.67 | 31.73 |
| Neural | MLP log | 23.65 | 18.08 | 0.812 | 43.52 | 33.66 |
| Neural | N-HiTS log | 24.00 | 18.39 | 0.809 | 44.83 | 34.85 |
| Pre-trained | Chronos-2 zero-shot | 24.95 | 18.62 | 0.909 | 46.14 | 34.50 |
| Pre-trained | Chronos-2 zero-shot + weather | 28.77 | 21.36 | 0.791 | 53.12 | 39.01 |
| Pre-trained | Chronos-3 zero-shot | 24.63 | 18.45 | 0.924 | 45.40 | 34.00 |
| Pre-trained | Chronos-3 zero-shot + weather | 24.66 | 18.70 | 0.861 | 43.18 | 32.85 |
| Pre-trained | TiRex zero-shot | 25.46 | 19.05 | 0.891 | 47.48 | 35.63 |
| Combination (post hoc) | GBM + MLP + DHR, equal weight, raw intervals | 21.48 | 16.35 | 0.906 | 39.20 | 30.10 |

The mean of the whole history has a CRPS of 40.52. It is the weakest row. The table uses raw intervals for the machine-learning rows. Calibrated rows are in section 7.

![MAE by horizon](img/report/ml_mae_by_h.png)

*Figure 3. MAE by horizon, all seasons (left) and Nov–Feb (right), for the main model families.*

### 6.2 Benchmarks

Naive is the benchmark to beat at every horizon. Its MAE grows from 21.0 at 1 day to 37.2 at 7 days. Seasonal naive 7 and 364 are not better than naive at any horizon (DM: worse at h = 1 and 3, equal at h = 7). The weekly pattern in the daily mean is weak and the yearly repeat does not help at the day level. Naive MAE in Nov–Feb is about three times its MAE in Mar–Oct (59.1 against 19.9).

### 6.3 Statistical models

- **Yearly seasonal terms give the gain.** DHR (6 yearly Fourier pairs + ARMA(2,1) errors, log scale) reduces MAE by 24 % (24.42 against 32.00) and CRPS by 25 % (18.48 against 24.62) against naive. The gain grows with horizon (MAE −10 % at h = 1, −30 % at h = 7). DM p < 0.001 at every horizon.
- ETS(A,N,N) is not different from naive at h = 1 (p = 0.48). ARIMA(2,0,2) has an MAE of 28.32.
- DHR and TSLM are close. DHR is better by 0.3 to 0.7 µg/m³ in MAE and equal in CRPS. An equal-weight combination of DHR, TSLM and SARIMA is not better than DHR alone (CRPS 18.81 against 18.48).
- Identification used data to 2021-12-31. ADF and KPSS tests support d = 0. AICc picks DHR with K = 6 (566.8), which is 55 points below ARIMA(2,0,2) (622.0) on the same series.
- **Log transform:** it improves the pooled CRPS of TSLM, ARIMA, SARIMA and DHR (p < 0.001 at every horizon). The bias-adjusted back-transform has a higher MAE than the median in every family (+0.5 to +5.4).
- **Weather in a statistical model.** DHR with JMA forecast weather (DRW) against the same model without weather (DR0), both trained from 2021-03, with origins from 2022-03-01: MAE −2.8 µg/m³ at h = 2 (p < 0.001); CRPS 18.26 against 19.63. DRW does not beat DHR trained on the full history from 2018 (MAE 24.28 against 23.95). The test cannot say what weather adds at equal training length.
- DHR one-day residuals have no autocorrelation (Ljung–Box lag 14, p = 0.64) but correlate with same-day observed wind (−0.26).

### 6.4 Gradient boosting (GBM)

- **Design.** LightGBM, direct strategy: one model per horizon. Each refit trains 7 horizons × (1 L2 point model + 19 quantile models) = 140 models. Quantiles are sorted to prevent crossing. The point forecast is the back-transformed L2 model.
- **Features at origin *o*** (all known at *o*): lags and rolling statistics of the log target, the same-day-last-year value, observed weather up to *o*, the JMA forecast of target day *o*+*h* at lead K = *h*, calendar terms of the target day (sine/cosine of the year, day of week, month), Diwali offset and window, and a stubble window (15 Oct – 30 Nov).
- **Tuning.** Random search (24 draws) with expanding-window time-series cross-validation inside the training window, once per calendar year of the origin. Refit every 14 days (127 refits). Seed 0.
- **Result.** GBM log has the lowest pooled error of all single models: MAE 22.31 and CRPS 17.08, against 32.00 and 24.62 for naive. It is better than naive at all 7 horizons (DM p < 0.05). In the DM test against GBM log, no other model is significantly better in any of 1,092 cells. GBM log was the reference because it had the lowest pooled MAE on these data, so these tests favour it.
- **Log against none.** Pooled MAE 22.31 (log) against 22.82 (none); CRPS 17.08 against 17.26. Log is better at h = 1 to 3 and not different at h = 4 to 7.

**Ablations** (each row is a full refit without the input group):

| GBM variant | MAE all | CRPS all | MAE Nov–Feb |
|---|---|---|---|
| Full | 22.31 | 17.08 | 40.88 |
| No JMA forecast weather | 24.83 | 18.76 | 45.49 |
| No observed weather | 22.65 | 17.47 | 41.42 |
| No weather at all | 25.57 | 19.22 | 46.87 |
| No event flags (Diwali, stubble) | 22.31 | 17.15 | 40.50 |
| No calendar terms | 22.78 | 17.53 | 42.12 |

The JMA forecast weather is the largest gain (+2.52 µg/m³ MAE, worse at 7 of 7 horizons without it; +4.61 in Nov–Feb). The same holds for the MLP (MAE 23.65 with, 25.54 without forecast weather). Event flags add no measurable gain in the pooled scores. They may be redundant with the calendar terms and the lags. This was not tested separately. Chronos-2 with weather covariates is worse than without (section 6.6).

![GBM feature importance](img/report/gbm3c_importance.png)

*Figure 4. GBM gain share by feature (left) and by feature group (right), averaged over refits and horizons.*

Group gain share is 0.541 for own history (lags and rolling values), 0.341 for calendar, 0.060 for observed weather, 0.055 for forecast weather, 0.002 for Diwali and 0.001 for stubble. The calendar share is high because the yearly cosine (`cos1`, 0.264) encodes the season. Its removal costs only 0.47 µg/m³ MAE. The share of own history falls with horizon (0.856 at h = 1, 0.386 at h = 7) and the calendar share rises (0.059 to 0.509). Gain share is not a causal effect.

### 6.5 Neural models

- **MLP.** PyTorch, on the same engineered features as the GBM (lags, rolling statistics, past weather; for each of the 7 target days the calendar, event flags and the JMA forecast at lead K = *h*). It predicts the change of the transformed target from the origin value, divided by a scale from the training window. It has 19 quantile outputs per horizon (pinball loss). The point forecast is the median. Five networks with different seeds are averaged. Hyper-parameters come from a random search with 4 time-series cross-validation folds of 6 months, once per calendar year of the origin.
- **N-HiTS.** Three blocks with input pooling 4/2/1, hierarchical interpolation, residual backcast on the last 56 values, and the same exogenous vector in every block.
- **Result.** MLP log: MAE 23.65, CRPS 18.08. N-HiTS log: MAE 24.00, CRPS 18.39. Both beat naive at every horizon. Neither beats GBM. In Nov–Feb, the MLP is not different from GBM log in MAE at any of the 7 horizons. The raw 90 % intervals of the neural models are too narrow (cover90 0.81).
- GBM uses seed 0 once. Each neural row is five seeds, one run. No repeat-run variance was measured, so a gap of a few tenths of µg/m³ between two rows can be seed noise.

### 6.6 Pre-trained models (comparison rows)

Chronos-2 (119.5 M parameters), Chronos-3 (473.4 M) and TiRex (35.3 M) were run zero-shot. Chronos-2 was also fine-tuned (LoRA, refit every 91 days).

- All three beat naive at every horizon (DM p < 0.05 in each cell).
- None beats DHR on pooled MAE (24.42). Chronos-3 zero-shot is closest (24.63). The gap to DHR is a winter effect.
- **Fine-tuning does not help.** The best setting chosen on 2021 data was slightly worse than zero-shot on that data. On the test, fine-tuned MAE is 25.05 against 24.95 for zero-shot.
- **Weather covariates hurt Chronos-2** (MAE 24.95 to 28.77; cover90 0.791). This applies to this covariate set only. Chronos-3 with weather improves Nov–Feb MAE (43.18) and is slightly worse overall (24.66).
- Zero-shot models need no training. They are comparison rows and are not in the final model.

### 6.7 Calibration of intervals

The raw 90 % intervals of the trained models are too narrow. Raw cover90 over all seasons is 0.862 (GBM), 0.812 (MLP) and 0.809 (N-HiTS).

![Coverage before and after calibration](img/report/ml_calibration_cover90.png)

*Figure 5. cover90 before and after conformalized quantile regression (CQR), four variants (additive or multiplicative, expanding window or last 365 days).*

| Model | cover90 before | cover90 after (mul, expanding) | cover90 Nov–Feb after | CRPS before → after |
|---|---|---|---|---|
| GBM log | 0.861 | 0.903 | 0.901 | 16.93 → 16.91 |
| MLP log | 0.814 | 0.920 | 0.909 | 17.93 → 17.73 |
| N-HiTS log | 0.812 | 0.923 | 0.909 | 18.04 → 17.81 |
| DHR log | 0.923 | 0.903 | 0.911 | 18.08 → 17.96 |

(Origins from 2022-04-12.) The multiplicative variants also fix the Nov–Feb coverage. The additive variants do not (GBM 0.877). An additive shift has the same size in µg/m³ in all seasons, while Nov–Feb errors are larger in µg/m³. CRPS improves by 1.3 % or less. The point forecast does not change.

---

## 7. Final model

### 7.1 Construction

1. **Members.** GBM log, MLP log and DHR log, as in section 6.
2. **Combination.** Point forecast = mean of the three points. Each of the 19 quantiles = mean of the three members' quantiles at that level, then sorted. Weights are equal (1/3 each). Weights from past errors give the same result (CRPS 16.34 against 16.35) and are not used.
3. **Calibration.** Multiplicative conformalized quantile regression on an expanding window. For each horizon *h* and origin *o*, take all earlier forecasts of the same horizon with target date strictly before *o* and an observed target. For each symmetric pair of quantiles (τ, 1−τ), compute the score s = max(log(q_τ / y), log(y / q_(1−τ))). Take the conformal quantile of s at level ⌈(n+1)(1−2τ)⌉/n. Multiply q_τ by exp(−s*) and q_(1−τ) by exp(+s*). Sort the 19 quantiles. The median and the point forecast do not change. The calibration applies only when at least 100 past scores exist.
4. **Inputs.** ERA5-only observed weather and JMA fixed-lead forecast weather.

The ensemble was a post-hoc choice: it was not part of the original model plan, the members were named in advance and not chosen by search, and the test uses the same data as the member scores. Other member sets were not tested.

### 7.2 Backtest scores

Origins 2022-04-12 to 2026-11-07, h = 1 to 7. All rows use the same 11,620 forecasts (Nov–Feb: 3,423). "Low winter" is Nov 2022 – Feb 2023, the lowest winter level in 2018–2025. "Normal winters" are Nov–Feb 2023-24, 2024-25 and 2025-26.

| Model | CRPS all | CRPS Nov–Feb | CRPS low winter | CRPS normal winters | MAE all | MAE Nov–Feb | cover90 all |
|---|---|---|---|---|---|---|---|
| Naive | 24.19 | 46.17 | 43.86 | 46.37 | 31.49 | 59.63 | 0.909 |
| DHR | 18.08 | 33.68 | 32.52 | 34.19 | 23.85 | 44.74 | 0.923 |
| GBM log, calibrated | 17.01 | 32.57 | 32.02 | 32.35 | 21.89 | 41.47 | 0.904 |
| MLP log, raw | 17.77 | 34.44 | 34.57 | 33.89 | 23.29 | 44.61 | 0.823 |
| **GBM + MLP + DHR, calibrated** | **16.14** | **30.69** | **29.97** | **30.69** | **21.14** | **40.00** | **0.910** |

Two more rows show the effect of the weather fix (section 7.5): the same ensemble with the earlier mixed weather source has CRPS 16.15 (all) and 30.67 (Nov–Feb).

The ensemble has the lowest CRPS of all models tested, in all seasons and in each of the 4 winters. It beats each member: GBM alone 17.06 (raw), MLP alone 17.77, DHR alone 18.08, ensemble 16.14. Its interval coverage (0.910) is right, where GBM alone has 0.852 and MLP alone 0.823 before calibration.

### 7.3 By winter

| Winter | Ensemble CRPS | Naive CRPS | Gain | Mean CRPS difference (DM, per origin) | DM p |
|---|---|---|---|---|---|
| 2022–23 (low) | 29.97 | 43.86 | −31.7 % | −13.63 | < 0.0001 |
| 2023–24 | 30.68 | 47.51 | −35.4 % | −16.75 | < 0.0001 |
| 2024–25 | 35.91 | 49.96 | −28.1 % | −14.27 | 0.0004 |
| 2025–26 | 25.48 | 41.64 | −38.8 % | −15.69 | < 0.0001 |

![CRPS by winter](img/report/v2_crps_by_winter.png)

*Figure 6. CRPS by winter for naive (grey), the calibrated ensemble (blue) and the ensemble with a 60-day level correction (red, a variant that was tested and not adopted, section 7.6).*

### 7.4 By horizon

| Horizon (days) | Naive CRPS | Ensemble CRPS | Change | Ensemble MAE | Ensemble cover90 |
|---|---|---|---|---|---|
| 1 | 15.89 | 12.73 | −19.9 % | 16.59 | 0.908 |
| 2 | 21.68 | 15.43 | −28.8 % | 20.23 | 0.912 |
| 3 | 23.87 | 16.16 | −32.3 % | 21.10 | 0.909 |
| 4 | 25.35 | 16.53 | −34.8 % | 21.44 | 0.905 |
| 5 | 26.62 | 17.02 | −36.1 % | 22.32 | 0.911 |
| 6 | 27.73 | 17.42 | −37.2 % | 22.87 | 0.914 |
| 7 | 28.27 | 17.74 | −37.3 % | 23.43 | 0.909 |

The gain grows with the horizon. The per-horizon DM test of the ensemble against naive gives p < 0.001 at every horizon.

### 7.5 Weather-source fix

The observed weather was rebuilt from ERA5 only (section 3.4), and the GBM and MLP backtests were run again. The scores did not change. The DM test of the new inputs against the old on the pooled CRPS gives:

| Model | CRPS difference (new − old) | p |
|---|---|---|
| GBM log, raw | +0.13 | 0.29 |
| MLP log, raw | −0.17 | 0.40 |
| Ensemble, calibrated | −0.01 | 0.83 |

The fix is a data-quality repair and does not raise accuracy.

### 7.6 A slow level correction was tested and rejected

A correction of the forecast level using the mean error of the last K = 60 days (K chosen on data before 2022) was tested on top of the ensemble. It costs CRPS in the backtest: +0.34 over all seasons (p = 0.031), +0.79 in normal winters (p = 0.022), +0.67 in the low winter (p = 0.63). K = 30 (+0.80, p = 0.0003) and K = 90 (+0.24, p = 0.068) are not better. It helps the DHR in the spring-2020 lockdown window (CRPS 21.97 to 12.53, no DM test). On the hold-out it lowered the ensemble CRPS from 33.21 to 24.05 (DM p = 0.0001). That result is post hoc: the correction was examined after the hold-out result was known, so it is not a confirmation. It is not part of the final model.

---

## 8. Untouched hold-out test

### 8.1 Protocol

The protocol was written and frozen (SHA-256 recorded) on 2026-12-16, **before any PM2.5 value after 2026-11-08 was downloaded or read**. It fixed:

- **Candidates.** GBM log calibrated (C1), equal-weight GBM + MLP + DHR calibrated (C2), DHR (C3) and naive (C4). Raw-interval GBM, raw-interval MLP and the raw ensemble were information rows and were not part of the choice.
- **Models.** Each model was fitted once on data to 2026-11-08 with the hyper-parameters of the 2026 refit. No refit and no tuning after that. Only the state (new lags, rolling values, observed weather, DHR state) was updated.
- **Primary metric.** Pooled CRPS over h = 1 to 7. Decision test: pooled DM test on one loss per origin (mean CRPS over h = 1–7), lag 7, two-sided, level 0.05, best against second-ranked candidate.
- **Reading rule.** If the best candidate is not significantly better than the second, the report says "not separable on this window".
- **Reporting rule.** The result is reported whatever it shows. No candidate, metric or window is added or removed afterwards. The scores were computed once.
- **Window.** First origin 2026-11-08, first scored target day 2026-11-09. Target days to 2026-12-15.

The hold-out used the frozen models with the earlier mixed weather source. It was not run again with the ERA5-only inputs.

**One deviation (dated before the data were read).** xKDR had no data after 2026-11-08. The hold-out PM2.5 values come from OpenAQ (the same CPCB stations). The cleaning rules, the 25 stations and the day rule are the same. A bridge check on the 60 overlap days (2026-09-02 to 2026-11-08) passed all criteria:

| Check | Result |
|---|---|
| Time alignment, shift −1 / 0 / +1 h (correlation) | 0.947 / 0.997 / 0.974, so shift 0 |
| Correlation of paired hourly values, all 25 stations | 0.991 to 0.998 (criterion ≥ 0.95) |
| Daily target, OpenAQ against frozen, correlation | 0.9998 (criterion ≥ 0.99) |
| Daily target, mean absolute difference | 0.71 µg/m³ at a mean level of 73.1 (criterion ≤ 3) |
| Days with a missing target | OpenAQ 8, xKDR 0 (OpenAQ misses whole hours) |

Before scoring, a leak test (largest difference 0.0) and a regression test against the earlier backtest forecasts (largest difference 0.0) passed for all four models.

### 8.2 Coverage of the window

The window has 37 target days (2026-11-09 to 2026-12-15). 35 have a valid target. 2026-12-06 and 2026-12-14 have too few valid hours and are not scored. The forecasts: 37 origins, 224 (origin, horizon) pairs in the common set, and 22 origins with all 7 target days valid. The window has 1 severe day (observed ≥ 250 µg/m³; highest 268.9 µg/m³), the first target day.

### 8.3 Result

| Rank | Candidate | CRPS | MAE | RMSE | cover90 |
|---|---|---|---|---|---|
| 1 | C4 Naive | 32.48 | 42.62 | 54.83 | 0.893 |
| 2 | C2 GBM + MLP + DHR, calibrated | 33.21 | 45.74 | 54.64 | 0.808 |
| 3 | C3 DHR | 40.03 | 53.70 | 63.22 | 0.817 |
| 4 | C1 GBM log, calibrated | 40.19 | 59.51 | 69.05 | 0.879 |
| (info) | I2 MLP log, raw intervals | 26.57 | 35.84 | 45.81 | 0.808 |

- **Decision test.** Naive against the ensemble, pooled DM on 22 origins: mean CRPS difference +4.74 (ensemble minus naive), DM statistic 0.43, **p = 0.668**. By the reading rule: **not separable on this window**. A supplementary moving-block bootstrap (not in the protocol) gives p = 0.478 for the same pair.
- The ensemble is better than DHR at 7 of 7 horizons (CRPS, p < 0.05) and better than GBM at 3 of 7. A bootstrap supplement agrees (p < 0.001 for both).
- The raw MLP row has the lowest CRPS (26.57). It was an information row, not a candidate, and was not tested.
- The ensemble intervals under-cover (0.808 against 0.90).

**CRPS by horizon:**

| Candidate | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|
| C1 GBM log, calibrated | 23.05 | 31.84 | 36.73 | 43.28 | 47.07 | 49.86 | 53.81 |
| C2 Ensemble, calibrated | 21.70 | 28.71 | 31.35 | 33.90 | 36.42 | 39.61 | 43.67 |
| C3 DHR | 24.82 | 34.98 | 38.98 | 42.33 | 44.87 | 47.72 | 49.80 |
| C4 Naive | 25.01 | 34.15 | 34.73 | 33.45 | 31.04 | 33.94 | 35.93 |

The ensemble has a lower CRPS than naive at h1 to h3 and a higher one at h4 to h7. This split was read after the result and is a description, not a test. Per-horizon DM tests show no significant difference between the ensemble and naive at any horizon.

**Mean bias** (observed minus point forecast, µg/m³; negative means the forecast is too high):

| Candidate | h1–2 | h3–4 | h5–7 |
|---|---|---|---|
| C1 GBM log, calibrated | −33.2 | −56.0 | −75.7 |
| C2 Ensemble, calibrated | −23.4 | −39.8 | −54.9 |
| C3 DHR | −29.4 | −49.7 | −63.6 |
| C4 Naive | −6.8 | −10.4 | −19.7 |

![Hold-out forecasts](img/report/holdout_forecast_vs_actual.png)

*Figure 7. Hold-out forecasts at h = 1 and h = 7 with the 90 % interval and the observed daily target. The red dotted line is 250 µg/m³. At h = 7 the observed values are mostly below the forecasts of the trained models.*

**Severe days.** With one severe day, the hit rate rests on one forecast. The ensemble had 1 hit and 9 false alarms (forecasts with a point value ≥ 250 on non-severe days). Naive had 1 hit and 13 false alarms.

### 8.4 Why the window was hard

The window mean of the target (9 Nov – 15 Dec) was **136.7 µg/m³ in 2026** against **201.4 µg/m³** as the 2018–2025 mean: −64.7 µg/m³ (−32.1 %, z = −3.33). It is the lowest of the 9 winters.

![Level by year](img/report/shift_level_by_year.png)

*Figure 8. Mean PM2.5 of the 25 core stations for 9 Nov – 15 Dec by year. The dashed line is the 2018–2025 mean (201.4 µg/m³). Colour shows the ENSO state of the preceding Sep–Nov.*

What the diagnosis found:

- **The models follow the seasonal level.** The bias of GBM and DHR follows the level anomaly of the winter. The slope is 1.03 (GBM, h1–7) and 0.87 (DHR) over 5 winters, with r ≥ 0.98. In 2022, a low winter, GBM was also too high by 40.5 µg/m³. The 2026 error is the same type, and larger.
- **The weather does not explain the low level.** In two independent sources, the 2026 window had the lowest wind of 9 winters, the most calm days and almost no rain. This weather favours high PM2.5. After a weather adjustment 2026 is still 42.1 % below the expected level (past winters range from −17.0 % to +11.7 %).
- **El Niño is not supported as the cause.** The ONI for Sep–Nov 2026 is +2.73 °C, the highest in the NOAA table since 1950. The published studies reviewed give the opposite sign (calmer, more polluted winters). In this record, the strong El Niño winter 2023 ran 5.5 % above the mean, and the correlation of ONI and the window anomaly over 2018–2025 is r = 0.06 (n = 8).
- **The cause of the low level is not proven.** The level was already low before the window: 25–30 % below the monthly mean in May and June, and 33 % below in October. The data support an emission or transport change that began earlier. No test separates the candidate causes.

---

## 9. Limits

**Hold-out.**

- The ensemble did not beat the naive forecast on the hold-out (CRPS 33.21 against 32.48, p = 0.67). The 33 % backtest gain did **not** carry over to this window. The hold-out is the only untouched test, and it is inconclusive.
- The ensemble intervals under-covered (0.808).
- The window has 35 valid days, 22 complete origins and 1 winter. The DM test has low power. Origins are strongly correlated.
- The hold-out used the earlier weather inputs and not the ERA5-only inputs. The hold-out PM2.5 comes from OpenAQ and not from the training source. The bridge check is good (r = 0.9998), but OpenAQ misses whole hours that xKDR has (8 of 68 overlap days had no valid target).
- The reading that the models follow the seasonal level comes from a diagnosis after the result. It is a measured description, not a pre-registered test.
- The level correction that lowered the hold-out CRPS (33.21 to 24.05) is post hoc. It costs CRPS in the backtest.

**Backtest.**

- The backtest is a rolling-origin test on one city-mean series. Other cities and single stations were not tested. The test period has only 4 full winters, and the Nov–Feb scores rest on them.
- Model choice, the ensemble and the calibration variant were selected on the backtest data. The DM p-values in the backtest are not corrected for multiple tests.
- The backtest used complete ERA5 weather up to the origin. ERA5 reaches users with a delay of about 5 to 6 days, so a live forecast lacks the newest days. The effect on accuracy is not tested.
- The backtest refits GBM and MLP every 14 days. The hold-out fits the models once, so the error can grow with the age of the fit.
- The quantile CRPS is an approximation. Seeds were run once, so small differences between rows can be noise.
- The calibration guarantee of conformal methods needs exchangeable scores. Seasonal change and later years break this. Nov–Feb per-horizon coverage after calibration is 0.888 to 0.922 for GBM.
- The JMA delivery-lag assumption is not verified (section 5.3).
- The feed defect in observed weather (section 3.4) was found late. Its effect on the old backtest is zero within noise, but the hold-out models were fitted with the old source.

**Data.**

- The forecast was not compared with official or operational forecasts (SAFAR, the IITM air-quality early warning system, CAMS). The only baselines are the benchmarks in section 6.
- The data hold no fire, traffic, industry, boundary-layer or satellite inputs. Station weather has gaps of 26 % to 43 % and was not used.
- The 2026 station list grows from 40 to 59. The target uses the fixed core set of 25 stations.
- Diwali dates come from published calendars. The 2018 date was not checked on a page. The stubble window (15 Oct – 30 Nov) is an analysis window, not a documented fact.
- The 2020 lockdown stays in the data. Its effect on the scores from 2022 is below 0.05 µg/m³ MAE for the seasonal regression and GBM.
- Spikes are flagged and kept. Real and false peaks were not separated.

---

## 10. Reproducibility

### 10.1 Files in `src/`

| File | Role |
|---|---|
| `src/build_hourly.py` | Builds the hourly PM2.5 table per station in IST, with quality flags (cap, flat run, low value, spike, cross-station outlier), the station list and the weather series. 2018–2025 from the mirror, 2026 from xKDR. Checks the hour rule and the 2025 splice. |
| `src/build_city_daily.py` | Builds the city series (hourly and daily) and the station daily series. Defines the core station set (≥ 85 % valid hours in every year 2019–2025) and the day rule (≥ 18 valid hours). |
| `src/build_fixed_lead_weather.py` | Builds the daily fixed-lead weather-forecast series `<var>_L<K>` from the raw Open-Meteo Previous Runs JSON. Uses IST hours 00–22 so that K = h is safe. |
| `src/pm25bt.py` | Rolling-origin backtest framework: the data cut, the `Forecaster` base class, benchmarks, Box–Cox/log transforms, scores (MAE, RMSE, MASE, CRPS, cover90), the DM test with the HLN correction, season groups. |
| `src/pm25stat.py` | Statistical models: TSLM, ETS, STL + ETS, ARIMA, SARIMA, DHR and regression with ARIMA errors and weather. Parameters are estimated at refit origins and the state is updated between them. |
| `src/gbm3c.py` | LightGBM model: features, direct strategy, 19 quantile models per horizon, random search with time-series cross-validation. |
| `src/ml_common.py` | Shared feature code for the MLP and the other learned models. Contains the leak check (features from the cut history equal features from the full data). |
| `src/c3nn_models.py` | MLP and N-HiTS in PyTorch with quantile (pinball) loss, five-seed ensemble. |
| `src/run_ml.py` | Fit-once, roll-forward runner (`gbm`, `mlp`, `dhr`, `naive`). It fits at the first origin and updates only the state afterwards. It has a built-in leak test and was used for the hold-out run. |

### 10.2 Order of work

1. `build_hourly.py` → `build_city_daily.py`: hourly station table, then the daily target.
2. `build_fixed_lead_weather.py`: forecast-weather inputs.
3. Backtest: subclass `bt.Forecaster` (or use `GBM3c`, `NNForecaster`, `DynReg`) and call `bt.backtest(model_factory, data, first_origin="2022-01-01", refit_every=..., horizon=7)`. Then `bt.scores(...)` and `bt.dm_table_crps(...)`.
4. Hold-out style run: `python -I src/run_ml.py <gbm|mlp|dhr|naive> --root <dir with data/processed> --out <output dir>`.

```python
import pm25bt as bt
class MyModel(bt.Forecaster):
    name = "mymodel"
    def fit(self, hist): ...            # hist.y, hist.x_past, hist.fc, hist.origin
    def predict(self, hist, horizon):   # return bt.Forecast(point[H], quantiles[H, 19])
        ...
data = bt.load_data()
fc = bt.backtest(MyModel, data, first_origin="2022-01-01", refit_every=28, horizon=7)
bt.scores(fc, bt.mase_scale(data.y))
```

### 10.3 Settings of the final model

| Item | Value |
|---|---|
| GBM hyper-parameters, 2026 refit | num_leaves 16, learning_rate 0.02, n_estimators 400, min_child_samples 20, colsample_bytree 0.5, reg_lambda 0.0, subsample 0.7 |
| MLP hyper-parameters, 2026 refit | hidden 128, dropout 0.3, weight decay 0.01, learning rate 0.001, 1 hidden layer; batch size 128, 60 epochs, 5 seeds |
| DHR | log transform, K = 6 yearly Fourier pairs, ARMA(2,1) errors, refit every 91 origins |
| Quantile levels | 0.05 to 0.95 in steps of 0.05 (19) |
| Calibration | multiplicative CQR, expanding window, ≥ 100 past scores |
| Horizons | 1 to 7 days |
| Python packages | `requirements.txt` (numpy, pandas, pyarrow, scipy, statsmodels, lightgbm, torch, joblib) |

### 10.4 Not in `src/`

The conformal calibration, the combination of the three members and the scoring scripts that produced the tables in sections 7 and 8 are described in this report and are not part of `src/`. The raw data downloads and the pre-trained-model runs are not in `src/` either.

### 10.5 Run time

On a 4-thread CPU, one GBM refit takes about 19 s and one MLP refit (5 seeds) about 21 s. The whole DHR backtest takes 43 s.
