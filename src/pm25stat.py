"""Stage 3b: statistical models (FPP) for the backtest framework `pm25bt`.

All models use only information at the origin (history y[:o], observed weather x_past[:o], fixed-lead weather forecasts with lead K >= h).
Parameters are estimated at the refit origins. Between refits the parameters stay fixed and the state is updated with the new observations
(statsmodels `extend` for ARIMA, `smooth` for ETS), so a forecast at each origin uses the newest history.

Classes: TSLM (regression with Fourier terms and lags, direct per horizon), ETSFC (ETS), STLETS (STL + ETS), DynReg (ARIMA / SARIMA / dynamic harmonic regression /
regression with ARIMA errors and weather).
Every class with a log transform also returns `point_ba` (bias-adjusted back-transform, exp(mu + var/2)) in `extra`.
"""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from scipy import stats
import pm25bt as bt

warnings.filterwarnings("ignore")
ZQ = stats.norm.ppf(bt.QLEVELS)
FLOOR = 0.5   # lower bound of a forecast in ug/m3 on the original scale


def _tr(name):
    return bt.BoxCox(0.0) if name == "log" else bt.Identity()


def gauss_out(tr, mu, sd):
    """mu, sd arrays (H,) on the model scale -> Forecast with Gaussian quantiles back-transformed; bias-adjusted point for log."""
    mu = np.asarray(mu, float); sd = np.asarray(sd, float)
    Q = tr.inv(mu[:, None] + sd[:, None] * ZQ[None, :])
    Q = np.maximum(Q, FLOOR)
    pt = np.maximum(tr.inv(mu), FLOOR)
    extra = {"point_ba": np.exp(mu + 0.5 * sd ** 2)} if isinstance(tr, bt.BoxCox) else None
    return bt.Forecast(pt, Q, extra)


def fourier_cols(idx: pd.DatetimeIndex, K: int, period=365.25) -> pd.DataFrame:
    t = (idx - pd.Timestamp("2000-01-01")).days.to_numpy()
    c = {}
    for k in range(1, K + 1):
        c[f"s{k}"] = np.sin(2 * np.pi * k * t / period); c[f"c{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(c, index=idx)


# ------------------------------------------------------------------ time-series regression (direct, per horizon)
class TSLM(bt.Forecaster):
    """z[s+h] = b0 + yearly Fourier(K) + b1 z[s] + b2 mean7 (+ b3 mean28) ; OLS per horizon. Intervals: empirical quantiles of the in-sample residuals."""
    def __init__(self, K, spec, transform, name):
        self.K, self.spec, self.tr, self.name = K, spec, _tr(transform), name
        self.coef, self.resq, self.resvar = {}, {}, {}
        self.log = []

    def _X(self, z, dates_o, h):
        zz = z.ffill(limit=3); m7 = z.rolling(7, min_periods=4).mean().ffill(limit=3); m28 = z.rolling(28, min_periods=14).mean().ffill(limit=3)
        tgt = dates_o + pd.Timedelta(days=h)
        cols = [np.ones(len(dates_o)), *bt.fourier(tgt, self.K).T] if self.K else [np.ones(len(dates_o))]
        cols.append(zz.reindex(dates_o).to_numpy()); cols.append(m7.reindex(dates_o).to_numpy())
        if "m28" in self.spec: cols.append(m28.reindex(dates_o).to_numpy())
        return np.column_stack(cols), tgt

    def fit(self, hist):
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index)
        for h in range(1, 8):
            do = z.index[: len(z) - h]; X, tgt = self._X(z, do, h); yv = z.reindex(tgt).to_numpy()
            ok = ~np.isnan(X).any(axis=1) & ~np.isnan(yv)
            b, *_ = np.linalg.lstsq(X[ok], yv[ok], rcond=None); r = yv[ok] - X[ok] @ b
            self.coef[h] = b; self.resq[h] = np.quantile(r, bt.QLEVELS); self.resvar[h] = float(r.var(ddof=X.shape[1]))
        self.log.append(dict(origin=str(hist.origin.date()), n=int(len(z))))

    def predict(self, hist, horizon):
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index)
        mu, Q = [], []
        for h in range(1, horizon + 1):
            X, _ = self._X(z, pd.DatetimeIndex([hist.origin]), h); m = float(X[0] @ self.coef[h]); mu.append(m); Q.append(self.tr.inv(m + self.resq[h]))
        mu = np.array(mu); pt = np.maximum(self.tr.inv(mu), FLOOR)
        extra = {"point_ba": np.exp(mu + 0.5 * np.array([self.resvar[h] for h in range(1, horizon + 1)]))} if isinstance(self.tr, bt.BoxCox) else None
        return bt.Forecast(pt, np.maximum(np.array(Q), FLOOR), extra)


# ------------------------------------------------------------------ ETS
def _pi_sd(summary):
    return (summary["pi_upper"].to_numpy() - summary["pi_lower"].to_numpy()) / (2 * stats.norm.ppf(0.975))


class ETSFC(bt.Forecaster):
    """ETS from statsmodels, parameters estimated at refits, filtered over the full history with fixed parameters at every origin.
    Missing days are filled with the last value (causal)."""
    def __init__(self, error, trend, damped, seasonal, transform, name, period=7):
        self.kw = dict(error=error, trend=trend, damped_trend=damped, seasonal=seasonal, seasonal_periods=period if seasonal else None)
        self.tr, self.name = _tr(transform), name; self.params = None; self.log = []

    def _series(self, hist):
        return pd.Series(self.tr.fwd(hist.y.to_numpy())).ffill().bfill()

    def fit(self, hist):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        s = self._series(hist)
        r = ETSModel(s, **self.kw).fit(disp=False, maxiter=500, full_output=False)
        self.params = r.params; self.log.append(dict(origin=str(hist.origin.date()), aicc=float(r.aicc), alpha=float(r.params.iloc[0])))

    def predict(self, hist, horizon):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        s = self._series(hist); n = len(s)
        r = ETSModel(s, **self.kw).smooth(self.params)
        sf = r.get_prediction(start=n, end=n + horizon - 1).summary_frame(alpha=0.05)
        return gauss_out(self.tr, sf["mean"].to_numpy(), _pi_sd(sf))


class STLETS(bt.Forecaster):
    """STL (period 365, robust) on log y at the refit origin; the seasonal component is repeated forward (value of the same day one year earlier);
    ETS(A,N,N) on the seasonally adjusted series, parameters fixed between refits (FPP: STL + ETS)."""
    def __init__(self, name="stl365+ets(A,N,N)", trend=None, damped=False, period=365, seasonal=1001):
        self.name, self.trend, self.damped, self.period, self.swin = name, trend, damped, period, seasonal; self.tr = bt.BoxCox(0.0); self.log = []

    def _seas(self, dates):
        end = self.fit_end; S = self.S; out = np.empty(len(dates))
        for i, d in enumerate(dates):
            if d <= end: out[i] = S.get(d, np.nan)
            else:
                k = int(np.ceil((d - end).days / self.period)); out[i] = S.get(d - pd.Timedelta(days=self.period * k), np.nan)
        return out

    def fit(self, hist):
        from statsmodels.tsa.seasonal import STL
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index).ffill().bfill()
        st = STL(z, period=self.period, seasonal=self.swin, robust=True).fit()   # seasonal=1001: almost periodic (average over all earlier years)
        self.S = st.seasonal; self.fit_end = z.index[-1]
        adj = (z - st.seasonal).reset_index(drop=True)
        r = ETSModel(adj, error="add", trend=self.trend, damped_trend=self.damped).fit(disp=False)
        self.params = r.params; self.log.append(dict(origin=str(hist.origin.date()), aicc=float(r.aicc), alpha=float(r.params.iloc[0])))

    def predict(self, hist, horizon):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index).ffill().bfill()
        adj = (z - self._seas(z.index)).reset_index(drop=True); n = len(adj)
        r = ETSModel(adj, error="add", trend=self.trend, damped_trend=self.damped).smooth(self.params)
        sf = r.get_prediction(start=n, end=n + horizon - 1).summary_frame(alpha=0.05)
        fut = hist.origin + pd.to_timedelta(np.arange(1, horizon + 1), unit="D")
        return gauss_out(self.tr, sf["mean"].to_numpy() + self._seas(fut), _pi_sd(sf))


# ------------------------------------------------------------------ ARIMA family and regression with ARIMA errors
WVAR_TR = {"ws": lambda v: np.log(np.clip(v, 0.1, None)), "precip": lambda v: np.log1p(np.clip(v, 0, None))}
LOCK = (pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"))


class DynReg(bt.Forecaster):
    """ARIMA / SARIMA / DHR / regression with ARIMA errors via statsmodels ARIMA (state-space).
    order, sorder : (p,d,q), (P,D,Q,m)
    K_year        : yearly Fourier terms (int) ; K_select: list of K to choose from by AICc at each refit (weather-free model)
    weather       : None | 'lead' (one model per horizon h, regressors = forecast at lead K = h, trained on the same forecasts)
                    | 'obs' (one model trained on observed weather; at forecast time the forecast with lead K = j is used for day o+j)
    wvars         : candidate weather variables; if select_w, backward elimination by AICc at each refit
    start         : first training day (weather models: 2021-03-01, start of the JMA forecast archive)
    lockdown      : 'keep' | 'dummy' | 'drop'  (25 Mar - 31 May 2020)"""
    def __init__(self, name, order, transform="log", sorder=(0, 0, 0, 0), K_year=0, K_select=None, weather=None, wvars=("t2m", "rh", "ws", "sp", "precip"),
                 select_w=True, start=None, lockdown="keep", trend="c", bias_correct=True):
        self.bias_correct = bias_correct
        self.name, self.order, self.sorder, self.tr = name, order, sorder, _tr(transform)
        self.K_year, self.K_select, self.weather, self.wvars_all, self.select_w = K_year, K_select, weather, tuple(wvars), select_w
        self.start = pd.Timestamp(start) if start else None; self.lockdown = lockdown; self.trend = trend
        self.models = {}; self.log = []; self._sel = None   # K and weather set are chosen at the first refit only (cost); parameters are re-estimated at every refit

    # ---- exog
    def _wframe(self, hist, h):
        """weather regressors (transformed, not yet standardised) for all dates up to origin+horizon. Causal fill (last value), remaining NaN -> column mean later."""
        idx = pd.date_range(hist.y.index[0] if self.start is None else self.start, hist.origin + pd.Timedelta(days=7), freq="D")
        cols = {}
        for v in self.wvars:
            f = WVAR_TR.get(v, lambda x: x)
            if self.weather == "lead":
                s = f(hist.fc[f"{v}_L{h}"].reindex(idx))
            else:  # obs: observed up to origin, forecast lead K = j for day origin + j, minus the bias of lead j over the last 365 matured days (causal)
                s = f(hist.x_past[v].reindex(idx)).copy()
                for j in range(1, 8):
                    d = hist.origin + pd.Timedelta(days=j)
                    b = 0.0
                    if self.bias_correct:
                        both = pd.concat([f(hist.fc[f"{v}_L{j}"]), f(hist.x_past[v])], axis=1).loc[:hist.origin].dropna().tail(365)
                        b = float((both.iloc[:, 0] - both.iloc[:, 1]).mean()) if len(both) > 30 else 0.0
                    s.loc[d] = f(hist.fc_for(v, j)) - b
            cols[v] = s
        return pd.DataFrame(cols, index=idx).ffill()

    def _X(self, hist, h, dates, K, wvars, scal):
        parts = []
        if K: parts.append(fourier_cols(dates, K))
        if self.lockdown == "dummy": parts.append(pd.DataFrame({"lock": ((dates >= LOCK[0]) & (dates <= LOCK[1])).astype(float)}, index=dates))
        if wvars:
            W = self._wframe_cache.reindex(dates)[list(wvars)]
            W = (W - scal["mean"][list(wvars)]) / scal["sd"][list(wvars)]
            parts.append(W.fillna(0.0))
        return pd.concat(parts, axis=1) if parts else None

    def _endog(self, hist):
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index)
        if self.start is not None: z = z.loc[self.start:]
        z = z.copy()
        if self.lockdown == "drop": z.loc[LOCK[0]:LOCK[1]] = np.nan
        return z.asfreq("D")

    def _fit1(self, z, X):
        from statsmodels.tsa.arima.model import ARIMA
        return ARIMA(z, order=self.order, seasonal_order=self.sorder, exog=X, trend=self.trend if self.order[1] == 0 else "n").fit()

    # ---- fit
    def fit(self, hist):
        z = self._endog(hist); dates = z.index; info = dict(origin=str(hist.origin.date()), n=int(len(z)))
        self.fit_end = dates[-1]; K = self.K_year
        scal = None; wv = ()
        if self.weather:
            self.wvars = self.wvars_all
            self._wframe_cache = self._wframe(hist, 1)
            W = self._wframe_cache.reindex(dates); scal = dict(mean=W.mean(), sd=W.std().replace(0, 1.0))
        if self._sel is not None:
            K, wv = self._sel; self.K = K; info["K"] = K; info["reused_selection"] = True
            if self.weather: info["wvars"] = list(wv)
            return self._final_fit(hist, z, dates, K, wv, scal, info)
        if self.K_select:
            best = None
            for k in self.K_select:
                try:
                    m = self._fit1(z, self._X(hist, 1, dates, k, (), scal) if k or self.lockdown == "dummy" else None)
                except Exception: continue
                if best is None or m.aicc < best[0]: best = (m.aicc, k)
            K = best[1]; info["K_aicc"] = round(best[0], 1)
        self.K = K; info["K"] = K
        if self.weather:
            wv = list(self.wvars_all)
            if self.select_w:
                h0 = 1
                def aic(vs):
                    self.wvars = self.wvars_all; self._wframe_cache = self._wframe(hist, h0)
                    return self._fit1(z, self._X(hist, h0, dates, K, vs, scal)).aicc if (vs or K) else self._fit1(z, None).aicc
                cur = aic(tuple(wv))
                while wv:
                    trials = [(aic(tuple(x for x in wv if x != v)), v) for v in wv]
                    a, v = min(trials)
                    if a < cur: cur = a; wv.remove(v)
                    else: break
            info["wvars"] = list(wv)
        self._sel = (K, tuple(wv))
        return self._final_fit(hist, z, dates, K, wv, scal, info)

    def _final_fit(self, hist, z, dates, K, wv, scal, info):
        self.sel_w = tuple(wv); self.scal = scal
        self.models = {}
        hs = range(1, 8) if self.weather == "lead" else [0]
        for h in hs:
            if self.weather: self._wframe_cache = self._wframe(hist, h or 1)
            X = self._X(hist, h or 1, dates, K, self.sel_w, scal)
            self.models[h] = self._fit1(z, X)
        info["aicc"] = round(float(self.models[min(self.models)].aicc), 1)
        self.log.append(info)

    # ---- predict
    def predict(self, hist, horizon):
        z = self._endog(hist); o = hist.origin
        new = z.loc[self.fit_end + pd.Timedelta(days=1):]
        mu = np.zeros(horizon); var = np.zeros(horizon)
        for h in range(1, horizon + 1):
            key = h if self.weather == "lead" else 0
            if key in self.models and (self.weather == "lead" or h == 1):
                res = self.models[key]
                steps = h if self.weather == "lead" else horizon
                if self.weather: self.wvars = self.wvars_all; self._wframe_cache = self._wframe(hist, h)
                fdates = pd.date_range(o + pd.Timedelta(days=1), periods=steps, freq="D")
                if len(new):
                    Xn = self._X(hist, h, new.index, self.K, self.sel_w, self.scal)
                    res = res.extend(new, exog=Xn)
                Xf = self._X(hist, h, fdates, self.K, self.sel_w, self.scal)
                fc = res.get_forecast(steps, exog=Xf)
                m = fc.predicted_mean.to_numpy(); v = fc.var_pred_mean.to_numpy()
                if self.weather == "lead": mu[h - 1], var[h - 1] = m[-1], v[-1]
                else: mu[:], var[:] = m, v
        return gauss_out(self.tr, mu, np.sqrt(var))
