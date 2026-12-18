"""Stage 3a: rolling-origin backtest framework for daily PM2.5 (expanding window).

Origin o = end of IST day o. The data known at o are:
  y[:o]          daily target up to and including day o (day o is complete at 24:00 IST)
  x_past[:o]     observed weather up to and including day o
  fc[d, var_L<K>] fixed-lead weather forecasts. For target day d > o only leads K >= d - o are visible
                 (a forecast with a shorter lead is issued after o). For d <= o all leads are visible.
A model never sees anything else. The framework cuts the data; the model cannot reach the future.

Plug in a model: subclass Forecaster, implement fit(hist) and predict(hist, horizon) -> Forecast.
Run:  fc = backtest(model_factory, data, first_origin, refit_every, horizon)  ->  DataFrame in long form
Score: scores(fc, scale), dm_test(...).  Tests: python scripts/310_test_framework.py
"""
from __future__ import annotations
import dataclasses
import numpy as np, pandas as pd
from scipy import stats, optimize

QLEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)          # 19 levels; mean pinball x 2 approximates CRPS
SEASONS = {"NovFeb": (11, 12, 1, 2), "MarMay": (3, 4, 5), "JunSep": (6, 7, 8, 9), "Oct": (10,)}


# ------------------------------------------------------------------ data containers
@dataclasses.dataclass
class Data:
    y: pd.Series                       # daily target, DatetimeIndex (IST dates), NaN = missing
    x_past: pd.DataFrame | None = None  # observed daily weather
    fc: pd.DataFrame | None = None      # fixed-lead forecasts, columns '<var>_L<K>', index = valid (target) day


@dataclasses.dataclass
class History:
    origin: pd.Timestamp
    y: pd.Series
    x_past: pd.DataFrame | None
    fc: pd.DataFrame | None            # rows up to origin + horizon; leads that are not known at the origin are NaN

    def fc_for(self, var: str, h: int) -> float:
        """Forecast of weather variable `var` for day origin+h at the shortest lead that is known at the origin (K = h)."""
        d = self.origin + pd.Timedelta(days=h)
        return float(self.fc.at[d, f"{var}_L{h}"]) if (self.fc is not None and d in self.fc.index) else np.nan


@dataclasses.dataclass
class Forecast:
    point: np.ndarray                              # shape (H,)
    quantiles: np.ndarray | None = None            # shape (H, len(QLEVELS)) or None
    extra: dict | None = None                      # optional named arrays of shape (H,); written as extra columns by backtest()


class Forecaster:
    name = "model"

    def fit(self, hist: History) -> None:           # optional
        pass

    def predict(self, hist: History, horizon: int) -> Forecast:
        raise NotImplementedError


def make_history(data: Data, origin: pd.Timestamp, horizon: int) -> History:
    y = data.y.loc[:origin]
    xp = data.x_past.loc[:origin] if data.x_past is not None else None
    fc = None
    if data.fc is not None:
        end = origin + pd.Timedelta(days=horizon)
        fc = data.fc.loc[:end].copy()
        for h in range(1, horizon + 1):
            d = origin + pd.Timedelta(days=h)
            if d in fc.index:
                bad = [c for c in fc.columns if int(c.rsplit("_L", 1)[1]) < h]   # lead K < h is issued after the origin
                fc.loc[d, bad] = np.nan
    return History(origin, y, xp, fc)


# ------------------------------------------------------------------ backtest
def backtest(factory, data: Data, first_origin="2022-01-01", last_origin=None, refit_every=7, horizon=7, origin_step=1, progress=False) -> pd.DataFrame:
    """Expanding window. Model is refit at the first origin and then every `refit_every` origins (counted in origins).
    Predictions use the newest history at every origin. Returns long table: origin, h, target_date, y_true, point, q05..q95."""
    idx = data.y.index
    first_origin = pd.Timestamp(first_origin)
    last_origin = pd.Timestamp(last_origin) if last_origin is not None else idx.max() - pd.Timedelta(days=1)
    origins = pd.date_range(first_origin, last_origin, freq=f"{origin_step}D")
    model = factory()
    rows = []
    for i, o in enumerate(origins):
        hist = make_history(data, o, horizon)
        if i % refit_every == 0:
            model.fit(hist)
        f = model.predict(hist, horizon)
        for h in range(1, horizon + 1):
            d = o + pd.Timedelta(days=h)
            yt = data.y.get(d, np.nan)
            rec = dict(origin=o, h=h, target_date=d, y_true=yt, point=f.point[h - 1])
            for k_, v_ in (f.extra or {}).items():
                rec[k_] = v_[h - 1]
            if f.quantiles is not None:
                for q, v in zip(QLEVELS, f.quantiles[h - 1]):
                    rec[f"q{int(round(q * 100)):02d}"] = v
            rows.append(rec)
        if progress and i % 200 == 0:
            print(" origin", o.date(), flush=True)
    out = pd.DataFrame(rows)
    out["model"] = getattr(model, "name", "model")
    return out


# ------------------------------------------------------------------ metrics
def mase_scale(y: pd.Series, end="2021-12-31") -> float:
    """In-sample one-step naive MAE on data up to `end` (fixed, before the first origin)."""
    s = y.loc[:end]
    return float(s.diff().abs().mean())


def season_of(dates: pd.Series) -> pd.Series:
    m = dates.dt.month
    out = pd.Series("MarMay", index=dates.index)
    for k, ms in SEASONS.items():
        out[m.isin(ms)] = k
    return out


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def add_losses(fc: pd.DataFrame, scale: float) -> pd.DataFrame:
    f = fc[fc.y_true.notna() & fc.point.notna()].copy()
    f["err"] = f.y_true - f.point
    f["ae"] = f.err.abs()
    f["se"] = f.err ** 2
    f["season"] = season_of(f.target_date)
    qc = [c for c in f.columns if c.startswith("q") and c[1:].isdigit()]
    if qc:
        taus = np.array([int(c[1:]) / 100 for c in qc])
        Q = f[qc].to_numpy()
        yv = f.y_true.to_numpy()[:, None]
        f["crps"] = 2 * np.mean(np.maximum(taus * (yv - Q), (taus - 1) * (yv - Q)), axis=1)
        f["cover90"] = ((f.y_true >= f["q05"]) & (f.y_true <= f["q95"])).astype(float)
    f["ase"] = f.ae / scale
    return f


def scores(fc: pd.DataFrame, scale: float, by=("h",), seasons=True) -> pd.DataFrame:
    """MAE, RMSE, MASE, CRPS (quantile approximation), 90 % coverage. Per horizon, and per season group."""
    f = add_losses(fc, scale)
    aggs = dict(n=("ae", "size"), MAE=("ae", "mean"), RMSE=("se", lambda s: float(np.sqrt(s.mean()))), MASE=("ase", "mean"))
    if "crps" in f:
        aggs.update(CRPS=("crps", "mean"), cover90=("cover90", "mean"))
    parts = [f.groupby(list(by)).agg(**aggs).assign(season="all")]
    if seasons:
        parts.append(f.groupby(["season"] + list(by)).agg(**aggs).reset_index().set_index(list(by)))
        nf = f[f.season == "NovFeb"]
        ot = f[f.season != "NovFeb"]
        parts.append(nf.groupby(list(by)).agg(**aggs).assign(season="NovFeb"))
        parts.append(ot.groupby(list(by)).agg(**aggs).assign(season="Mar-Oct"))
    R = pd.concat(parts).reset_index()
    R = R.drop_duplicates(subset=list(by) + ["season"], keep="first")
    R.insert(0, "model", fc["model"].iloc[0] if "model" in fc else "")
    return R


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int, power: int = 1):
    """Diebold-Mariano test with Harvey-Leybourne-Newbold correction. H0: equal expected loss (|e|^power).
    Returns (mean loss difference L1-L2, DM statistic, two-sided p). Negative mean: model 1 is better."""
    return dm_test_loss(np.abs(np.asarray(e1)) ** power, np.abs(np.asarray(e2)) ** power, h)


def dm_test_loss(l1, l2, h: int):
    """Same test on two per-forecast loss series (for example CRPS). Matched by position."""
    d = np.asarray(l1, float) - np.asarray(l2, float)
    d = d[~np.isnan(d)]
    n = len(d)
    dbar = d.mean()
    g0 = np.mean((d - dbar) ** 2)
    var = g0
    for k in range(1, h):
        gk = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2 * gk
    var = max(var, 1e-12) / n
    dm = dbar / np.sqrt(var)
    hl = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm = dm * hl
    p = 2 * stats.t.sf(abs(dm), n - 1)
    return float(dbar), float(dm), float(p)


def dm_table_crps(fcs: dict, ref: str, scale: float, by_season=False) -> pd.DataFrame:
    """DM test on CRPS (quantile approximation) of each model vs `ref`, per horizon, matched origins."""
    L = {k: add_losses(v, scale).set_index(["origin", "h"]) for k, v in fcs.items()}
    rows = []
    for k in fcs:
        if k == ref:
            continue
        j = L[ref][["crps", "season"]].join(L[k][["crps"]], lsuffix="_ref", rsuffix="_m", how="inner")
        groups = [("all", j)] + ([("NovFeb", j[j.season == "NovFeb"]), ("Mar-Oct", j[j.season != "NovFeb"])] if by_season else [])
        for sname, jj in groups:
            for h, g in jj.groupby(level="h"):
                dbar, dm, p = dm_test_loss(g.crps_m.to_numpy(), g.crps_ref.to_numpy(), h)
                rows.append(dict(model=k, ref=ref, season=sname, h=h, n=len(g), mean_crps_diff=dbar, DM=dm, p=p))
    return pd.DataFrame(rows)


def dm_table(fcs: dict, ref: str, scale: float, power=1, by_season=False) -> pd.DataFrame:
    """DM test of each model vs `ref`, per horizon (and optional season group), on matched origins."""
    L = {k: add_losses(v, scale).set_index(["origin", "h"]) for k, v in fcs.items()}
    rows = []
    for k in fcs:
        if k == ref:
            continue
        j = L[ref][["err", "season"]].join(L[k][["err"]], lsuffix="_ref", rsuffix="_m", how="inner")
        groups = [("all", j)] + ([("NovFeb", j[j.season == "NovFeb"]), ("Mar-Oct", j[j.season != "NovFeb"])] if by_season else [])
        for sname, jj in groups:
            for h, g in jj.groupby(level="h"):
                dbar, dm, p = dm_test(g.err_m.to_numpy(), g.err_ref.to_numpy(), h, power)
                rows.append(dict(model=k, ref=ref, season=sname, h=h, n=len(g), mean_loss_diff=dbar, DM=dm, p=p))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ transforms (Guerrero 1993, as in FPP)
class Identity:
    name = "none"
    def fwd(self, y): return np.asarray(y, float)
    def inv(self, z): return np.asarray(z, float)


class BoxCox:
    def __init__(self, lam):
        self.lam = float(lam); self.name = "log" if lam == 0 else f"boxcox({lam:.3f})"
    def fwd(self, y):
        y = np.asarray(y, float)
        return np.log(y) if self.lam == 0 else (y ** self.lam - 1) / self.lam
    def inv(self, z):
        z = np.asarray(z, float)
        return np.exp(z) if self.lam == 0 else np.maximum(self.lam * z + 1, 1e-9) ** (1 / self.lam)


def guerrero_lambda(y: pd.Series, period: int, bounds=(-1.0, 2.0)) -> float:
    """Guerrero: split into non-overlapping subseries of length `period`; choose lambda that minimises the CV of sd_i / mean_i^(1-lambda)."""
    v = y.dropna().to_numpy()
    n = (len(v) // period) * period
    blocks = v[len(v) - n:].reshape(-1, period)
    m = blocks.mean(axis=1); s = blocks.std(axis=1, ddof=1)
    def cv(lam):
        r = s / m ** (1 - lam)
        return r.std(ddof=1) / r.mean()
    res = optimize.minimize_scalar(cv, bounds=bounds, method="bounded")
    return float(res.x)


# ------------------------------------------------------------------ benchmark methods (FPP chapter 5). All use only history ex-ante.
def _asof_point(method: str, y: np.ndarray, h: int) -> np.ndarray:
    """Forecast of y[s+h] made at s (uses y[:s+1] only), for every s. Missing values: last valid value (naive family) or valid-only moments."""
    n = len(y)
    f = np.full(n, np.nan)
    valid = ~np.isnan(y)
    if method == "mean":
        cs = np.cumsum(np.where(valid, y, 0.0)); cn = np.cumsum(valid)
        f = np.where(cn > 0, cs / np.maximum(cn, 1), np.nan)
    elif method == "naive":
        last = pd.Series(y).ffill().to_numpy(); f = last
    elif method in ("snaive7", "snaive364"):
        m = 7 if method == "snaive7" else 364
        k = int(np.ceil(h / m))
        # value at date (s+h) - k*m is at index s+h-k*m  <= s
        idx = np.arange(n) + h - k * m
        f = np.where((idx >= 0), y[np.clip(idx, 0, n - 1)], np.nan)
    elif method == "drift":
        yy = pd.Series(y).ffill().to_numpy()
        fv = np.argmax(valid) if valid.any() else 0
        t = np.arange(n)
        slope = (yy - y[fv]) / np.maximum(t - fv, 1)
        slope[t <= fv] = 0.0
        f = yy + h * slope
    return f


class Benchmark(Forecaster):
    """mean, naive, snaive7, snaive364, drift. Prediction intervals: empirical quantiles of the method's own in-sample h-step errors (ex-ante)."""
    def __init__(self, method, transform=None):
        self.method = method; self.tr = transform or Identity()
        self.name = method if isinstance(self.tr, Identity) else f"{method}|{self.tr.name}"

    def predict(self, hist, horizon):
        y = hist.y.to_numpy()
        z = self.tr.fwd(y)
        n = len(z)
        pts, qs = [], []
        for h in range(1, horizon + 1):
            fz = _asof_point(self.method, z, h)
            point_z = fz[-1]
            # in-sample errors: forecast made at s for s+h, only if s+h <= n-1
            err = z[h:] - fz[: n - h]
            err = err[~np.isnan(err)]
            if len(err) > 30:
                qz = point_z + np.quantile(err, QLEVELS)
            else:
                qz = np.full(len(QLEVELS), np.nan)
            pts.append(float(self.tr.inv(point_z))); qs.append(self.tr.inv(qz))
        return Forecast(np.array(pts), np.array(qs))


# ------------------------------------------------------------------ simple seasonal regression (direct, per horizon)
def fourier(dates: pd.DatetimeIndex, K: int) -> np.ndarray:
    t = dates.dayofyear.to_numpy() / 365.25
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)]
    return np.column_stack(cols) if cols else np.zeros((len(dates), 0))


class SeasonalRegression(Forecaster):
    """z[s+h] = b0 + yearly Fourier(K) + b1*z[s] + b2*mean(z[s-6..s]) (+ lockdown dummies) ; one OLS per horizon h.
    z = transform(y). Trained on pairs whose target day s+h <= refit origin. lockdown: 'keep' | 'dummy' | 'drop'.
    Intervals: empirical quantiles of in-sample residuals of each horizon."""
    def __init__(self, K=3, transform=None, lockdown="keep", lock_start="2020-03-25", lock_end="2020-05-31", extra=None, name=None):
        self.K, self.tr, self.lockdown = K, transform or Identity(), lockdown
        self.ls, self.le = pd.Timestamp(lock_start), pd.Timestamp(lock_end)
        self.extra = extra
        self.name = name or f"seasreg(K={K},{self.tr.name},lock={lockdown})"
        self.coef = {}; self.resq = {}

    def _feats(self, z: pd.Series, dates_o: pd.DatetimeIndex, h: int):
        zz = z.ffill(limit=3)
        m7 = z.rolling(7, min_periods=4).mean().ffill(limit=3)
        lag0 = zz.reindex(dates_o).to_numpy(); mm = m7.reindex(dates_o).to_numpy()
        tgt = dates_o + pd.Timedelta(days=h)
        X = np.column_stack([np.ones(len(dates_o)), fourier(tgt, self.K), lag0, mm])
        if self.lockdown == "dummy":
            inl = pd.Series(((z.index >= self.ls) & (z.index <= self.le)).astype(float), index=z.index)
            lw = inl.rolling(7, min_periods=1).max().reindex(dates_o).to_numpy()      # origin window touches the lockdown
            dt = ((tgt >= self.ls) & (tgt <= self.le)).astype(float)
            X = np.column_stack([X, dt, lw])
        return X, tgt

    def _lock_mask(self, dates_o, h):
        tgt = dates_o + pd.Timedelta(days=h)
        win_o = (dates_o + pd.Timedelta(days=6) >= self.ls) & (dates_o <= self.le)
        return win_o | ((tgt >= self.ls) & (tgt <= self.le))

    def fit(self, hist):
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index)
        self.coef, self.resq = {}, {}
        for h in range(1, 8):
            dates_o = z.index[: len(z) - h]
            X, tgt = self._feats(z, dates_o, h)
            yv = z.reindex(tgt).to_numpy()
            ok = ~np.isnan(X).any(axis=1) & ~np.isnan(yv)
            if self.lockdown == "drop":
                ok &= ~self._lock_mask(dates_o, h)
            b, *_ = np.linalg.lstsq(X[ok], yv[ok], rcond=None)
            self.coef[h] = b
            self.resq[h] = np.quantile(yv[ok] - X[ok] @ b, QLEVELS)

    def predict(self, hist, horizon):
        z = pd.Series(self.tr.fwd(hist.y.to_numpy()), index=hist.y.index)
        o = hist.origin
        pts, qs = [], []
        for h in range(1, horizon + 1):
            X, _ = self._feats(z, pd.DatetimeIndex([o]), h)
            if X.shape[1] > len(self.coef[h]):  # never happens
                raise RuntimeError
            pz = float(X[0] @ self.coef[h])
            pts.append(float(self.tr.inv(pz))); qs.append(self.tr.inv(pz + self.resq[h]))
        return Forecast(np.array(pts), np.array(qs))


# ------------------------------------------------------------------ data loading
FLAT_LIMIT_DEFAULT = 6   # Aditya, DECISIONS.md 2026-12-15 (stage 3a test a); the earlier default was 4 h


def load_data(flat_limit=FLAT_LIMIT_DEFAULT, root=None, weather_model="jma_seamless", target_col=None) -> Data:
    import pathlib
    root = pathlib.Path(root) if root else pathlib.Path(__file__).resolve().parents[1]
    P = root / "data/processed"
    T = pd.read_parquet(P / "target_core_daily.parquet")
    col = target_col or f"flat_{flat_limit}"
    y = T[col].astype(float).rename("pm25")
    y.index = pd.DatetimeIndex(y.index)
    xp = pd.read_parquet(P / "weather_obs_daily.parquet").astype(float)
    fc = pd.read_parquet(P / f"weather_fc_daily_{weather_model}.parquet").astype(float)
    return Data(y=y, x_past=xp, fc=fc)
