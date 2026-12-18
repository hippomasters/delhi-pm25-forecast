"""Stage 3c: direct multi-horizon gradient boosting (LightGBM) in the Stage 3a backtest framework (pm25bt.py).

Own code, no use of the earlier ml_*.py files. Every feature at origin o uses only data known at the end of day o:
  y[:o] (lags, rolling stats, same-day-last-year value), observed weather x_past[:o],
  JMA fixed-lead forecast of the TARGET day o+h at lead K = h (the shortest lead known at o),
  calendar / event dates of the target day (known in advance: Diwali dates, stubble window).
One model per horizon h = 1..7 (direct strategy). Point model: L2 on z = transform(y). Probabilistic output: 19 LightGBM quantile
models per horizon on z (levels 0.05 ... 0.95); the back-transformed quantiles are sorted to avoid crossing.
Hyper-parameters: random search + expanding-window time-series CV inside the training window (re-done once per calendar year of the origin).
"""
from __future__ import annotations
import os, time
import numpy as np, pandas as pd
import lightgbm as lgb
from joblib import Parallel, delayed
import pm25bt as bt

# Diwali (Lakshmi Puja), Delhi. Source: stage2/EDA.md section 11 [D] (documented; 2018 not checked on a page; 2024 some calendars say 1 Nov).
DIWALI = pd.to_datetime(["2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08"])
LOCK = (pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"))
OBSV = ["t2m", "rh", "ws", "sp", "precip", "u", "v"]        # observed daily weather
FCV = ["t2m", "rh", "ws", "sp", "precip"]                   # forecast variables (wd -> u, v)

GROUPS = {
    "diwali": ["diwali_off", "diwali_win"],
    "stubble": ["stubble_tgt", "stubble_org"],
    "events": ["diwali_off", "diwali_win", "stubble_tgt", "stubble_org"],
    "fc": [f"f_{v}" for v in FCV] + ["f_u", "f_v", "d_t2m", "d_rh", "d_ws", "d_sp"],
    "obs": [f"x_{c}" for c in OBSV] + [f"x_{c}_m3" for c in ("t2m", "ws", "rh", "precip")],
    "calendar": ["sin1", "cos1", "sin2", "cos2", "dow", "month"],
}
GROUPS["wx"] = GROUPS["fc"] + GROUPS["obs"]

SPACE = dict(num_leaves=[4, 8, 16, 31], learning_rate=[0.02, 0.05, 0.1], n_estimators=[100, 200, 400], min_child_samples=[10, 20, 40],
             colsample_bytree=[0.5, 0.8, 1.0], reg_lambda=[0.0, 1.0, 10.0], subsample=[0.7, 1.0])
DEFAULT = dict(num_leaves=8, learning_rate=0.05, n_estimators=200, min_child_samples=20, colsample_bytree=0.8, reg_lambda=1.0, subsample=0.8)
TUNE_H = (1, 4, 7)


# ------------------------------------------------------------------ features
def event_feats(tgt: pd.DatetimeIndex, org: pd.DatetimeIndex) -> pd.DataFrame:
    d = tgt.values.astype("datetime64[D]"); dw = DIWALI.values.astype("datetime64[D]")
    off = (d[:, None] - dw[None, :]).astype(int)
    j = np.abs(off).argmin(axis=1)
    near = off[np.arange(len(d)), j].astype(float)
    near_c = np.where(np.abs(near) <= 15, near, 30.0)           # 30 = no Diwali within 15 days
    def stub(ix):
        return np.asarray(((ix.month == 10) & (ix.day >= 15)) | (ix.month == 11), float)   # 15 Oct - 30 Nov (EDA analysis window)
    return pd.DataFrame({"diwali_off": near_c, "diwali_win": ((near >= -2) & (near <= 7)).astype(float),
                         "stubble_tgt": stub(tgt), "stubble_org": stub(org)}, index=org)


def calendar_feats(tgt: pd.DatetimeIndex, org: pd.DatetimeIndex) -> pd.DataFrame:
    t = tgt.dayofyear.to_numpy() / 365.25
    out = {}
    for k in (1, 2):
        out[f"sin{k}"] = np.sin(2 * np.pi * k * t); out[f"cos{k}"] = np.cos(2 * np.pi * k * t)
    out["dow"] = tgt.dayofweek.to_numpy().astype(float); out["month"] = tgt.month.to_numpy().astype(float)
    return pd.DataFrame(out, index=org)


def base_features(y: pd.Series, xp: pd.DataFrame, tr) -> pd.DataFrame:
    """Trailing features at each date t from data <= t only (shift / trailing rolling)."""
    z = pd.Series(tr.fwd(y.to_numpy()), index=y.index)
    zf = z.ffill(limit=3)
    F = {f"z_l{k}": zf.shift(k) for k in range(7)}
    for w in (3, 7, 14, 28):
        F[f"z_m{w}"] = z.rolling(w, min_periods=max(2, w // 2)).mean().ffill(limit=3)
    F["z_s7"] = z.rolling(7, min_periods=4).std().ffill(limit=3)
    F["z_max7"] = z.rolling(7, min_periods=4).max().ffill(limit=3)
    F["z_min7"] = z.rolling(7, min_periods=4).min().ffill(limit=3)
    F["z_d1"] = F["z_l0"] - F["z_l1"]
    F["z_d7"] = F["z_l0"] - zf.shift(7)
    F["n_miss14"] = z.isna().astype(float).rolling(14, min_periods=1).sum()
    X = xp.reindex(y.index)
    for c in OBSV:
        F[f"x_{c}"] = X[c]
    for c in ("t2m", "ws", "rh", "precip"):
        F[f"x_{c}_m3"] = X[c].rolling(3, min_periods=2).mean()
    F["_zf"] = zf
    F["_m7"] = z.rolling(7, min_periods=4).mean()
    return pd.DataFrame(F, index=y.index)


def design(base: pd.DataFrame, fc: pd.DataFrame | None, origins: pd.DatetimeIndex, h: int, drop=(), lockdown="keep") -> pd.DataFrame:
    """Feature matrix for horizon h at `origins` (rows follow `origins`)."""
    tgt = origins + pd.Timedelta(days=h)
    B = base.reindex(origins)
    zf, m7 = base["_zf"], base["_m7"]
    B = B.drop(columns=["_zf", "_m7"])
    B["z_ly"] = zf.shift(364 - h).reindex(origins).to_numpy()          # value of the target day one year (364 d) earlier; index <= origin
    B["z_ly7"] = m7.shift(361 - h).reindex(origins).to_numpy()         # 7-day mean centred on that day (ends 361-h days before the origin... index <= origin)
    F = {}
    for v in FCV:
        F[f"f_{v}"] = fc[f"{v}_L{h}"].reindex(tgt).to_numpy() if fc is not None else np.full(len(tgt), np.nan)
    wd = fc[f"wd_L{h}"].reindex(tgt).to_numpy() if fc is not None else np.full(len(tgt), np.nan)
    F["f_u"] = -F["f_ws"] * np.sin(np.deg2rad(wd)); F["f_v"] = -F["f_ws"] * np.cos(np.deg2rad(wd))
    F = pd.DataFrame(F, index=origins)
    F["d_t2m"] = F["f_t2m"] - B["x_t2m"]; F["d_rh"] = F["f_rh"] - B["x_rh"]; F["d_ws"] = F["f_ws"] - B["x_ws"]; F["d_sp"] = F["f_sp"] - B["x_sp"]
    X = pd.concat([B, F, calendar_feats(tgt, origins), event_feats(tgt, origins)], axis=1)
    if lockdown == "dummy":
        X["lock_tgt"] = ((tgt >= LOCK[0]) & (tgt <= LOCK[1])).astype(float)
        lw = pd.Series(((base.index >= LOCK[0]) & (base.index <= LOCK[1])).astype(float), index=base.index).rolling(7, min_periods=1).max()
        X["lock_win"] = lw.reindex(origins).to_numpy()
    dc = [c for g in drop for c in GROUPS.get(g, [g])]
    return X.drop(columns=[c for c in dc if c in X.columns])


def lock_mask(origins: pd.DatetimeIndex, h: int) -> np.ndarray:
    tgt = origins + pd.Timedelta(days=h)
    win_o = (origins + pd.Timedelta(days=6) >= LOCK[0]) & (origins <= LOCK[1])
    return np.asarray(win_o | ((tgt >= LOCK[0]) & (tgt <= LOCK[1])))


def train_table(hist: bt.History, tr, h: int, drop=(), lockdown="keep", min_origin="2018-01-29"):
    """Pairs (origin s, target s+h) with s+h <= hist.origin. Returns X, z target, target dates."""
    base = base_features(hist.y, hist.x_past, tr)
    origins = hist.y.index[hist.y.index >= pd.Timestamp(min_origin)]
    origins = origins[origins + pd.Timedelta(days=h) <= hist.origin]
    X = design(base, hist.fc, origins, h, drop, lockdown)
    z = pd.Series(tr.fwd(hist.y.to_numpy()), index=hist.y.index)
    tgt = origins + pd.Timedelta(days=h)
    zt = z.reindex(tgt).to_numpy()
    ok = ~np.isnan(zt) & X["z_l0"].notna().to_numpy()
    if lockdown == "drop":
        ok &= ~lock_mask(origins, h)
    return X[ok], zt[ok], tgt[ok]


# ------------------------------------------------------------------ model
def _p(p, **kw):
    d = dict(p); d.update(dict(subsample_freq=1, verbose=-1, n_jobs=1, random_state=0, deterministic=True, force_row_wise=True)); d.update(kw)
    return d


def cv_folds(origin: pd.Timestamp, months=6, n=4):
    """Expanding-window folds inside the training window: (cut, end). Train on targets <= cut, validate on targets in (cut, end]. end <= origin."""
    return [(origin - pd.DateOffset(months=months * k), origin - pd.DateOffset(months=months * (k - 1))) for k in range(n, 0, -1)]


def tscv_score(tabs, tr, p, folds):
    errs = []
    for h in TUNE_H:
        X, zt, tgt = tabs[h]
        for cut, end in folds:
            trm = tgt <= cut; va = (tgt > cut) & (tgt <= end)
            if trm.sum() < 300 or va.sum() < 30:
                continue
            m = lgb.LGBMRegressor(**_p(p)).fit(X[trm], zt[trm])
            errs.append(np.mean(np.abs(tr.inv(zt[va]) - tr.inv(m.predict(X[va])))))
    return float(np.mean(errs))


class GBM3c(bt.Forecaster):
    def __init__(self, transform="log", drop=(), lockdown="keep", quant=True, name=None, n_iter=24, seed=0, n_jobs=None, tune=True):
        self.tr = bt.BoxCox(0.0) if transform == "log" else bt.Identity()
        self.drop, self.lockdown, self.quant, self.n_iter, self.seed, self.tune = tuple(drop), lockdown, quant, n_iter, seed, tune
        self.n_jobs = n_jobs or os.cpu_count() or 1
        self.name = name or f"gbm3c_{transform}"
        self.params = dict(DEFAULT); self.tuned_year = None
        self.models = {}; self.sig2 = {}
        self.tune_log, self.imp_rows, self.fit_log = [], [], []
        self.pred_time = 0.0; self.n_pred = 0; self.last_tune_info = None

    def _tune(self, hist):
        tabs = {h: train_table(hist, self.tr, h, self.drop, self.lockdown) for h in TUNE_H}
        o = hist.origin
        for h, (X, zt, tgt) in tabs.items():
            assert tgt.max() <= o                                                    # CV uses labels known at the origin only
        folds = cv_folds(o)
        rng = np.random.default_rng(self.seed * 1000 + o.year)
        cands = [dict(DEFAULT)] + [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(self.n_iter - 1)]
        t0 = time.perf_counter()
        sc = Parallel(n_jobs=self.n_jobs, backend="threading")(delayed(tscv_score)(tabs, self.tr, c, folds) for c in cands)
        i = int(np.argmin(sc))
        self.last_tune_info = dict(max_target=max(t[2].max() for t in tabs.values()), folds=folds)
        self.tune_log.append(dict(origin=o, cv_mae=sc[i], default_cv_mae=sc[0], tune_s=time.perf_counter() - t0, **{k: (v.item() if hasattr(v, "item") else v) for k, v in cands[i].items()}))
        return cands[i]

    def fit(self, hist):
        t0 = time.perf_counter()
        if self.tune and self.tuned_year != hist.origin.year:
            self.params = self._tune(hist); self.tuned_year = hist.origin.year
        t1 = time.perf_counter()
        p = self.params
        tabs = {h: train_table(hist, self.tr, h, self.drop, self.lockdown) for h in range(1, 8)}
        for h, (X, zt, tgt) in tabs.items():
            assert tgt.max() <= hist.origin
        tasks = [(h, None) for h in range(1, 8)] + ([(h, float(q)) for h in range(1, 8) for q in bt.QLEVELS] if self.quant else [])

        def one(h, q):
            X, zt, _ = tabs[h]; s = time.perf_counter()
            kw = {} if q is None else dict(objective="quantile", alpha=q)
            m = lgb.LGBMRegressor(**_p(p, random_state=self.seed, **kw)).fit(X, zt)
            return m, time.perf_counter() - s
        res = Parallel(n_jobs=self.n_jobs, backend="threading")(delayed(one)(*t) for t in tasks)
        self.models = {t: r[0] for t, r in zip(tasks, res)}
        cpu_s = sum(r[1] for r in res)
        for h in range(1, 8):
            X, zt, _ = tabs[h]
            r = zt - self.models[(h, None)].predict(X)
            self.sig2[h] = float(np.var(r))                                          # in-sample residual variance (for the bias-adjusted mean)
            b = self.models[(h, None)].booster_
            g = b.feature_importance("gain"); g = g / max(g.sum(), 1e-12)
            Xs = X.iloc[-365:]
            sh = np.abs(b.predict(Xs, pred_contrib=True)[:, :-1]).mean(axis=0)
            for c, gv, sv in zip(X.columns, g, sh):
                self.imp_rows.append(dict(origin=hist.origin, h=h, feature=c, gain=float(gv), shap_abs=float(sv)))
        self.fit_log.append(dict(origin=hist.origin, tune_s=t1 - t0, fit_wall_s=time.perf_counter() - t1, fit_cpu_s=cpu_s, n_models=len(tasks), n_train=len(tabs[1][0]), **{f"param_{k}": v for k, v in p.items()}))

    def predict(self, hist, horizon):
        t0 = time.perf_counter()
        y = hist.y.iloc[-500:]; xp = hist.x_past.iloc[-500:]
        base = base_features(y, xp, self.tr)
        o = pd.DatetimeIndex([hist.origin])
        pts, qs, ex = [], [], {k: [] for k in ("point_l2", "point_q50", "point_biasadj")}
        for h in range(1, horizon + 1):
            X = design(base, hist.fc, o, h, self.drop, self.lockdown)
            zp = float(self.models[(h, None)].predict(X)[0])
            pt = float(self.tr.inv(zp)); pts.append(pt); ex["point_l2"].append(pt)
            ex["point_biasadj"].append(pt * (1 + self.sig2[h] / 2) if self.tr.name == "log" else pt)    # FPP bias adjustment, in-sample variance
            if self.quant:
                qz = np.sort([float(self.models[(h, float(q))].predict(X)[0]) for q in bt.QLEVELS])
                qy = self.tr.inv(qz); qs.append(qy); ex["point_q50"].append(float(qy[9]))
            else:
                ex["point_q50"].append(np.nan)
        self.pred_time += time.perf_counter() - t0; self.n_pred += 1
        return bt.Forecast(np.array(pts), np.array(qs) if self.quant else None, {k: np.array(v) for k, v in ex.items()})
