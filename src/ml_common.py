"""Stage 3c: shared code for the ML, neural and pre-trained models.

Every feature at origin o is built from data known at o (see pm25bt.py for the rules):
  y[:o], observed weather x_past[:o], JMA fixed-lead forecast of day o+h at lead K = h, calendar and event dates (known in advance).
Test: scripts/410_test_ml_features.py (features from the cut history = features from the full data; changing the future changes nothing).
"""
from __future__ import annotations
import pathlib, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pm25bt as bt

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB = ROOT / "stage3/tables"
FIG = ROOT / "stage3/figures"
QL = bt.QLEVELS
H = 7

# Diwali (Lakshmi Puja) for Delhi, from stage2/EDA.md section 11 (documented; 2018 not checked on a page; 2024 some calendars say 1 Nov).
DIWALI = pd.to_datetime(["2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08"])
LOCK = (pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"))
WX = ["t2m", "rh", "ws", "u", "v", "sp", "precip"]          # observed (past) weather
FCV = ["t2m", "rh", "ws", "sp", "precip"]                   # forecast variables used (wd -> u, v)


def event_feats(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar-known event features of the target day."""
    d = dates.values.astype("datetime64[D]")
    dw = DIWALI.values.astype("datetime64[D]")
    off = (d[:, None] - dw[None, :]).astype(int)                      # days since each Diwali
    j = np.abs(off).argmin(axis=1)
    near = off[np.arange(len(d)), j].astype(float)
    near_c = np.where(np.abs(near) <= 15, near, 30.0)                  # 30 = far from any Diwali
    doy = dates.dayofyear.to_numpy()
    stub = ((dates.month == 10) & (dates.day >= 15)) | (dates.month == 11)
    return pd.DataFrame({
        "diwali_off": near_c,
        "diwali_win": ((near >= -2) & (near <= 7)).astype(float),
        "stubble": np.asarray(stub, float),
    }, index=dates)


def calendar_feats(dates: pd.DatetimeIndex) -> pd.DataFrame:
    t = dates.dayofyear.to_numpy() / 365.25
    out = {}
    for k in (1, 2):
        out[f"sin{k}"] = np.sin(2 * np.pi * k * t); out[f"cos{k}"] = np.cos(2 * np.pi * k * t)
    out["dow"] = dates.dayofweek.to_numpy().astype(float)
    out["month"] = dates.month.to_numpy().astype(float)
    return pd.DataFrame(out, index=dates)


def base_features(y: pd.Series, xp: pd.DataFrame, tr) -> pd.DataFrame:
    """Trailing features at each date t using only data <= t. tr: transform with fwd()."""
    z = pd.Series(tr.fwd(y.to_numpy()), index=y.index)
    zf = z.ffill(limit=3)
    F = {}
    for k in range(7):
        F[f"z_l{k}"] = zf.shift(k)
    for w in (3, 7, 14, 28):
        F[f"z_m{w}"] = z.rolling(w, min_periods=max(2, w // 2)).mean().ffill(limit=3)
    F["z_s7"] = z.rolling(7, min_periods=4).std().ffill(limit=3)
    F["z_max7"] = z.rolling(7, min_periods=4).max().ffill(limit=3)
    F["z_min7"] = z.rolling(7, min_periods=4).min().ffill(limit=3)
    F["z_d1"] = F["z_l0"] - F["z_l1"]
    F["z_d7"] = F["z_l0"] - zf.shift(7)
    F["n_miss14"] = z.isna().astype(float).rolling(14, min_periods=1).sum()
    X = xp.reindex(y.index)
    for c in WX:
        F[f"x_{c}"] = X[c]
    for c in ("t2m", "ws", "rh", "precip"):
        F[f"x_{c}_m3"] = X[c].rolling(3, min_periods=2).mean()
    return pd.DataFrame(F, index=y.index)


def fc_feats(fc: pd.DataFrame, tgt: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    """Forecast of day tgt at lead K = h (the shortest lead known at the origin)."""
    out = {}
    for v in FCV:
        out[f"f_{v}"] = fc[f"{v}_L{h}"].reindex(tgt).to_numpy() if fc is not None else np.full(len(tgt), np.nan)
    wd = fc[f"wd_L{h}"].reindex(tgt).to_numpy() if fc is not None else np.full(len(tgt), np.nan)
    ws = out["f_ws"]
    out["f_u"] = -ws * np.sin(np.deg2rad(wd)); out["f_v"] = -ws * np.cos(np.deg2rad(wd))
    return pd.DataFrame(out, index=tgt)


GROUPS = {   # feature groups for ablation
    "events": ["diwali_off", "diwali_win", "stubble"],
    "fc": [f"f_{v}" for v in FCV] + ["f_u", "f_v", "d_t2m", "d_rh", "d_ws"],
    "past_wx": [f"x_{c}" for c in WX] + [f"x_{c}_m3" for c in ("t2m", "ws", "rh", "precip")],
    "calendar": ["sin1", "cos1", "sin2", "cos2", "dow", "month"],
}


def design(base: pd.DataFrame, fc: pd.DataFrame | None, origins: pd.DatetimeIndex, h: int, drop=(), lockdown="keep") -> pd.DataFrame:
    """Feature matrix for horizon h at the given origins. Rows follow `origins`."""
    tgt = origins + pd.Timedelta(days=h)
    B = base.reindex(origins)
    F = fc_feats(fc, tgt, h); F.index = origins
    F["d_t2m"] = F["f_t2m"] - B["x_t2m"]; F["d_rh"] = F["f_rh"] - B["x_rh"]; F["d_ws"] = F["f_ws"] - B["x_ws"]
    C = calendar_feats(tgt); C.index = origins
    E = event_feats(tgt); E.index = origins
    X = pd.concat([B, F, C, E], axis=1)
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
    """Training pairs (origin s, target s+h) with s+h <= hist.origin. Returns X (DataFrame), z_target, z_last (value at origin)."""
    base = base_features(hist.y, hist.x_past, tr)
    origins = hist.y.index[(hist.y.index >= pd.Timestamp(min_origin))]
    origins = origins[origins + pd.Timedelta(days=h) <= hist.origin]
    X = design(base, hist.fc, origins, h, drop, lockdown)
    z = pd.Series(tr.fwd(hist.y.to_numpy()), index=hist.y.index)
    zt = z.reindex(origins + pd.Timedelta(days=h)).to_numpy()
    ok = ~np.isnan(zt) & X["z_l0"].notna().to_numpy()
    if lockdown == "drop":
        ok &= ~lock_mask(origins, h)
    return X[ok], zt[ok], X["z_l0"].to_numpy()[ok]


def predict_row(hist: bt.History, tr, h: int, drop=(), lockdown="keep") -> pd.DataFrame:
    """Features at the single origin hist.origin. Uses only the last 90 days of history for the trailing features."""
    y = hist.y.iloc[-90:]; xp = hist.x_past.iloc[-90:]
    base = base_features(y, xp, tr)
    o = pd.DatetimeIndex([hist.origin])
    # lockdown window flag needs the 7 days before the origin only
    return design(base, hist.fc, o, h, drop, lockdown)


def mean_from_quantiles(Q: np.ndarray) -> np.ndarray:
    """Approximate predictive mean (original scale) from 19 quantiles: mean of the quantile values."""
    return Q.mean(axis=-1)


def sort_q(Q):
    return np.sort(Q, axis=-1)


def timer():
    t = time.time()
    return lambda: time.time() - t
