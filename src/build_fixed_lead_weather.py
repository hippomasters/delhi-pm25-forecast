"""Stage 3a, step 2: build daily fixed-lead weather-forecast series from the raw previous-runs JSON (script 300).
Valid day D (IST). Column <var>_L<K> = forecast issued ~K*24 h before the valid hour (previous_dayK).
Run alignment (measured 2026-12-15 with the Open-Meteo single-runs API, GFS): the value for valid hour v comes from the run
floor_to_6h(v - 24*K h). So lead is 24K to 24K+5 h.
No-leakage rule: the forecast origin is the end of IST day t (18:30 UTC). With K = h (target day t+h) the last valid UTC hour of the target day (18:00 UTC = IST hour 23)
comes from the 18:00 UTC run of day t. That run is not available at 18:30 UTC (assumed delivery lag about 4 h; documented for GFS, not verified for JMA).
So every daily value uses IST hours 00-22 only (23 hours). Then K = h is safe for h = 1..7.
Steps: UTC hourly -> IST hourly (linear interpolation, hour h IST = mean of UTC hours h-6 and h-5, wind as u/v), then daily aggregate over IST hours 0-22.
Output: data/processed/weather_fc_daily_<model>.parquet"""
import json, glob, pathlib
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
RAWD = ROOT / "data/raw/openmeteo_prevruns"
OUT = ROOT / "data/processed"
VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "surface_pressure", "precipitation"]
SHORT = {"temperature_2m": "t2m", "relative_humidity_2m": "rh", "wind_speed_10m": "ws", "wind_direction_10m": "wd", "surface_pressure": "sp", "precipitation": "precip"}


def load(tag):
    parts = []
    for f in sorted(glob.glob(str(RAWD / f"{tag}_20*.json"))):
        b = json.loads(pathlib.Path(f).read_text())["body"]["hourly"]
        d = pd.DataFrame(b); d["time"] = pd.to_datetime(d["time"]); parts.append(d.set_index("time"))
    return pd.concat(parts).sort_index()


def build(raw, model_tag):
    raw = raw[~raw.index.duplicated()]
    full = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))
    out = {}
    for K in range(1, 8):
        cols = {v: f"{v}_previous_day{K}" for v in VARS if f"{v}_previous_day{K}" in full.columns}
        h = pd.DataFrame({SHORT[v]: full[c] for v, c in cols.items()})
        if "ws" in h:
            ws = h["ws"] / 3.6                       # km/h -> m/s
            th = np.deg2rad(h["wd"]); h["u"] = -ws * np.sin(th); h["v"] = -ws * np.cos(th); h["ws"] = ws; h = h.drop(columns="wd")
        # UTC hour value is the value at the start of the hour. IST hour h (IST) starts at UTC h-5:30 = mean of UTC hours (h-6) and (h-5), as in Stage 2.
        ist = (h + h.shift(-1)) / 2.0                # value at UTC time T+30min
        ist.index = ist.index + pd.Timedelta(hours=6)  # IST hour H starts at UTC H-5:30 = between UTC hours H-6 and H-5; label = H
        hh = ist[(ist.index.hour <= 22)]
        day = hh.index.floor("D")
        agg = {}
        for c in hh.columns:
            g = hh[c].groupby(day)
            n = g.count()
            agg[c] = (g.sum(min_count=23) if c == "precip" else g.mean()).where(n >= 23)
        D = pd.DataFrame(agg)
        if "ws" in D:
            D["wd"] = (np.rad2deg(np.arctan2(-D.pop("u"), -D.pop("v"))) % 360)
        D.columns = [f"{c}_L{K}" for c in D.columns]
        out[K] = D
    R = pd.concat(out.values(), axis=1)
    R.index.name = "date_ist"
    return R


if __name__ == "__main__":
    jma = build(load("jma_seamless"), "jma_seamless")
    jma.to_parquet(OUT / "weather_fc_daily_jma_seamless.parquet")
    gfs_all = load("gfs_seamless")
    gfs_t = load("gfs_seamless_t2m")
    gfs = build(pd.concat([gfs_t, gfs_all]).sort_index().groupby(level=0).first(), "gfs_seamless")
    gfs.to_parquet(OUT / "weather_fc_daily_gfs_seamless.parquet")
    for n, d in (("jma", jma), ("gfs", gfs)):
        print(n, d.shape, d.index.min().date(), d.index.max().date(), "cols", list(d.columns)[:9])
