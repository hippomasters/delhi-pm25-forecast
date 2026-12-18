"""Stage 2 build, part 1: hourly PM2.5 per station (IST) with quality flags, station list, weather series.

Inputs (all in data/raw/):  vonter/delhi-2018..2025.parquet, xkdr/bulk/measurements/year=2025|2026, xkdr/stations_delhi.json,
                            openmeteo/archive_era5_*.json, nasapower_*.json, histfc_gfs_*.json
Outputs (data/processed/): pm25_hourly_station.parquet, stations.csv, weather_hourly_ist.parquet, splice_check_2025.csv

Rules (decided by the data, see stage1/TIMESTAMP_CHECK.md and stage2/EDA.md section 1):
  * Vonter timestamp labels are IST local time (naive). Hour value = mean of the 15-min slots whose label is in that hour.
    This rule reproduces xKDR hourly values exactly in 2024 (checked in this script for 2025 too).
  * 2018-2025 from Vonter, 2026 from xKDR (DECISIONS.md, 2026-12-15). xKDR 2025 is used only for the overlap check.
  * Nothing is deleted. Flags are columns. Thresholds are in the PARAMS block.
"""
import json, glob, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
PM = "PM2.5 (µg/m³)"
START = pd.Timestamp("2018-01-01 00:00")

# ---- PARAMS (flag thresholds; flags are information, not deletions) ----
CAP_VALUE = 999.0      # hourly max slot >= this -> flag_cap (CPCB cap is 1000)
FLAT_HOURS = 6         # run of >= this many identical hourly values -> flag_flat (run length is kept in flat_run_len)
LOW_VALUE = 1.0        # value < this (ug/m3) -> flag_low
HAMPEL_WIN = 25        # hours, centred window for the spike test
HAMPEL_K = 6.0         # |x - median| > K * robust scale -> flag_spike
HAMPEL_MIN_SCALE = 5.0 # ug/m3 floor for the robust scale
XST_RATIO = 3.0        # value > ratio * city median of that hour ...
XST_DIFF = 100.0       # ... and more than this above it -> flag_xstation_high


# ------------------------------------------------------------------ PM2.5
def vonter_year(y):
    d = pd.read_parquet(RAW / f"vonter/delhi-{y}.parquet")
    d = d.rename(columns={"Station ID": "station_id"})
    d["label"] = d["Timestamp"].dt.tz_localize(None)       # label is IST wall time (TIMESTAMP_CHECK.md)
    d["hour"] = d["label"].dt.floor("h")
    return d


def vonter_hourly():
    parts, wparts = [], []
    wmap = {"AT (°C)": "AT", "RH (%)": "RH", "WS (m/s)": "WS", "WD (deg)": "WD", "RF (mm)": "RF", "BP (mmHg)": "BP"}
    for y in range(2018, 2026):
        d = vonter_year(y)
        v = d.dropna(subset=[PM])
        g = v.groupby(["station_id", "hour"])[PM].agg(pm25="mean", n_slots="count", pm25_max_slot="max").reset_index()
        g["source"] = "vonter"
        parts.append(g)
        w = d.groupby(["station_id", "hour"])[list(wmap)].mean().rename(columns=wmap).reset_index()
        w["source"] = "vonter"
        wparts.append(w)
        print("vonter", y, len(g), flush=True)
    return pd.concat(parts, ignore_index=True), pd.concat(wparts, ignore_index=True)


def xkdr_hourly(years, ids):
    pm, wt = [], []
    for y in years:
        for p in sorted(glob.glob(str(RAW / f"xkdr/bulk/measurements/year={y}/month=*/data.parquet"))):
            x = pd.read_parquet(p, filters=[("source", "=", "cpcb_caaqm")])
            x = x[x.station_id.isin(ids)]
            a = x[x.parameter_name == "PM2.5"][["station_id", "collected_at", "value"]].rename(columns={"collected_at": "hour", "value": "pm25"})
            a["n_slots"] = np.nan
            a["pm25_max_slot"] = a["pm25"]
            a["source"] = "xkdr"
            pm.append(a)
            b = x[x.parameter_name.isin(["AT", "RH", "WS", "WD", "RF", "BP"])].pivot_table(index=["station_id", "collected_at"], columns="parameter_name", values="value", aggfunc="mean").reset_index().rename(columns={"collected_at": "hour"})
            b["source"] = "xkdr"
            wt.append(b)
        print("xkdr", y, flush=True)
    return pd.concat(pm, ignore_index=True), pd.concat(wt, ignore_index=True)


def run_lengths(vals):
    """length of the run of equal consecutive values for each position; NaN breaks a run (NaN stays NaN)."""
    a = np.asarray(vals, dtype=float)
    n = len(a)
    out = np.full(n, np.nan)
    ok = ~np.isnan(a)
    i = 0
    while i < n:
        if not ok[i]:
            i += 1; continue
        j = i + 1
        while j < n and ok[j] and a[j] == a[i]:
            j += 1
        out[i:j] = j - i
        i = j
    return out


def gap_lengths(isna):
    """for each position inside a run of True, the length of that run; else 0."""
    a = np.asarray(isna, dtype=bool)
    out = np.zeros(len(a), dtype=int)
    i = 0
    while i < len(a):
        if not a[i]:
            i += 1; continue
        j = i
        while j < len(a) and a[j]:
            j += 1
        out[i:j] = j - i
        i = j
    return out


def main():
    st = json.loads((RAW / "xkdr/stations_delhi.json").read_text())["data"]
    stx = pd.DataFrame(st)[["station_id", "station_name", "latitude", "longitude", "coord_source", "first_seen", "last_seen"]]
    ids = set(stx.station_id)

    vh, vw = vonter_hourly()
    xh, xw = xkdr_hourly([2025, 2026], ids)

    # ---- splice check: 2025 overlap, same station-hours
    v25 = vh[vh.hour.dt.year == 2025].set_index(["station_id", "hour"]).pm25
    x25 = xh[xh.hour.dt.year == 2025].set_index(["station_id", "hour"]).pm25
    j = pd.concat([v25.rename("vonter"), x25.rename("xkdr")], axis=1, join="inner")
    both = pd.concat([v25.rename("vonter"), x25.rename("xkdr")], axis=1)
    chk = dict(
        n_vonter_hours=int(v25.notna().sum()), n_xkdr_hours=int(x25.notna().sum()), n_both=len(j),
        only_vonter=int(both.xkdr.isna().sum() - both.vonter.isna().sum() * 0 - (both.vonter.isna() & both.xkdr.isna()).sum()),
        corr=round(float(j.vonter.corr(j.xkdr)), 5), mae=round(float((j.vonter - j.xkdr).abs().mean()), 4),
        share_equal_001=round(float(((j.vonter - j.xkdr).abs() < 0.01).mean()), 4),
        max_abs_diff=round(float((j.vonter - j.xkdr).abs().max()), 3))
    chk["only_vonter"] = int((both.vonter.notna() & both.xkdr.isna()).sum())
    chk["only_xkdr"] = int((both.vonter.isna() & both.xkdr.notna()).sum())
    pd.DataFrame([chk]).to_csv(OUT / "splice_check_2025.csv", index=False)
    print("splice 2025", chk, flush=True)

    # ---- final PM: vonter 2018-2025, xkdr 2026
    xh26 = xh[xh.hour.dt.year == 2026]
    pm = pd.concat([vh, xh26], ignore_index=True)
    end = pm.hour.max()
    print("PM range", pm.hour.min(), end, flush=True)
    grid = pd.date_range(START, end, freq="h")
    stations = sorted(pm.station_id.unique())
    frames = []
    for s in stations:
        d = pm[pm.station_id == s].drop_duplicates("hour").set_index("hour").reindex(grid)
        d.index.name = "ts_ist"
        d["station_id"] = s
        valid = d.pm25.notna()
        first, last = (valid.idxmax(), valid[::-1].idxmax()) if valid.any() else (None, None)
        d["in_service"] = False
        if first is not None:
            d.loc[first:last, "in_service"] = True
        d["source"] = d["source"].fillna(pd.Series(np.where(d.index.year < 2026, "vonter", "xkdr"), index=d.index))
        x = d.pm25.values
        d["flag_missing"] = ~valid
        d["gap_len"] = np.where(d.in_service, gap_lengths(~valid.values), 0)
        d["flag_cap"] = d.pm25_max_slot >= CAP_VALUE
        d["flat_run_len"] = run_lengths(x)
        d["flag_flat"] = d.flat_run_len >= FLAT_HOURS
        d["flag_low"] = d.pm25 < LOW_VALUE
        m = d.pm25.rolling(HAMPEL_WIN, center=True, min_periods=HAMPEL_WIN // 2 + 1).median()
        q1 = d.pm25.rolling(HAMPEL_WIN, center=True, min_periods=HAMPEL_WIN // 2 + 1).quantile(0.25)
        q3 = d.pm25.rolling(HAMPEL_WIN, center=True, min_periods=HAMPEL_WIN // 2 + 1).quantile(0.75)
        scale = ((q3 - q1) / 1.349).clip(lower=HAMPEL_MIN_SCALE)
        d["flag_spike"] = (d.pm25 - m).abs() > HAMPEL_K * scale
        frames.append(d.reset_index())
    P = pd.concat(frames, ignore_index=True)
    # cross-station ratio to the city median of the same hour
    cm = P.groupby("ts_ist").pm25.median().rename("city_median_all")
    P = P.join(cm, on="ts_ist")
    P["ratio_to_city_median"] = P.pm25 / P.city_median_all
    P["flag_xstation_high"] = (P.pm25 > XST_RATIO * P.city_median_all) & ((P.pm25 - P.city_median_all) > XST_DIFF)
    P = P.drop(columns=["city_median_all"])
    P["flag_any"] = P[["flag_cap", "flag_flat", "flag_low", "flag_spike", "flag_xstation_high"]].fillna(False).any(axis=1) & P.pm25.notna()
    P["year"] = P.ts_ist.dt.year.astype("int16")
    cols = ["station_id", "ts_ist", "pm25", "n_slots", "pm25_max_slot", "source", "in_service", "flag_missing", "gap_len",
            "flag_cap", "flat_run_len", "flag_flat", "flag_low", "flag_spike", "ratio_to_city_median", "flag_xstation_high", "flag_any", "year"]
    P = P[cols]
    for c in ("flag_missing", "flag_cap", "flag_flat", "flag_low", "flag_spike", "flag_xstation_high", "flag_any", "in_service"):
        P[c] = P[c].astype(bool)
    P["gap_len"] = P.gap_len.astype("int32")
    P["pm25"] = P.pm25.astype("float32")
    P["pm25_max_slot"] = P.pm25_max_slot.astype("float32")
    P["ratio_to_city_median"] = P.ratio_to_city_median.astype("float32")
    P.to_parquet(OUT / "pm25_hourly_station.parquet", index=False)
    print("pm25 rows", len(P), "stations", P.station_id.nunique(), flush=True)

    # ---- station list
    vst = pd.read_csv(ROOT / "stage1/tables/cpcb_vonter_stations.csv")
    g = P[P.pm25.notna()].groupby("station_id").agg(first_valid=("ts_ist", "min"), last_valid=("ts_ist", "max"), n_valid_hours=("pm25", "size"))
    S = stx.rename(columns={"first_seen": "xkdr_first_seen", "last_seen": "xkdr_last_seen"})
    S = pd.DataFrame({"station_id": stations}).merge(S, on="station_id", how="left").merge(g, on="station_id", how="left")
    S["in_vonter"] = S.station_id.isin(vst.sid)
    S["in_xkdr_list"] = S.station_id.isin(ids)
    nm = vst.set_index("sid").name
    S["station_name"] = S.station_name.fillna(S.station_id.map(nm))
    span = (end - START) / pd.Timedelta(hours=1) + 1
    S["valid_share_of_all_hours"] = (S.n_valid_hours / span).round(4)
    S = S.sort_values("station_id")
    S.to_csv(OUT / "stations.csv", index=False)
    print("stations", len(S), "without coords:", int(S.latitude.isna().sum()), flush=True)

    # ---- station weather (CPCB sensors): vonter 2018-2025, xkdr 2026; city median over stations
    W = pd.concat([vw, xw[xw.hour.dt.year == 2026]], ignore_index=True)
    W = W[W.station_id.isin(set(stations))]
    wc = {}
    for c in ("AT", "RH", "WS", "RF", "BP"):
        wc[f"st_{c}"] = W.groupby("hour")[c].median()
        wc[f"st_{c}_n"] = W.groupby("hour")[c].count()
    rad = np.deg2rad(W.WD)
    W = W.assign(_u=np.sin(rad), _v=np.cos(rad))
    uv = W.groupby("hour")[["_u", "_v"]].mean()
    wc["st_WD"] = (np.rad2deg(np.arctan2(uv._u, uv._v)) % 360).where(W.groupby("hour").WD.count() > 0)
    wc["st_WD_n"] = W.groupby("hour").WD.count()
    stw = pd.DataFrame(wc).reindex(grid)
    # The CPCB column is labelled mmHg, but its values (median ~985) are in the hPa range for Delhi, so no unit conversion is applied.
    stw = stw.rename(columns={"st_BP": "st_BP_hPa"})

    # ---- reanalysis weather, UTC hourly -> IST hour-start by linear interpolation (IST h = UTC h-5:30)
    def load_om(prefix, fn_vars):
        rows = []
        for f in sorted(glob.glob(str(RAW / f"openmeteo/{prefix}_*.json"))):
            b = json.loads(pathlib.Path(f).read_text())["body"]
            if not isinstance(b, dict) or "hourly" not in b:
                continue
            h = pd.DataFrame(b["hourly"]); h["time"] = pd.to_datetime(h["time"]); rows.append(h.set_index("time"))
        return pd.concat(rows).sort_index()

    def to_ist(df):
        """df index = UTC hour start; returns frame on IST hourly grid by time interpolation."""
        df = df[~df.index.duplicated()]
        utc_target = grid - pd.Timedelta(hours=5, minutes=30)
        idx = df.index.union(utc_target)
        out = df.reindex(idx).interpolate(method="time", limit=3).reindex(utc_target)
        out.index = grid
        return out

    def std(df, ws_kmh=True):
        o = pd.DataFrame(index=df.index)
        o["t2m"] = df["temperature_2m"]; o["rh"] = df["relative_humidity_2m"]
        ws = df["wind_speed_10m"] / (3.6 if ws_kmh else 1.0)
        o["ws"] = ws; o["wd_deg"] = df["wind_direction_10m"]; o["sp_hpa"] = df["surface_pressure"]; o["precip_mm"] = df["precipitation"]
        return o

    def uv_interp(df):
        r = np.deg2rad(df["wind_direction_10m"]); s = df["wind_speed_10m"]
        d = df.copy(); d["_u"] = -s * np.sin(r); d["_v"] = -s * np.cos(r)
        return d

    out = {}
    for tag, prefix in (("om", "archive_era5"), ("gfs", "histfc_gfs")):
        raw = load_om(prefix, None)
        raw = uv_interp(raw)
        ist = to_ist(raw[["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure", "precipitation", "_u", "_v"]])
        ist["wind_direction_10m"] = (np.rad2deg(np.arctan2(-ist["_u"], -ist["_v"])) % 360)
        ist["wind_speed_10m"] = np.hypot(ist["_u"], ist["_v"])   # from interpolated u,v (km/h)
        s = std(ist)
        for c in s.columns:
            out[f"{tag}_{c}"] = s[c]
    # NASA POWER
    rows = {}
    for f in sorted(glob.glob(str(RAW / "openmeteo/nasapower_*.json"))):
        b = json.loads(pathlib.Path(f).read_text())["body"]
        if "properties" not in b:
            continue
        for k, dct in b["properties"]["parameter"].items():
            rows.setdefault(k, {}).update(dct)
    n = pd.DataFrame(rows)
    n.index = pd.to_datetime(n.index, format="%Y%m%d%H")
    n = n.replace(-999.0, np.nan).sort_index()
    r = np.deg2rad(n["WD10M"]); n["_u"] = -n["WS10M"] * np.sin(r); n["_v"] = -n["WS10M"] * np.cos(r)
    ni = to_ist(n[["T2M", "RH2M", "PS", "PRECTOTCORR", "_u", "_v"]])
    out["np_t2m"] = ni.T2M; out["np_rh"] = ni.RH2M; out["np_ws"] = np.hypot(ni._u, ni._v)
    out["np_wd_deg"] = np.rad2deg(np.arctan2(-ni._u, -ni._v)) % 360
    out["np_sp_hpa"] = ni.PS * 10.0; out["np_precip_mm"] = ni.PRECTOTCORR
    WX = pd.DataFrame(out)
    WX = pd.concat([WX, stw], axis=1)
    WX.index.name = "ts_ist"
    for c in WX.columns:
        WX[c] = WX[c].astype("float32")
    WX.reset_index().to_parquet(OUT / "weather_hourly_ist.parquet", index=False)
    print("weather", WX.shape, WX.index.min(), WX.index.max(), flush=True)


if __name__ == "__main__":
    main()
