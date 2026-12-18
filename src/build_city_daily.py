"""Stage 2 build, part 2: city series (hourly and daily) and station daily series, from data/processed/pm25_hourly_station.parquet.

City-level variants (all are facts; none is chosen):
  mean_all    mean over all stations with a valid value in that hour
  median_all  median over the same values
  mean_clean  mean after excluding rows with flag_any
  mean_core   mean_clean over the core station set (stations with >= CORE_MIN valid share of hours in every year 2019-2025)
Daily value = mean of valid hourly values of that IST day when at least DAY_MIN_HOURS hours are valid, else NaN.
"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed"
CORE_MIN = 0.85
DAY_MIN_HOURS = 18


def main():
    P = pd.read_parquet(OUT / "pm25_hourly_station.parquet")
    V = P[P.pm25.notna()].copy()
    # core station set
    full = V[(V.year >= 2019) & (V.year <= 2025)]
    hours_in_year = {y: (366 if y % 4 == 0 else 365) * 24 for y in range(2019, 2026)}
    sh = full.groupby(["station_id", "year"]).size().unstack(fill_value=0)
    sh = sh.reindex(columns=range(2019, 2026), fill_value=0)
    share = sh.div(pd.Series(hours_in_year))
    core = sorted(share.index[(share >= CORE_MIN).all(axis=1)])
    share.round(4).to_csv(OUT / "station_year_valid_share_2019_2025.csv")
    pd.Series(core, name="station_id").to_csv(OUT / "core_stations.csv", index=False)
    print("core stations", len(core), flush=True)

    def agg(df, name):
        g = df.groupby("ts_ist").pm25
        return pd.DataFrame({f"{name}": g.mean(), f"n_{name}": g.count()})

    clean = V[~V.flag_any]
    grid = pd.date_range(P.ts_ist.min(), P.ts_ist.max(), freq="h")
    H = pd.DataFrame(index=grid)
    H.index.name = "ts_ist"
    a = V.groupby("ts_ist").pm25
    H["mean_all"] = a.mean(); H["n_all"] = a.count(); H["median_all"] = a.median()
    H["sd_all"] = a.std()
    c = clean.groupby("ts_ist").pm25
    H["mean_clean"] = c.mean(); H["n_clean"] = c.count()
    k = clean[clean.station_id.isin(core)].groupby("ts_ist").pm25
    H["mean_core"] = k.mean(); H["n_core"] = k.count()
    H["n_all"] = H.n_all.fillna(0).astype("int16"); H["n_clean"] = H.n_clean.fillna(0).astype("int16"); H["n_core"] = H.n_core.fillna(0).astype("int16")
    H = H.reset_index()
    H.to_parquet(OUT / "pm25_city_hourly.parquet", index=False)

    # daily city
    D = H.set_index("ts_ist")
    day = D.index.floor("D")
    out = {}
    for col in ("mean_all", "median_all", "mean_clean", "mean_core"):
        g = D[col].groupby(day)
        m = g.mean(); n = g.count()
        out[col] = m.where(n >= DAY_MIN_HOURS)
        out[f"n_hours_{col}"] = n
    DD = pd.DataFrame(out)
    DD.index.name = "date_ist"
    DD.reset_index().to_csv(OUT / "pm25_city_daily.csv", index=False)

    # station daily
    S = V.assign(date_ist=V.ts_ist.dt.floor("D"))
    g = S.groupby(["station_id", "date_ist"]).pm25
    SD = pd.DataFrame({"pm25_daily_mean": g.mean(), "n_hours": g.count()}).reset_index()
    SD["pm25_daily_mean"] = SD.pm25_daily_mean.where(SD.n_hours >= DAY_MIN_HOURS).astype("float32")
    SD.to_parquet(OUT / "pm25_station_daily.parquet", index=False)
    print("city hourly", H.shape, "daily", DD.shape, "station daily", SD.shape, flush=True)
    print("hours with n_all==0:", int((H.n_all == 0).sum()), "days NaN (mean_all):", int(DD.mean_all.isna().sum()), "of", len(DD))


if __name__ == "__main__":
    main()
