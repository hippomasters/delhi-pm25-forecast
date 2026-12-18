"""Hold-out step 3 (task t_46b973e8, protocol sections 3-4 and 7): fit one model ONCE at origin 2026-11-08, then roll through the hold-out origins.
Usage: python -I scripts/621_holdout_run.py <gbm|mlp|dhr|naive> --root DIR_WITH_data/processed --out OUT_DIR [--leaktest-only | --no-leaktest]
Frozen configuration (protocol section 3.1). No tuning, no refit after the first origin. Only state (history, lags, weather, DHR state) is updated.
The leak test replaces target values, observed weather (all after 2026-11-08) and forecast rows for days after 2026-11-15 by random numbers and fits again at the
first origin only; the first-origin forecast must not change. This script never reads a score of the hold-out window."""
import sys, os, json, time, pathlib, argparse, platform, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, pandas as pd
import pm25bt as bt

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--first", default="2026-11-08"); ap.add_argument("--last", default=None); ap.add_argument("--tag", default="")
ap.add_argument("--leaktest-only", action="store_true"); ap.add_argument("--no-leaktest", action="store_true")
a = ap.parse_args()
OUT = pathlib.Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
FIRST = pd.Timestamp(a.first)   # 2026-11-08 for the hold-out; other values only for the regression test against Stage 3
GBM_PARAMS = dict(num_leaves=16, learning_rate=0.02, n_estimators=400, min_child_samples=20, colsample_bytree=0.5, reg_lambda=0.0, subsample=0.7)   # gbm3c_tuning_main_log.csv, row 2026-01-10
MLP_CFG = {2026: dict(hidden=128, drop=0.3, wd=0.01, lr=0.001, layers=1)}                                                                          # c3nn_params_mlp_log.json, key 2026


def make(name):
    if name == "gbm":
        import gbm3c as g
        m = g.GBM3c(transform="log", name="holdout_gbm", n_iter=24, seed=0)
        m.params = dict(GBM_PARAMS); m.tuned_year = 2026               # fit() skips the tuning step for origin year 2026
        return m
    if name == "mlp":
        import c3nn_models as cn
        return cn.NNForecaster(arch="mlp", tr=bt.BoxCox(0.0), name="holdout_mlp", n_seeds=5, epochs=60, tune=False, reuse=dict(MLP_CFG), lockdown="keep")
    if name == "dhr":
        import pm25stat as ps
        return ps.DynReg("holdout_dhr", (2, 0, 1), "log", K_year=6)
    if name == "naive":
        return bt.Benchmark("naive", bt.BoxCox(0.0))
    raise SystemExit("unknown model")


def run(name, data, last_origin=None):
    m = make(name); t0 = time.time()
    fc = bt.backtest(lambda: m, data, first_origin=FIRST, last_origin=last_origin, refit_every=10 ** 6, horizon=7, progress=False)
    fc["model"] = f"holdout_{name}"
    return fc, m, time.time() - t0


data = bt.load_data(flat_limit=6, root=a.root)
print("data: target", data.y.index.min().date(), data.y.index.max().date(), "valid in hold-out", int(data.y.loc[FIRST + pd.Timedelta(days=1):].notna().sum()), flush=True)
qc = [c for c in bt.QLEVELS]
# ---------------- leak test
if not a.no_leaktest:
    rng = np.random.default_rng(7)
    d2 = bt.Data(y=data.y.copy(), x_past=data.x_past.copy(), fc=data.fc.copy())
    after = FIRST + pd.Timedelta(days=1)
    d2.y.loc[after:] = rng.uniform(20, 400, len(d2.y.loc[after:]))
    d2.x_past.loc[after:] = rng.normal(size=d2.x_past.loc[after:].shape)
    late = d2.fc.index > FIRST + pd.Timedelta(days=7); d2.fc.loc[late] = rng.normal(size=d2.fc.loc[late].shape)
    f1, _, t1 = run(a.model, data, last_origin=FIRST); f2, _, t2 = run(a.model, d2, last_origin=FIRST)
    qcols = [c for c in f1.columns if c.startswith("q") and c[1:].isdigit()]
    dp = float(np.nanmax(np.abs(f1.point.to_numpy() - f2.point.to_numpy()))); dq = float(np.nanmax(np.abs(f1[qcols].to_numpy() - f2[qcols].to_numpy())))
    ok = dp < 1e-9 and dq < 1e-9
    res = dict(model=a.model, test="future target, observed weather and forecast rows after 2026-11-15 replaced by random numbers; first-origin forecast compared", max_abs_diff_point=dp, max_abs_diff_quantiles=dq, result="PASS" if ok else "FAIL", n_rows=len(f1), fit_predict_s=[t1, t2])
    json.dump(res, open(OUT / f"holdout_leaktest_{a.model}.json", "w"), indent=1); print("LEAKTEST", res, flush=True)
    f1.to_parquet(OUT / f"holdout_leaktest_base_fc_{a.model}.parquet")
    if not ok:
        raise SystemExit("leak test FAILED")
    if a.leaktest_only:
        sys.exit(0)
# ---------------- the one hold-out run
fc, m, tot = run(a.model, data, last_origin=pd.Timestamp(a.last) if a.last else None)
fc.to_parquet(OUT / f"holdout_fc_{a.model}{a.tag}.parquet")
info = dict(model=a.model, total_s=tot, n_rows=len(fc), n_origins=int(fc.origin.nunique()), first_origin=str(fc.origin.min().date()), last_origin=str(fc.origin.max().date()),
            python=platform.python_version(), platform=platform.platform(), cpu_count=os.cpu_count(), pandas=pd.__version__, numpy=np.__version__)
for mod in ("lightgbm", "torch", "statsmodels"):
    try:
        info[mod] = __import__(mod).__version__
    except Exception:
        pass
if a.model == "gbm":
    info["n_fits"] = len(m.fit_log); info["fit"] = [{k: (str(v) if k == "origin" else v) for k, v in r.items()} for r in m.fit_log]
if a.model == "mlp":
    info["n_fits"] = m.n_fit; info["cfg"] = m.cfg; info["fit_s"] = m.fit_time
if a.model == "dhr":
    info["log"] = m.log
json.dump(info, open(OUT / f"holdout_info_{a.model}{a.tag}.json", "w"), indent=1, default=str)
print("done", a.model, round(tot), "s;", len(fc), "rows;", fc.origin.min().date(), "..", fc.origin.max().date(), flush=True)
