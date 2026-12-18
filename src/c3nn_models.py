"""Stage 3c (neural): MLP and N-HiTS trained from scratch (PyTorch, CPU), direct multi-horizon, quantile (pinball) loss.

Plugs into the Stage 3a framework (pm25bt.py). Features come from scripts/ml_common.py (read only, not changed here).
  arch "mlp"   : MLP on engineered origin features (lags, rolling stats, past weather) and, for each of the 7 target days,
                 calendar, Diwali/stubble flags and the JMA forecast at lead K = h.
  arch "nhits" : N-HiTS (Challu et al. 2023): 3 blocks, input pooling 4/2/1, hierarchical interpolation, residual backcast on
                 the last W = 56 values, plus the same exogenous vector in every block.
Target: z[s+h] - z[s], z = transform(y) (log or none), divided by one scale fitted on the training window. 19 quantiles per horizon.
Point forecast = q50 (median; for a quantile model the median is the same on log and raw scale, so no bias adjustment exists).
Raw-scale quantiles are clipped at 0 (PM2.5 cannot be negative; matters for transform "none" only).
Ensemble: n_seeds networks, quantile average, then sorted (no crossing).
Hyper-parameters: random search, scored by expanding-window time-series CV inside the training window (4 folds of 6 months),
once per calendar year of the origin (first refit of each year).
lockdown: "keep" | "dummy" (target-in-lockdown and origin-window flags as inputs) | "drop" (masked loss cells of affected pairs).
"""
from __future__ import annotations
import os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import pm25bt as bt
import ml_common as mc

torch.set_num_threads(int(os.environ.get("C3NN_THREADS", "4")))
NQ = len(bt.QLEVELS)
TAUS = torch.tensor(bt.QLEVELS, dtype=torch.float32)


class MLP(nn.Module):
    def __init__(self, d_in, hidden, drop, n_layers=2):
        super().__init__()
        L = []; d = d_in
        for _ in range(n_layers):
            L += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(drop)]; d = hidden
        L += [nn.Linear(d, 7 * NQ)]
        self.net = nn.Sequential(*L)

    def forward(self, w, x):
        return self.net(x).view(-1, 7, NQ)


class NHiTSBlock(nn.Module):
    def __init__(self, W, d_x, pool, hidden, drop):
        super().__init__()
        self.W, self.pool = W, pool
        self.pooled = W // pool
        self.n_knots = max(2, int(np.ceil(7 / max(1, pool))))
        self.mlp = nn.Sequential(nn.Linear(self.pooled + d_x, hidden), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop))
        self.back = nn.Linear(hidden, self.pooled)
        self.fore = nn.Linear(hidden, self.n_knots * NQ)

    def forward(self, w, x):
        p = nn.functional.max_pool1d(w.unsqueeze(1), self.pool).squeeze(1) if self.pool > 1 else w
        hdn = self.mlp(torch.cat([p, x], 1))
        b = nn.functional.interpolate(self.back(hdn).unsqueeze(1), size=self.W, mode="linear", align_corners=True).squeeze(1)
        f = self.fore(hdn).view(-1, NQ, self.n_knots)
        f = nn.functional.interpolate(f, size=7, mode="linear", align_corners=True).transpose(1, 2)   # (B, 7, NQ)
        return b, f


class NHiTS(nn.Module):
    def __init__(self, W, d_x, hidden, drop, pools=(4, 2, 1)):
        super().__init__()
        self.blocks = nn.ModuleList([NHiTSBlock(W, d_x, k, hidden, drop) for k in pools])

    def forward(self, w, x):
        res = w; out = 0
        for blk in self.blocks:
            b, f = blk(res, x)
            res = res - b; out = out + f
        return out


def pinball_loss(pred, y, mask):
    d = y.unsqueeze(-1) - pred
    l = torch.maximum(TAUS * d, (TAUS - 1) * d).mean(-1)
    return (l * mask).sum() / mask.sum().clamp(min=1)


class Prep:
    """History -> network inputs. Scalers are fitted on the training window only."""
    W = 56

    def __init__(self, tr, arch, use_fc=True, use_wx=True, use_ev=True, lockdown="keep"):
        self.tr, self.arch, self.use_fc, self.use_wx, self.use_ev, self.lockdown = tr, arch, use_fc, use_wx, use_ev, lockdown

    def blocks(self, y, xp, fc, origins):
        """win (n,W) relative to the last value, last (n,), X (n,d)."""
        z = pd.Series(self.tr.fwd(y.to_numpy()), index=y.index)
        zf = z.ffill(limit=3)
        base = mc.base_features(y, xp, self.tr)
        win = np.stack([zf.shift(k).reindex(origins).to_numpy() for k in range(self.W - 1, -1, -1)], axis=1)
        last = win[:, -1].copy()
        parts = []
        if self.arch == "mlp":
            cols = [c for c in base.columns if c.startswith("z_") or c == "n_miss14"]
            B = base.reindex(origins)[cols].to_numpy(float)
            rel = np.array([1.0 if (c.startswith("z_l") or c.startswith("z_m") or c in ("z_max7", "z_min7")) else 0.0 for c in cols])
            parts.append(B - last[:, None] * rel)
        if self.use_wx:
            wc = [c for c in base.columns if c.startswith("x_")]
            parts.append(base.reindex(origins)[wc].to_numpy(float))
        for h in range(1, 8):
            F = mc.design(base, fc, origins, h, lockdown=self.lockdown)
            cols = ["sin1", "cos1", "sin2", "cos2"]
            if self.use_ev: cols += ["diwali_off", "diwali_win", "stubble"]
            if self.use_fc: cols += [c for c in mc.GROUPS["fc"] if c in F.columns]
            if self.lockdown == "dummy": cols += ["lock_tgt", "lock_win"]
            parts.append(F[cols].to_numpy(float))
        return win - last[:, None], last, np.concatenate(parts, axis=1)

    def fit_scalers(self, win, X, D):
        self.w_sd = float(np.nanstd(win)) + 1e-6
        self.mu = np.nanmean(X, axis=0); self.sd = np.nanstd(X, axis=0) + 1e-6
        self.t_sd = float(np.nanstd(D)) + 1e-6
        self.nan_cols = np.where(np.isnan(X).any(axis=0))[0]

    def transform(self, win, X):
        w = np.nan_to_num(win / self.w_sd, nan=0.0).astype(np.float32)
        Xs = (X - self.mu) / self.sd
        flag = np.isnan(Xs[:, self.nan_cols[:1]]).astype(float) if len(self.nan_cols) else np.zeros((len(X), 0))
        Xs = np.clip(np.nan_to_num(Xs, nan=0.0), -6, 6)
        return w, np.concatenate([Xs, flag], axis=1).astype(np.float32)


def train_table_nn(hist, prep, tr, min_origin="2018-01-29"):
    """Pairs (origin s, targets s+1..s+7). Cells with a target after hist.origin or a missing target are NaN (masked)."""
    y = hist.y
    origins = y.index[(y.index >= pd.Timestamp(min_origin)) & (y.index < hist.origin)]
    win, last, X = prep.blocks(y, hist.x_past, hist.fc, origins)
    z = pd.Series(tr.fwd(y.to_numpy()), index=y.index)
    T = np.stack([z.reindex(origins + pd.Timedelta(days=h)).to_numpy() for h in range(1, 8)], axis=1)
    known = (origins.to_numpy()[:, None] + pd.to_timedelta(np.arange(1, 8), unit="D").to_numpy()[None, :]) <= hist.origin.to_datetime64()
    D = np.where(known, T, np.nan) - last[:, None]
    if prep.lockdown == "drop":
        for h in range(1, 8):
            D[mc.lock_mask(origins, h), h - 1] = np.nan
    ok = ~np.isnan(last) & (~np.isnan(D)).any(axis=1)
    return origins[ok], win[ok], X[ok], D[ok]


def fit_net(arch, cfg, w, x, d, seed, epochs, t_sd):
    torch.manual_seed(seed); np.random.seed(seed)
    net = MLP(x.shape[1], cfg["hidden"], cfg["drop"], cfg.get("layers", 2)) if arch == "mlp" else NHiTS(w.shape[1], x.shape[1], cfg["hidden"], cfg["drop"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    wt, xt = torch.from_numpy(w), torch.from_numpy(x)
    ds = d / t_sd
    dt = torch.from_numpy(np.nan_to_num(ds).astype(np.float32)); mk = torch.from_numpy((~np.isnan(d)).astype(np.float32))
    n = len(wt); bs = cfg.get("bs", 128)
    for _ in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = pinball_loss(net(wt[idx], xt[idx]), dt[idx], mk[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sched.step()
    net.eval()
    return net


def predict_nets(nets, w, x, t_sd):
    with torch.no_grad():
        out = [net(torch.from_numpy(w), torch.from_numpy(x)).numpy() for net in nets]
    return np.mean(out, axis=0) * t_sd                        # (n,7,NQ) change of z


GRID = dict(hidden=[32, 64, 128, 256], drop=[0.0, 0.1, 0.3], wd=[1e-4, 1e-2, 1e-1], lr=[1e-3, 3e-3], layers=[1, 2])
DEFAULT = dict(hidden=64, drop=0.1, wd=1e-2, lr=2e-3, layers=2)


class NNForecaster(bt.Forecaster):
    def __init__(self, arch="mlp", tr=None, n_seeds=5, epochs=60, tune=True, n_iter=10, name=None, use_fc=True, use_wx=True,
                 use_ev=True, lockdown="keep", seed=0, reuse=None, cv_epochs=30):
        self.arch = arch; self.tr = tr or bt.BoxCox(0.0); self.n_seeds = n_seeds; self.epochs = epochs; self.tune = tune
        self.n_iter = n_iter; self.seed = seed; self.cv_epochs = cv_epochs
        self.prep = Prep(self.tr, arch, use_fc, use_wx, use_ev, lockdown)
        self.cfg = dict(DEFAULT); self.tuned_year = None; self.reuse = reuse
        self.name = name or arch
        self.nets = []; self.fit_time = 0.0; self.pred_time = 0.0; self.tune_time = 0.0; self.n_fit = 0; self.tune_log = []

    def _cv(self, cfg, tab, folds):
        origins, w, x, d = tab; sc = []
        for cut, end in folds:
            trm = (origins + pd.Timedelta(days=7) <= cut)                       # all 7 targets known before the fold start
            va = (origins >= cut) & (origins < end - pd.Timedelta(days=7))      # all 7 targets inside the training window
            if trm.sum() < 300 or va.sum() < 30:
                continue
            self.prep.fit_scalers(w[trm], x[trm], d[trm]); wa, xa = self.prep.transform(w, x)
            net = fit_net(self.arch, cfg, wa[trm], xa[trm], d[trm], self.seed, self.cv_epochs, self.prep.t_sd)
            pr = np.sort(predict_nets([net], wa[va], xa[va], self.prep.t_sd), axis=-1)
            sc.append(np.nanmean(np.abs(d[va] - pr[:, :, 9])))                   # MAE of the median on the transformed scale
        return float(np.mean(sc))

    def _tune(self, hist, tab):
        o = hist.origin
        folds = [(o - pd.DateOffset(months=6 * k), o - pd.DateOffset(months=6 * (k - 1))) for k in (4, 3, 2, 1)]
        rng = np.random.default_rng(self.seed + o.year)
        cands = [dict(DEFAULT)] + [{k: v[rng.integers(len(v))] for k, v in GRID.items()} for _ in range(self.n_iter - 1)]
        sc = [self._cv(c, tab, folds) for c in cands]
        i = int(np.argmin(sc))
        self.tune_log.append(dict(origin=o, best=cands[i], best_cv=sc[i], default_cv=sc[0], all_cv=sc))
        return cands[i]

    def fit(self, hist):
        t0 = time.time()
        tab = train_table_nn(hist, self.prep, self.tr)
        if self.reuse is not None and hist.origin.year in self.reuse:
            self.cfg = self.reuse[hist.origin.year]
        elif self.tune and self.tuned_year != hist.origin.year:
            t1 = time.time(); self.cfg = self._tune(hist, tab); self.tuned_year = hist.origin.year; self.tune_time += time.time() - t1
        origins, w, x, d = tab
        self.prep.fit_scalers(w, x, d); wa, xa = self.prep.transform(w, x)
        self.nets = [fit_net(self.arch, self.cfg, wa, xa, d, self.seed * 100 + s, self.epochs, self.prep.t_sd) for s in range(self.n_seeds)]
        self.fit_time += time.time() - t0; self.n_fit += 1

    def predict(self, hist, horizon):
        t0 = time.time()
        o = pd.DatetimeIndex([hist.origin])
        win, last, X = self.prep.blocks(hist.y.iloc[-120:], hist.x_past.iloc[-120:], hist.fc, o)
        w, x = self.prep.transform(win, X)
        dq = np.sort(predict_nets(self.nets, w, x, self.prep.t_sd), axis=-1)[0]     # (7, NQ)
        qs = np.maximum(self.tr.inv(last[0] + dq), 0.0)
        self.pred_time += time.time() - t0
        return bt.Forecast(qs[:, 9].copy(), qs)
