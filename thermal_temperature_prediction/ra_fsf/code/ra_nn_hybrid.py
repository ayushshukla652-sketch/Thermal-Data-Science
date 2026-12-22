"""RA-FSF + neural network (stacking, causal walk-forward).
Base forecast = RA-FSF (saved test errors err_*.npy: error = forecast - actual, so the RA-FSF forecast itself is known for every test day).
A small MLP learns to predict RA-FSF's OWN error for the next day from information known at midnight:
   yesterday's and the day-before's RA-FSF error (hourly means), the last 24 h of the target relative to its last value (hourly),
   the driver profile of the last day (hourly means, relative to its mean), day-of-week.
Walk-forward: the first INIT days train only; then the network is refit every 14 days on ALL earlier days (never on the day it predicts).
Gate (as in RA-FSF): the correction is blended in with weight w in {0, .25, .5, 1} chosen on the last 14 training days; w=0 unless it beats 0 by >1%.
Output: ra_nn_hybrid.csv (per dataset: baseline vs hybrid N-RMSE x sigma on the evaluation days) and a printed table.
Usage: python ra_nn_hybrid.py"""
import os, sys, argparse, time
os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; os.environ["OPENBLAS_NUM_THREADS"] = "4"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, torch, torch.nn as nn
import psutil; psutil.Process().cpu_affinity([20, 21, 22, 23]); torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fliess_forecaster as F, fsf_bench as FB
B = F.B; H = 96; EX = os.path.join(HERE, "fliess_exp")
import argparse as _ap


def load(key, frac):
    if key == "kula":
        from kula_fsf import KulaData; return KulaData(r"C:\Projects\ayush.s\prob1.csv")
    csv, target, vd = FB.DS[key] if key in FB.DS else ("m100y_15min.csv", "T_inlet", 14)
    B.A = _ap.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=frac, val_days=vd, cov_mode="past", stride=4, refit_days=14, out=EX)
    B.A.target = B.resolve_target(B.A.file, target); return B.Data(B.A)


def feats(D, e, k, Dn_cols):
    """features for test day k (known at its midnight): errors of days k-1, k-2; history; drivers; calendar"""
    s = int(D.test_idx[k]); y = D.y.astype(np.float64)
    hist = y[s - 96:s]; last = hist[-1]
    f = [np.nan_to_num(np.nanmean((hist - last).reshape(24, 4), 1))]
    for j in (1, 2):
        f.append(np.nan_to_num(np.nanmean(e[k - j].reshape(24, 4), 1)) if k - j >= 0 else np.zeros(24))
    if Dn_cols:
        c = D.df[Dn_cols].to_numpy(np.float64)[s - 96:s]; c = (c - c.mean(0)) / (c.std(0) + 1e-8)
        f.append(np.nan_to_num(c.reshape(24, 4, -1).mean(1).T.reshape(-1)))
    d = pd.Timestamp(D.df.index[s]).dayofweek; f.append(np.array([np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)]))
    return np.concatenate(f)


class Net(nn.Module):
    def __init__(s, i, h=64):
        super().__init__(); s.n = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, H))
    def forward(s, x): return s.n(x)


def fit_predict(Xtr, Ytr, Xte, seeds=5, epochs=300):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); T = torch.tensor(np.nan_to_num(Ytr), dtype=torch.float32)
    M = torch.tensor(~np.isnan(Ytr), dtype=torch.float32); Xt = torch.tensor((Xte - mu) / sd, dtype=torch.float32); out = []
    for sdd in range(seeds):
        torch.manual_seed(sdd); m = Net(A.shape[1]); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2)
        for _ in range(epochs):
            opt.zero_grad(); loss = (((m(A) - T) ** 2) * M).sum() / M.sum(); loss.backward(); opt.step()
        m.eval(); out.append(m(Xt).detach().numpy())
    return np.mean(out, 0)


def nr(e): return float(np.sqrt(np.nanmean(e ** 2, 1)).mean())


def run(key, frac, errfile, init_frac=0.4):
    D = load(key, frac); e = np.load(os.path.join(EX, errfile)); n = len(e); sd = D.sd
    cols = [c for c in D.drivers if c in D.df.columns][:4]
    X = np.stack([feats(D, e, k, cols) for k in range(n)]); init = max(20, int(init_frac * n))
    if n - init < 14: return None
    pred = np.zeros_like(e); w_hist = []
    for k0 in range(init, n, 14):
        k1 = min(n, k0 + 14); tr = np.arange(0, k0)
        # choose the blend weight on the last 14 training days (model fit on the days before them)
        v0 = max(10, k0 - 14); pv = fit_predict(X[:v0], e[:v0], X[v0:k0]) if v0 >= 10 else np.zeros((k0 - v0, H))
        sc = {w: nr(e[v0:k0] - w * pv) for w in (0, .25, .5, 1)}; w = min(sc, key=sc.get)
        if sc[w] > sc[0] * 0.99: w = 0
        p = fit_predict(X[tr], e[tr], X[k0:k1]); pred[k0:k1] = w * p; w_hist.append(w)
    ev = slice(init, n); base = nr(e[ev]) * sd; hyb = nr(e[ev] - pred[ev]) * sd
    return dict(dataset=key, errfile=errfile, train_days_init=init, eval_days=n - init, base_C=base, hybrid_C=hyb, change_pct=100 * (hyb / base - 1), mean_blend=float(np.mean(w_hist)))


if __name__ == "__main__":
    jobs = [("m100y", 0.5, "err_ra42yf50fsf_m100y_S1.npy"), ("m100y", 0.3, "err_ra42yf30fsf_m100y_S1.npy"), ("m100", 0.2, "err_ra42fsf_m100_S1.npy"),
            ("a2", 0.2, "err_ra42fsf_a2_S1.npy"), ("frontier", 0.2, "err_ra42fsf_frontier_S1.npy"), ("dc1", 0.2, "err_ra42fsf_dc1_S1.npy"),
            ("dc2", 0.2, "err_ra42fsf_dc2_S1.npy"), ("kula", 0.2, "err_ra42fsf_kula_S1.npy"),
            ("m100y", 0.5, "err_ra42yf50fsf_m100y_S3.npy"), ("m100", 0.2, "err_ra42fsf_m100_S3.npy")]
    rows = []
    for key, frac, ef in jobs:
        t = time.time()
        try: r = run(key, frac, ef)
        except Exception as ex: r = dict(dataset=key, errfile=ef, note=f"failed: {type(ex).__name__}: {ex}")
        if r: rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(HERE, "ra_nn_hybrid.csv"), index=False)
