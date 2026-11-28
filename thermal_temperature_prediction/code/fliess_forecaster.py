"""Fliess-signature forecaster (FSF) - 19 Nov. CPU only, closed form.

Physics. Rack air temperature is a convective heat balance: the heat carried away is airflow x temperature
difference, so the thermal state x obeys a BILINEAR controlled ODE driven by the inputs U = (time, power,
airflow / inlet temperature):
      dx = (A0 x + b0) dt + sum_i (A_i x + b_i) dU^i,          y = c'x.
For such systems the Chen-Fliess expansion is exact (Chen 1957, Fliess 1981):
      y(t0+h) = sum over words w of  <c, A_w x0 + b_w>  *  S^w(U on [t0, t0+h])
where S^w are the iterated integrals (path signature) of the input path. The coefficients are AFFINE in the
hidden state x0, and the depth-M truncation error is at most (K ||U||_1-var)^(M+1) / (M+1)!.

Model (one linear functional shared by all 96 horizons - time invariance):
      y(t0+h) - y(t0-1) = sum_{|w|<=M} sum_j theta_{w,j} S^w_{t0-1 -> t0+h}(U) z_j(t0)  +  daily Fourier(t0+h)
  z(t0) = observable summary of the hidden state x0 (1, last value, recent means of y, recent driver means).
  Fitted by ridge regression: convex, unique optimum, solved in closed form (no SGD, no seeds).
  cov_mode future: the forecast-day drivers are the measured ones (oracle, same as all other models);
  cov_mode past:   they are replaced by yesterday's drivers (no oracle).

  python fliess_forecaster.py <csv> <target> <val_days> [--cov_mode future|past] [--scenarios 1 2 3]
Model selection uses the validation days only; the test days are scored once, for the chosen setting."""
import os, sys, time, argparse
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")                       # keep total CPU under 90 % next to the running jobs
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import psutil

_me = psutil.Process()                                  # hard CPU cap: 4 of 24 cores, below-normal priority
_lo, _hi = (int(v) for v in os.environ.get("FSF_CORES", "20-23").split("-"))   # 19 Nov: e.g. FSF_CORES=16-19
_me.cpu_affinity(list(range(_lo, _hi + 1)))
_me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_all as B

H = 96


def sig_features(D, C, Dn, S, M, lag, scale=0.5, lag_cols=None):
    """prefix signatures of the input path (time + Dn drivers) from t0-1 to t0+h, h = 0..H-1 -> (n, H, n_sig)
    lag_cols (20 Nov): lag only these driver columns (e.g. power), keep the others as measured (a planned set point)"""
    S = np.asarray(S)
    n = len(S)
    u = C[:, :Dn]
    idx = S[:, None] + np.arange(-1, H)                  # t0-1 .. t0+H-1
    U = u[idx].astype(np.float64)
    if lag:                                              # past mode: forecast-day drivers unknown -> yesterday's
        if lag_cols is None:
            U[:, 1:] = u[idx[:, 1:] - lag]
        else:
            U[:, 1:, lag_cols] = u[idx[:, 1:] - lag][:, :, lag_cols]
    tch = (np.arange(-1, H, dtype=np.float64) + 1)[None, :, None] / H
    X = np.concatenate([np.broadcast_to(tch, (n, H + 1, 1)), scale * U], 2)
    d = X.shape[2]
    dX = np.diff(X, axis=1)                              # (n, H, d)
    S1, S2, S3 = np.zeros((n, d)), np.zeros((n, d, d)), np.zeros((n, d, d, d))
    out = []
    for k in range(H):
        a = dX[:, k]
        aa = a[:, :, None] * a[:, None, :]
        if M >= 3:
            S3 = S3 + S2[:, :, :, None] * a[:, None, None, :] + S1[:, :, None, None] * aa[:, None, :, :] / 2 \
                 + aa[:, :, :, None] * a[:, None, None, :] / 6
        if M >= 2:
            S2 = S2 + S1[:, :, None] * a[:, None, :] + aa / 2
        S1 = S1 + a
        parts = [np.ones((n, 1)), S1]
        if M >= 2:
            parts.append(S2.reshape(n, -1))
        if M >= 3:
            parts.append(S3.reshape(n, -1))
        out.append(np.concatenate(parts, 1))
    return np.stack(out, 1)                              # (n, H, n_sig)


def state_features(y, C, Dn, S, L):
    """observable summary of the hidden thermal state at the forecast origin"""
    S = np.asarray(S)
    last = y[S - 1]
    z = [np.ones(len(S)), last]
    for w in (4, 24, 96, 672):
        if w <= L:
            z.append(y[S[:, None] + np.arange(-w, 0)].mean(1) - last)
    for w in (4, 96):
        for j in range(Dn):
            z.append(C[S[:, None] + np.arange(-w, 0), j].mean(1))
    return np.stack(z, 1).astype(np.float64), last


def daily_features(D, C, nk, S, K=3):
    S = np.asarray(S)
    t = (S[:, None] + np.arange(H)) % 96 / 96.0          # time of day of each target step (data start at 00:00 +- offset)
    f = []
    for k in range(1, K + 1):
        f += [np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)]
    F = np.stack(f, 2)
    if nk:                                               # calendar at issue time (S2, S3)
        F = np.concatenate([F, np.broadcast_to(C[S, -nk:][:, None, :], (len(S), H, nk))], 2)
    return F


def design(D, C, Dn, nk, S, L, M, lag, variant="full"):
    """variant (ablations, 19 Nov): full = signature x state (Chen-Fliess, bilinear);
    additive = signature and state side by side, no products (drops the state-dependent coefficients);
    time_path = the path holds time only (no forecast-day drivers; state summary unchanged)
    planned = (20 Nov) forecast-day inlet temperature known (the operator's planned set point), forecast-day power NOT
              known (replaced by yesterday's) - the realistic control setting for an outlet-temperature forecast"""
    if variant == "planned":
        pc = [D.drivers.index("P_node_mean")] if "P_node_mean" in D.drivers else [0]
        sig = sig_features(D, C, Dn, S, M, H, lag_cols=pc)
    else:
        sig = sig_features(D, C, 0 if variant == "time_path" else Dn, S, M, lag)
    z, last = state_features(D.y, C, Dn, S, L)
    if variant == "additive":
        X = np.concatenate([sig, np.broadcast_to(z[:, None, :], (len(S), H, z.shape[1]))], 2)
    else:
        X = (sig[:, :, :, None] * z[:, None, None, :]).reshape(len(S), H, -1)
    X = np.concatenate([X, daily_features(D, C, nk, S)], 2)
    return X, last


class FSF:
    def __init__(self, M, alphas, L, Dn, nk, lag, variant="full"):
        self.M, self.alphas, self.L, self.Dn, self.nk, self.lag = M, alphas, L, Dn, nk, lag
        self.variant = variant

    def fit(self, D, C, S, chunk=400):
        G = Xs = ys = None
        n = 0
        Yall = D.y
        for i in range(0, len(S), chunk):
            s = S[i:i + chunk]
            X, last = design(D, C, self.Dn, self.nk, s, self.L, self.M, self.lag, self.variant)
            Y = Yall[np.asarray(s)[:, None] + np.arange(H)] - last[:, None]
            X, Y = X.reshape(-1, X.shape[2]), Y.reshape(-1).astype(np.float64)
            if G is None:
                G, Xs, ys, Xy, yy = np.zeros((X.shape[1],) * 2), np.zeros(X.shape[1]), 0.0, np.zeros(X.shape[1]), 0.0
            G += X.T @ X; Xs += X.sum(0); Xy += X.T @ Y; ys += Y.sum(); n += len(Y)
        mx, my = Xs / n, ys / n
        Gc = G / n - np.outer(mx, mx)
        cy = Xy / n - mx * my
        sd = np.sqrt(np.clip(np.diag(Gc), 1e-12, None))
        keep = np.diag(Gc) > 1e-10                       # drop constant columns (e.g. the all-ones product)
        Gs = Gc[np.ix_(keep, keep)] / np.outer(sd[keep], sd[keep])
        cs = cy[keep] / sd[keep]
        self.sol = {}
        for a in self.alphas:
            th = np.linalg.solve(Gs + a * np.eye(keep.sum()), cs)
            w = np.zeros(len(mx)); w[keep] = th / sd[keep]
            self.sol[a] = (w, my - mx @ w)
        self.n_params = int(keep.sum()) + 1
        return self

    def predict(self, D, C, S, a):
        X, last = design(D, C, self.Dn, self.nk, S, self.L, self.M, self.lag, self.variant)
        w, b = self.sol[a]
        return X @ w + b + last[:, None]


def nrmse(err):
    return float(np.sqrt((err ** 2).mean(1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("target"); ap.add_argument("val_days", type=int)
    ap.add_argument("--cov_mode", default="future", choices=["future", "past"])
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(HERE, "fliess_exp")
    os.makedirs(out, exist_ok=True)
    B.A = argparse.Namespace(file=os.path.join(HERE, a.file), target=None, drop=[], test_frac=0.2, val_days=a.val_days,
                             cov_mode=a.cov_mode, stride=a.stride, refit_days=14, out=out)
    B.A.target = B.resolve_target(B.A.file, a.target)
    D = B.Data(B.A)
    lag = 0 if a.cov_mode == "future" else H
    alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    print(f"{a.file} {B.A.target} sd {D.sd:.3f}  cov_mode {a.cov_mode}  test days {len(D.test_idx)}", flush=True)
    for sc in a.scenarios:
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C)
        Dn = C.shape[1] - nk
        best = None
        for M in (1, 2, 3):
            t0 = time.time()
            m = FSF(M, alphas, L, Dn, nk, lag).fit(D, C, D.train_starts(D.first_val, L, a.stride))
            for al in alphas:
                v = nrmse(m.predict(D, C, D.val_idx, al) - D.y[D.val_idx[:, None] + np.arange(H)])
                if best is None or v < best[0]:
                    best = (v, M, al)
            print(f"  S{sc} depth {M}: val best so far {best[0]:.4f} (M={best[1]}, alpha={best[2]:g}; "
                  f"{m.n_params} params, {time.time() - t0:.0f}s)", flush=True)
        v, M, al = best
        t0 = time.time()
        m = FSF(M, [al], L, Dn, nk, lag).fit(D, C, D.train_starts(D.first_test, L, a.stride))
        preds = []
        for k, s in enumerate(D.test_idx):               # same protocol as the external models: refit every 14 test days
            if k and k % 14 == 0:
                m = FSF(M, [al], L, Dn, nk, lag).fit(D, C, D.train_starts(int(s), L, a.stride))
            preds.append(m.predict(D, C, [int(s)], al)[0])
        err = np.array(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
        t = nrmse(err)
        np.save(os.path.join(out, f"err_{os.path.splitext(a.file)[0]}_{a.cov_mode}_S{sc}.npy"), err)
        print(f"S{sc} FSF  chosen on validation: depth {M}, alpha {al:g}  ->  val {v:.4f}  TEST N-RMSE {t:.4f} "
              f"= {t * D.sd:.3f} C   ({m.n_params} params, test protocol {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
