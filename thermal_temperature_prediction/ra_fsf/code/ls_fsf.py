"""LS-FSF: Level-Shape Fliess-Signature Forecaster (2 Dec 2026). ONE model with its own architecture, past data only,
closed form, CPU, seconds. Not an ensemble: two heads of one model, each solved by its own ridge.
  shape head : the FSF Chen-Fliess expansion (signature x state, time path only = FSF-0 design) gives the intra-day
               trajectory; its daily mean is removed -> zero-mean shape s(h)
  level head : y_level = mean(y[t0 .. t0+95]) - y[t0-1], predicted by ridge from a level context:
               hourly means of the look-back (relative to last value), FSF state summary, recent driver levels,
               calendar at issue time
  forecast   : y(t0+h) = y[t0-1] + level_hat + s(h)
Settings (FSF depth/alpha, level-head alpha) chosen on validation days only; test scored once; both heads refitted every
14 test days, exactly like the benchmark.    python ls_fsf.py <ds|all>  -> fliess_exp/ls_fsf.csv, err_lsfsf_<ds>_S<sc>.npy"""
import os, sys, time, argparse
os.environ.setdefault("FSF_CORES", "12-15")
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F
import fsf_bench as FB
B = F.B
H = 96
ALPHAS = [0.1, 1, 10, 100, 1e3, 1e4, 1e5]


def level_feats(D, C, Dn, nk, S, L):
    S = np.asarray(S); y = D.y; last = y[S - 1]
    hist = y[S[:, None] + np.arange(-L, 0)] - last[:, None]
    f = [hist.reshape(len(S), L // 4, 4).mean(2)]                     # hourly look-back
    z, _ = F.state_features(D.y, C, Dn, S, L)
    f.append(z[:, 2:])                                                 # FSF state summary (without const / last)
    if nk:
        f.append(C[S, Dn:])
    return np.nan_to_num(np.concatenate(f, 1)), last


def ridge(X, Y, alphas):
    mx, my = X.mean(0), Y.mean(0)
    Xs = (X - mx); sd = Xs.std(0) + 1e-9; Xs /= sd
    G = Xs.T @ Xs; b = Xs.T @ (Y - my)
    return {a: (np.linalg.solve(G + a * len(X) / 1000 * np.eye(len(G)), b) / sd, mx, my) for a in alphas}


def predict_ridge(sol, X):
    w, mx, my = sol
    return (X - mx) @ w + my


class LSFSF:
    def __init__(self, D, C, Dn, nk, L, M, al):
        self.D, self.C, self.Dn, self.nk, self.L, self.M, self.al = D, C, Dn, nk, L, M, al

    def fit(self, end, alphas):
        D = self.D
        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, D.train_starts(end, self.L, 4))
        S = D.train_starts(end, self.L, 2)
        S = S[np.isfinite(D.y[S[:, None] + np.arange(-self.L, H)]).all(1)]
        X, last = level_feats(D, self.C, self.Dn, self.nk, S, self.L)
        Y = D.y[S[:, None] + np.arange(H)].mean(1) - last
        self.sol = ridge(X, Y, alphas)
        return self

    def predict(self, S, a, lam=1.0):
        """lam: weight of the level head; (1 - lam) keeps FSF's own daily level (lam chosen on validation)"""
        S = np.asarray(S)
        P = np.concatenate([self.fsf.predict(self.D, self.C, S[i:i + 300], self.al) for i in range(0, len(S), 300)])
        lev_fsf = P.mean(1, keepdims=True)
        shape = P - lev_fsf
        X, last = level_feats(self.D, self.C, self.Dn, self.nk, S, self.L)
        lev_head = last[:, None] + predict_ridge(self.sol[a], X)[:, None]
        return lam * lev_head + (1 - lam) * lev_fsf + shape


def run(key):
    if key == "kula":                                   # 2 Dec: published study's data (standardised by the authors)
        from kula_fsf import KulaData
        D = KulaData(r"C:\Projects\ayush.s\prob1.csv")
    else:
        csv, target, vd = FB.DS[key]
        B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                                 cov_mode="past", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
        B.A.target = B.resolve_target(B.A.file, target)
        D = B.Data(B.A)
    D.y = D.y.astype(np.float64)
    nr = lambda e: float(np.sqrt(np.nanmean(e ** 2, 1)).mean())
    rows = []
    for sc in (1, 2, 3):
        t0 = time.time()
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C)
        if os.environ.get("LSFSF_DOY") and nk:            # 2 Dec: smooth day-of-year wave added to the calendar
            doy = D.df.index.dayofyear.to_numpy() / 365.25
            C = np.concatenate([C, np.stack([np.sin(2 * np.pi * doy), np.cos(2 * np.pi * doy)], 1)], 1)
            nk += 2
        Dn = C.shape[1] - nk
        (v0, M, al, _), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        Yv = D.y[D.val_idx[:, None] + np.arange(H)]
        m = LSFSF(D, C, Dn, nk, L, M, al).fit(D.first_val, ALPHAS)
        cand = [(nr(m.predict(D.val_idx, a, lam) - Yv), a, lam) for a in ALPHAS for lam in (0.0, 0.25, 0.5, 0.75, 1.0)]
        v, a, lam = min(cand)
        preds = []
        for k in range(0, len(D.test_idx), 14):
            blk = D.test_idx[k:k + 14]
            preds.append(LSFSF(D, C, Dn, nk, L, M, al).fit(int(blk[0]), [a]).predict(blk, a, lam))
        err = np.concatenate(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_lsfsf{'_doy' if os.environ.get('LSFSF_DOY') else ''}_{key}_S{sc}.npy"), err)
        rows.append(dict(dataset=key, scenario=sc, level_alpha=a, level_weight=lam, val_C=v * D.sd, val_fsf0_C=v0 * D.sd,
                         test_C=nr(err) * D.sd, seconds=time.time() - t0))
        print(f"{key} S{sc}: lam {lam} | LS-FSF test {nr(err) * D.sd:.4f} C (val {v * D.sd:.4f}, FSF-0 val {v0 * D.sd:.4f}) "
              f"{time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    keys = list(FB.DS) if sys.argv[1] == "all" else [sys.argv[1]]
    out = os.path.join(HERE, "fliess_exp", "ls_fsf_doy.csv" if os.environ.get("LSFSF_DOY") else "ls_fsf.csv")
    prev = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    for k in keys:
        rows = run(k)
        prev = pd.concat([prev[prev.dataset != k] if len(prev) else prev, pd.DataFrame(rows)])
        prev.round(5).to_csv(out, index=False)
