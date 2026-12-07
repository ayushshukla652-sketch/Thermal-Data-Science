"""FSF-Cell (2 Dec 2026): ONE forecaster that absorbs the mechanisms of our best methods into its own architecture
(not an ensemble - no other model is run). Past data only, closed form, CPU.
  shape head  : FSF Chen-Fliess expansion (FSF-0 design), made zero-mean over the day           [from FSF]
  level head  : one weighted ridge on a "Cell" feature vector:
     - hourly look-back of the target relative to the last value                                 [from PPR]
     - FSF state summary + calendar at issue                                                      [from FSF]
     - analog level: kernel-weighted mean of the next-day level change of the k most similar past
       days (24-h shape key), library restricted to days fully in the past                         [from SigMem/KAF]
     - observer: yesterday's level error of the shape head's own FSF forecast                     [from FSF-Obs]
     - hinge features max(0, x - q) of the key level inputs at their 25/50/75% quantiles          [tree-like]
     - recency weights 0.5 ** (age / half-life) on training days                                 [from online weighting]
  forecast    : y(t0+h) = y(t0-1) + lam * level_head + (1 - lam) * FSF level + shape(h)          [from LSA / LS-FSF]
Validation days only choose: FSF depth/alpha, level alpha, lam, half-life. Test scored once; refit every 14 days.
    python cell_fsf.py <ds|all>  -> fliess_exp/cell_fsf.csv, err_cell_<ds>_S<sc>.npy"""
import os, sys, time, argparse
os.environ.setdefault("FSF_CORES", "12-15")
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F
import fsf_bench as FB
from ls_fsf import level_feats
B = F.B
H = 96
ALPHAS = [1, 10, 100, 1e3, 1e4, 1e5]
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)
HALF = (None, 60, 180)                         # recency half-life in days (None = no weighting)
K_AN = 16


def key24(y, S):
    S = np.asarray(S)
    w = y[S[:, None] + np.arange(-96, 0)] - y[S - 1][:, None]
    return np.nan_to_num(w.reshape(len(S), 24, 4).mean(2))


class Cell:
    def __init__(self, D, C, Dn, nk, L, M, al):
        self.D, self.C, self.Dn, self.nk, self.L, self.M, self.al = D, C, Dn, nk, L, M, al

    def fsf_pred(self, S):
        S = np.asarray(S)
        return np.concatenate([self.fsf.predict(self.D, self.C, S[i:i + 300], self.al) for i in range(0, len(S), 300)])

    def analog(self, S):
        """kernel-weighted next-day level change of the K most similar library days that ended before S-1"""
        y = self.D.y
        q = key24(y, S)
        out = np.zeros(len(S))
        for i0 in range(0, len(S), 2000):
            s = np.asarray(S[i0:i0 + 2000]); qq = q[i0:i0 + 2000]
            d = ((qq[:, None, :] - self.lib_key[None]) ** 2).mean(2)
            d[self.lib_S[None, :] + H > s[:, None] - 1] = np.inf          # library day must be fully in the past
            k = min(K_AN, d.shape[1])
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            dk = np.take_along_axis(d, idx, 1)
            ok = np.isfinite(dk)
            sc = np.nanmedian(np.where(ok, dk, np.nan), 1, keepdims=True) + 1e-9
            w = np.where(ok, np.exp(-dk / sc), 0.0)
            ws = w.sum(1)
            val = (w * self.lib_lev[idx]).sum(1) / np.where(ws > 0, ws, 1)
            out[i0:i0 + 2000] = np.where(ws > 0, val, 0.0)
        return out

    def feats(self, S, P, Pprev):
        S = np.asarray(S)
        X, last = level_feats(self.D, self.C, self.Dn, self.nk, S, self.L)
        an = self.analog(S)
        obs = Pprev.mean(1) - np.nanmean(self.D.y[S[:, None] + np.arange(-96, 0)], 1)     # yesterday's level error
        core = np.stack([an, obs, P.mean(1) - last, X[:, -1] if X.shape[1] else an], 1)
        if not hasattr(self, "q"):
            self.q = np.nanpercentile(core, [25, 50, 75], axis=0)
        hinge = np.concatenate([np.maximum(0, core - self.q[j]) for j in range(3)], 1)
        return np.nan_to_num(np.concatenate([X, core, hinge], 1)), last

    def fit(self, end, alphas, half):
        D = self.D
        S4 = D.train_starts(end, self.L, 4)
        S4 = S4[S4 >= 96 + self.L]
        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, S4)
        lib = S4[::4]
        lib = lib[np.isfinite(D.y[lib[:, None] + np.arange(-96, H)]).all(1)]
        self.lib_S, self.lib_key = lib, key24(D.y, lib)
        self.lib_lev = D.y[lib[:, None] + np.arange(H)].mean(1) - D.y[lib - 1]
        S = S4[::1]
        S = S[np.isfinite(D.y[S[:, None] + np.arange(-self.L - 96, H)]).all(1)]
        P, Pp = self.fsf_pred(S), self.fsf_pred(S - 96)
        X, last = self.feats(S, P, Pp)
        Y = D.y[S[:, None] + np.arange(H)].mean(1) - last
        age = (S.max() - S) / 96.0
        wt = np.ones(len(S)) if half is None else 0.5 ** (age / half)
        mx = (wt[:, None] * X).sum(0) / wt.sum(); my = (wt * Y).sum() / wt.sum()
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / wt.sum()) + 1e-9; Xc /= sd
        G = (Xc * wt[:, None]).T @ Xc; bvec = (Xc * wt[:, None]).T @ (Y - my)
        self.sol = {a: (np.linalg.solve(G + a * wt.sum() / 1000 * np.eye(len(G)), bvec) / sd, mx, my) for a in alphas}
        return self

    def predict(self, S, a, lam):
        S = np.asarray(S)
        P, Pp = self.fsf_pred(S), self.fsf_pred(S - 96)
        X, last = self.feats(S, P, Pp)
        w, mx, my = self.sol[a]
        lev_head = last[:, None] + ((X - mx) @ w + my)[:, None]
        lev_fsf = P.mean(1, keepdims=True)
        return lam * lev_head + (1 - lam) * lev_fsf + (P - lev_fsf)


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
        Dn = C.shape[1] - nk
        (v0, M, al, _), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        Yv = D.y[D.val_idx[:, None] + np.arange(H)]
        best = None
        for half in HALF:
            m = Cell(D, C, Dn, nk, L, M, al).fit(D.first_val, ALPHAS, half)
            for a in ALPHAS:
                for lam in LAMS:
                    v = nr(m.predict(D.val_idx, a, lam) - Yv)
                    if best is None or v < best[0]:
                        best = (v, half, a, lam)
        v, half, a, lam = best
        preds = []
        for k in range(0, len(D.test_idx), 14):
            blk = D.test_idx[k:k + 14]
            preds.append(Cell(D, C, Dn, nk, L, M, al).fit(int(blk[0]), [a], half).predict(blk, a, lam))
        err = np.concatenate(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_cell_{key}_S{sc}.npy"), err)
        rows.append(dict(dataset=key, scenario=sc, half_life=half, level_alpha=a, lam=lam, val_C=v * D.sd,
                         val_fsf0_C=v0 * D.sd, test_C=nr(err) * D.sd, seconds=time.time() - t0))
        print(f"{key} S{sc}: half {half} alpha {a:g} lam {lam} | FSF-Cell test {nr(err) * D.sd:.4f} C "
              f"(val {v * D.sd:.4f}, FSF-0 val {v0 * D.sd:.4f}) {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    keys = list(FB.DS) if sys.argv[1] == "all" else [sys.argv[1]]
    out = os.path.join(HERE, "fliess_exp", "cell_fsf.csv")
    prev = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    for k in keys:
        rows = run(k)
        prev = pd.concat([prev[prev.dataset != k] if len(prev) else prev, pd.DataFrame(rows)])
        prev.round(5).to_csv(out, index=False)
