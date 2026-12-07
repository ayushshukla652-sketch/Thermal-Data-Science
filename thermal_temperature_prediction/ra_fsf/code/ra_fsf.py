"""RA-FSF: Relative-Adaptive Fliess-Signature Forecaster (3 Dec 2026). ONE model, past data only, closed form, CPU.
Built to work on SHORT and LONG data sets alike (diagnosis: Kula has 40 training days and a +1.2 sd drift).
  shape head : FSF-0 (Chen-Fliess expansion, time path), daily mean removed         -> intra-day shape s(h)
  level head : ridge for the day's mean level change, using ONLY inputs relative to the recent level
               (hourly look-back minus last value, recent means minus last value, driver level minus its own
               4-day-ish average, calendar), so a drifting test period cannot push inputs out of the training range
  adaptive   : level head refitted EVERY test day (rows whose 24-h target ended before that midnight), rows weighted by
               recency 0.5**(age/half-life); ridge strength scaled with the data (alpha * n / 1000)
  selection  : alpha, half-life, level weight lam chosen on the LAST 42 DAYS before the test (6 rolling 7-day blocks,
               each block refitted at its own start) instead of 14 days; shape head refit every 14 test days
  shape fix  : the same ridge also predicts the shape head's own zero-mean error (96 outputs) from the same relative inputs
  forecast   : y(t0+h) = (1-lam) * FSF level + lam * (y[t0-1] + level_hat) + s(h) + mu * shape_fix(h)
    python ra_fsf.py <ds|all|kula>  -> fliess_exp/ra_fsf.csv, err_rafsf_<ds>_S<sc>.npy"""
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
ALPHAS = [1, 10, 100, 1e3, 1e4, 1e5]
LAMS = (0.0, 0.5, 1.0)
MUS = (0.0, 0.5, 1.0)
HALVES = (None, 30, 90)
NBLK, BLEN = 6, 7


def rel_feats(D, C, Dn, nk, S, L):
    """all inputs relative to the recent level"""
    S = np.asarray(S); y = D.y; out = []
    for i0 in range(0, len(S), 4000):
        s = S[i0:i0 + 4000]; last = y[s - 1]
        hist = y[s[:, None] + np.arange(-L, 0)] - last[:, None]
        f = [np.nan_to_num(np.nanmean(hist.reshape(len(s), L // 4, 4), 2))]
        for w in (4, 24, 96):
            f.append(np.nan_to_num(np.nanmean(hist[:, -w:], 1))[:, None])
        if Dn:
            cw = lambda k: C[s[:, None] + np.arange(-k, 0), :Dn].mean(1)
            c4, c24, c96 = cw(4), cw(24), cw(96)
            f += [c4 - c96, c24 - c96]
        if nk:
            f.append(C[s, Dn:])
        out.append(np.concatenate(f, 1))
    return np.nan_to_num(np.concatenate(out))


class RA:
    def __init__(self, D, C, Dn, nk, L, M, al):
        self.D, self.C, self.Dn, self.nk, self.L, self.M, self.al = D, C, Dn, nk, L, M, al
        y = D.y
        S = np.arange(L, len(y) - H)
        ok = np.isfinite(y[S]) & np.isfinite(y[S + H - 1]) & D.valid[S]
        S = S[ok][::2]
        S = S[np.isfinite(y[S[:, None] + np.arange(-L, H)]).all(1)]
        self.S = S
        self.X = rel_feats(D, C, Dn, nk, S, L)
        self.last = y[S - 1]
        self.Y = y[S[:, None] + np.arange(H)].mean(1) - self.last
        self.end = S + H                                     # first index NOT known when row is used
        tr = y[S[:, None] + np.arange(H)]
        self.Ysh = tr - tr.mean(1, keepdims=True)            # the day's zero-mean shape

    def fit_shape(self, end):
        D = self.D
        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, D.train_starts(end, self.L, 4))

    def set_resid(self, dmax):
        """in/out-of-sample FSF shape error of every row known before midnight dmax (target of the shape correction)"""
        m = np.where(self.end <= dmax)[0]
        P = np.concatenate([self.fsf.predict(self.D, self.C, self.S[m[i:i + 600]], self.al) for i in range(0, len(m), 600)])
        self.Rsh = np.full_like(self.Ysh, np.nan)
        self.Rsh[m] = self.Ysh[m] - (P - P.mean(1, keepdims=True))

    def shape(self, S):
        S = np.asarray(S)
        P = np.concatenate([self.fsf.predict(self.D, self.C, S[i:i + 300], self.al) for i in range(0, len(S), 300)])
        lev = P.mean(1, keepdims=True)
        return P, lev

    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; returns {alpha: level_hat for the query rows Xq}"""
        m = self.end <= d
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
        G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
        return {a: ((Xq - mx) / sd) @ (np.linalg.solve(G + a * sw / 1000 * np.eye(len(G)), b)) + my for a in alphas}


def blocks_pred(ra, days, alphas, halves, refit_every, fit_at):
    """for each day: shape from the shape head (refit every `refit_every` days), level-hat for each (half, alpha)"""
    P, Lv, last = [], {(h, a): [] for h in halves for a in alphas}, []
    for k in range(0, len(days), refit_every):
        blk = days[k:k + refit_every]
        ra.fit_shape(int(blk[0]) if fit_at is None else fit_at)
        ra.set_resid(int(blk[-1]))
        p, lev = ra.shape(blk); P.append((p, lev))
        Xq = rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L)
        for i, d in enumerate(blk):
            for h in halves:
                r = ra.level(int(d), h, alphas, Xq[i:i + 1])
                for a in alphas:
                    Lv[(h, a)].append(r[a][0])
    Pf = np.concatenate([p for p, _ in P]); lev = np.concatenate([l for _, l in P])
    return Pf, lev, {k: np.array(v) for k, v in Lv.items()}, ra.D.y[days - 1]


def combine(P, lev, last, lh, lam, mu):
    return lam * (last + lh[:, 0])[:, None] + (1 - lam) * lev + (P - lev) + mu * lh[:, 1:]


def run(key):
    if key == "kula":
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
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        (v0, M, al, _), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        ra = RA(D, C, Dn, nk, L, M, al)
        ft = D.first_test
        # rolling validation on 6 blocks of 7 days right before the test (needs >= 30 training days)
        cand = {}
        nbl = 0
        for k in range(NBLK, 0, -1):
            b0 = ft - 96 * BLEN * k
            if len(D.train_starts(b0, L, 4)) < 30 * 24:
                continue
            days = D.val_idx[:0]
            days = np.array([b0 + 96 * j for j in range(BLEN)])
            Pf, lev, Lv, last = blocks_pred(ra, days, ALPHAS, HALVES, BLEN, b0)
            Yb = D.y[days[:, None] + np.arange(H)]
            nbl += 1
            for (h, a), lh in Lv.items():
                for lam in LAMS:
                    for mu in MUS:
                        cand.setdefault((h, a, lam, mu), []).append(nr(combine(Pf, lev, last, lh, lam, mu) - Yb))
        score = {c: np.mean(v) for c, v in cand.items()}
        (half, a, lam, mu) = min(score, key=score.get)
        v = score[(half, a, lam, mu)]; v_lam0 = score[(None, ALPHAS[0], 0.0, 0.0)]
        # test: shape head refit every 14 days, level head every day
        Pf, lev, Lv, last = blocks_pred(ra, D.test_idx, [a], [half], 14, None)
        pred = combine(Pf, lev, last, Lv[(half, a)], lam, mu)
        err = pred - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_rafsf_{key}_S{sc}.npy"), err)
        rows.append(dict(dataset=key, scenario=sc, half_life=half, level_alpha=a, level_weight=lam, shape_weight=mu, val_blocks=nbl,
                         val_C=v * D.sd, val_fsf0_C=v_lam0 * D.sd, test_C=nr(err) * D.sd, seconds=time.time() - t0))
        print(f"{key} S{sc}: half {half} alpha {a:g} lam {lam} mu {mu} blocks {nbl} | RA-FSF test {nr(err) * D.sd:.4f} "
              f"(roll-val {v * D.sd:.4f} vs FSF-0 {v_lam0 * D.sd:.4f}) {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    import glob
    keys = list(FB.DS) + ["kula"] if sys.argv[1] == "all" else [sys.argv[1]]
    d = os.path.join(HERE, "fliess_exp")
    for k in keys:                                   # one file per dataset: parallel jobs can never overwrite each other
        pd.DataFrame(run(k)).round(5).to_csv(os.path.join(d, "%s_%s.csv" % ("ra_fsf", k)), index=False)
        parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "ra_fsf_*.csv")))]
        tmp = os.path.join(d, "ra_fsf.tmp")
        pd.concat(parts, ignore_index=True).to_csv(tmp, index=False); os.replace(tmp, os.path.join(d, "ra_fsf.csv"))
