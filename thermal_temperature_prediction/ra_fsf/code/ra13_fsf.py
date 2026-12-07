"""RA13-FSF (v10 = v9 + raw 15-minute look-back of the last RAW steps (default 192 = 2 days) relative to the last reading, like a
  linear RevIN model (RLinear), added to the ridge inputs).
RA9-FSF (v9 = v8 + robustness switches for the data-amount / unknown-input study: env RA_MAXDAYS=N uses only the last N days
  of history for every fit; RA_DROP=1 hides all driver columns (target + calendar only); RA_SCEN=2 limits scenarios; RA_TAG names outputs).
RA8-FSF (v8 = v6 + initial-condition anchor: the gap between the last reading and the forecast's first step is faded out with a
  time constant tau (0, 0.5 ... 8 h) chosen on the same validation blocks; fixes the weak first hour).
RA6-FSF (v6 = v5 + on long data, near-ties (within 1.5%) go to the most strongly regularised setting).
RA5-FSF (v5 = v4 + validation blocks weighted by closeness to the test period, half-life = half the test length;
  weighted win share >= 55%).
RA4-FSF (v4 = v3 + validation blocks = 6 recent weekly blocks AND spread blocks with >= 60 training days; weak ridge
  (100) allowed only when < 120 training days).
RA3-FSF (v3 = v2 + robust selection: strong-shrinkage grid, no short recency half-lives, validation blocks spread over
  ~6 months, block-win rule, leak-free cross-fit; falls back to plain FSF-0 if nothing passes the gate).
RA2-FSF (v2 of RA-FSF, 3 Dec 2026): RA-FSF + cross-fitted shape residuals, finer look-back, separate ridge strengths,
  and a validation gate (extras are switched on only if they beat plain FSF-0 by >1% on 42 rolling days).
  Original RA-FSF description follows. RA-FSF: Relative-Adaptive Fliess-Signature Forecaster (3 Dec 2026). ONE model, past data only, closed form, CPU.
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
    python ra_fsf.py <ds|all|kula>  -> fliess_exp/ra8_fsf.csv, err_ra8fsf_<ds>_S<sc>.npy"""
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
TAG = os.environ.get('RA_TAG', '')
RAW = int(os.environ.get('RA_RAW', '192'))
MAXD = int(os.environ.get('RA_MAXDAYS', '0'))
DROP = bool(os.environ.get('RA_DROP'))
SCENS = tuple(int(x) for x in os.environ.get('RA_SCEN', '1,2,3').split(','))
ALPHAS = [1e3, 1e4, 1e5, 1e6]
LAMS = (0.0, 0.5, 1.0)
MUS = (0.0, 0.5, 1.0)
HALVES = (None, 180)
NBLK, BLEN = 6, 7
ALPHAS_L = [1e3, 1e4, 1e5, 1e6]
GATE = 0.01
SPACING, MINWIN = 28, 0.55


def rel_feats(D, C, Dn, nk, S, L):
    """all inputs relative to the recent level"""
    S = np.asarray(S); y = D.y; out = []
    for i0 in range(0, len(S), 4000):
        s = S[i0:i0 + 4000]; last = y[s - 1]
        hist = y[s[:, None] + np.arange(-L, 0)] - last[:, None]
        f = [np.nan_to_num(np.nanmean(hist.reshape(len(s), L // 4, 4), 2))]
        f.append(np.nan_to_num(hist[:, -min(RAW, L):]))                                  # raw 15-min look-back
        f.append(np.nan_to_num(np.nanmean(hist[:, -96:].reshape(len(s), 48, 2), 2)))      # last day, 30-min resolution
        for w in (4, 24, 96):
            f.append(np.nan_to_num(np.nanmean(hist[:, -w:], 1))[:, None])
        if Dn:
            cw = lambda k: C[s[:, None] + np.arange(-k, 0), :Dn].mean(1)
            c4, c24, c96 = cw(4), cw(24), cw(96)
            f += [c4 - c96, c24 - c96]
            blk = np.stack([C[s[:, None] + np.arange(-96 + 16 * j, -96 + 16 * (j + 1)), :Dn].mean(1) for j in range(6)], 1)
            f.append((blk - c96[:, None, :]).reshape(len(s), -1))                     # driver profile of the last day
        if nk:
            f.append(C[s, Dn:])
        out.append(np.concatenate(f, 1))
    return np.nan_to_num(np.concatenate(out))


POOL = None
ALLK = ("a2", "m100", "frontier", "dc1", "dc2", "kula")


def pool_feats(y, s):
    last = y[s - 1]; hist = y[s[:, None] + np.arange(-96, 0)] - last[:, None]
    f = [np.nanmean(hist.reshape(len(s), 24, 4), 2)] + [np.nanmean(hist[:, -w:], 1)[:, None] for w in (4, 24, 96)]
    return np.concatenate(f, 1), y[s[:, None] + np.arange(H)].mean(1) - last


def load_ds(key):
    if key == "kula":
        from kula_fsf import KulaData
        return KulaData(r"C:\Projects\ayush.s\prob1.csv")
    csv, target, vd = FB.DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="past", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    return B.Data(B.A)


def build_pool(key, D):
    """rows of the OTHER data sets whose next day ended before this data set's first test day (no future leakage)"""
    T0 = D.df.index[D.first_test]; PX, PY = [], []
    for k in ALLK:
        if k == key:
            continue
        Ds = load_ds(k); y = Ds.y.astype(np.float64); idx = Ds.df.index
        s = np.arange(96, len(y) - 96, 8); s = s[idx[s + 95] < T0]
        if len(s) < 50:
            continue
        s = s[np.isfinite(y[s[:, None] + np.arange(-96, 96)]).all(1)]
        if len(s):
            a, b = pool_feats(y, s); PX.append(a); PY.append(b)
    return (np.concatenate(PX), np.concatenate(PY)) if PX else None


class RA:
    def __init__(self, D, C, Dn, nk, L, M, al):
        self.D, self.C, self.Dn, self.nk, self.L, self.M, self.al = D, C, Dn, nk, L, M, al
        y = D.y
        S = np.arange(L, len(y) - H)
        ok = np.isfinite(y[S]) & np.isfinite(y[S + H - 1]) & D.valid[S]
        S = S[ok][::int(os.environ.get("RA_STRIDE", "2"))]
        S = S[np.isfinite(y[S[:, None] + np.arange(-L, H)]).all(1)]
        self.S = S
        self.X = rel_feats(D, C, Dn, nk, S, L)
        off = L // 4 + min(RAW, L) + 48
        self.zi = list(range(L // 4 - 24, L // 4)) + list(range(off, off + 3))
        self.mp = None
        if POOL is not None and len(POOL[0]) > 300:
            PX, PY = POOL; self.pmx = PX.mean(0); self.psd = PX.std(0) + 1e-9; Z = (PX - self.pmx) / self.psd
            self.pmy = PY.mean(); self.pcoef = np.linalg.solve(Z.T @ Z + 0.1 * len(Z) * np.eye(Z.shape[1]), Z.T @ (PY - self.pmy)); self.mp = True
        self.last = y[S - 1]
        self.Y = y[S[:, None] + np.arange(H)].mean(1) - self.last
        self.end = S + H                                     # first index NOT known when row is used
        tr = y[S[:, None] + np.arange(H)]
        self.Ysh = tr - tr.mean(1, keepdims=True)            # the day's zero-mean shape

    def fit_shape(self, end):
        D = self.D
        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, D.train_starts(end, self.L, 4))

    def set_resid(self, dmax, d0):
        """FSF shape error of every row known before midnight dmax, cross-fitted in time (2 folds) so the correction
        learns from out-of-sample errors"""
        m = np.where(self.end <= dmax)[0]
        m_old = m[self.end[m] <= d0]; m_new = m[self.end[m] > d0]          # rows known at the block start / rows inside the block
        self.Rsh = np.full_like(self.Ysh, np.nan)
        pred = lambda f, idx: np.concatenate([f.predict(self.D, self.C, self.S[idx[i:i + 600]], self.al) for i in range(0, len(idx), 600)])
        P = None
        m_all = m; m = m_old
        if len(m) >= 600:
            cut = np.median(self.S[m]); D = self.D
            ts = D.train_starts(d0, self.L, 4)
            mk = lambda st: F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, st)
            A, Bm = m[self.S[m] < cut], m[self.S[m] >= cut]
            fa, fb = ts[ts >= cut + H], ts[ts <= cut - H]
            if len(fa) > 100 and len(fb) > 100:
                P = np.zeros((len(m), H)); pos = {j: i for i, j in enumerate(m)}
                pa, pb = pred(mk(fa), A), pred(mk(fb), Bm)
                for idx, pp in ((A, pa), (Bm, pb)):
                    for k, j in enumerate(idx):
                        P[pos[j]] = pp[k]
        if P is None:
            P = pred(self.fsf, m)
        self.Rsh[m] = self.Ysh[m] - (P - P.mean(1, keepdims=True))
        if len(m_new):
            Pn = pred(self.fsf, m_new)                         # out of sample for the shape head fitted at the block start
            self.Rsh[m_new] = self.Ysh[m_new] - (Pn - Pn.mean(1, keepdims=True))

    def shape(self, S):
        S = np.asarray(S)
        P = np.concatenate([self.fsf.predict(self.D, self.C, S[i:i + 300], self.al) for i in range(0, len(S), 300)])
        lev = P.mean(1, keepdims=True)
        return P, lev

    def mpred(self, Z):
        return ((Z - self.pmx) / self.psd) @ self.pcoef + self.pmy

    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = ridge on top of the pooled prior (other data sets)"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y0 = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
        G = Xc.T @ (Xc * wt[:, None]); out = {}
        for pooled in (False, True):
            al = [a for a in alphas if (a < 0) == pooled]
            if not al:
                continue
            Y, oq = Y0, 0.0
            if pooled and self.mp is not None:
                Y = Y0.copy(); Y[:, 0] -= self.mpred(X[:, self.zi]); oq = np.zeros((len(Xq), 1 + H)); oq[:, 0] = self.mpred(Xq[:, self.zi])
            my = (wt[:, None] * Y).sum(0) / sw; b = Xc.T @ (wt[:, None] * (Y - my))
            for a in al:
                out[a] = ((Xq - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my + oq
        return out


def blocks_pred(ra, days, alphas, halves, refit_every, fit_at):
    """for each day: shape from the shape head (refit every `refit_every` days), level-hat for each (half, alpha)"""
    P, Lv, last = [], {(h, a): [] for h in halves for a in alphas}, []
    for k in range(0, len(days), refit_every):
        blk = days[k:k + refit_every]
        ra.fit_shape(int(blk[0]) if fit_at is None else fit_at)
        ra.set_resid(int(blk[-1]), int(blk[0]) if fit_at is None else int(fit_at))
        p, lev = ra.shape(blk); P.append((p, lev))
        Xq = rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L)
        for i, d in enumerate(blk):
            for h in halves:
                r = ra.level(int(d), h, alphas, Xq[i:i + 1])
                for a in alphas:
                    Lv[(h, a)].append(r[a][0])
    Pf = np.concatenate([p for p, _ in P]); lev = np.concatenate([l for _, l in P])
    return Pf, lev, {k: np.array(v) for k, v in Lv.items()}, ra.D.y[days - 1]


TAUS = (0, 0.5, 1, 2, 4, 8)


def anchor(f, last, tau):
    if not tau:
        return f
    return f + (last - f[:, 0])[:, None] * np.exp(-np.arange(H) * 0.25 / tau)[None, :]


def combine(P, lev, last, lhl, lhs, lam, mu):
    return lam * (last + lhl[:, 0])[:, None] + (1 - lam) * lev + (P - lev) + mu * lhs[:, 1:]


def run(key):
    global POOL
    D = load_ds(key)
    POOL = None if os.environ.get('RA_NOPOOL') else build_pool(key, D)
    print(key, 'pool rows:', 0 if POOL is None else len(POOL[0]), flush=True)
    D = load_ds(key)
    D.y = D.y.astype(np.float64)
    nr = lambda e: float(np.sqrt(np.nanmean(e ** 2, 1)).mean())
    rows = []
    if MAXD:
        _o = D.train_starts
        D.train_starts = lambda end, L, stride=1: (lambda r: r[r >= end - MAXD * 96])(_o(end, L, 1))[::stride]
    for sc in SCENS:
        t0 = time.time()
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        if DROP:
            C = C[:, Dn:]; Dn = 0
        (v0, M, al, _), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        ra = RA(D, C, Dn, nk, L, M, al)
        ft = D.first_test
        # rolling validation on 6 blocks of 7 days right before the test (needs >= 30 training days)
        cand = {}
        store = []
        nbl = 0
        rec = [b for b in (ft - 96 * BLEN * k for k in range(NBLK, 0, -1)) if len(D.train_starts(b, L, 4)) >= 30 * 24]
        spr = [b for b in (ft - 96 * SPACING * k for k in range(NBLK, 0, -1)) if len(D.train_starts(b, L, 4)) >= 60 * 24]
        b0s = sorted(set(rec) | set(spr))
        short = (min(ft / 96.0, MAXD) if MAXD else ft / 96.0) < 120
        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]
        for b0 in b0s:
            days = np.array([b0 + 96 * j for j in range(BLEN)])
            Pf, lev, Lv, last = blocks_pred(ra, days, al_grid, HALVES, BLEN, b0)
            Yb = D.y[days[:, None] + np.arange(H)]
            nbl += 1
            store.append((Pf, lev, last, Lv, Yb))
            for h in HALVES:
                for al_ in al_grid:
                    for as_ in al_grid:
                        for lam in LAMS:
                            for mu in MUS:
                                if mu == 0 and as_ != al_grid[0]:
                                    continue
                                if lam == 0 and al_ != al_grid[0]:
                                    continue
                                cand.setdefault((h, al_, as_, lam, mu), []).append(
                                    nr(combine(Pf, lev, last, Lv[(h, al_)], Lv[(h, as_)], lam, mu) - Yb))
        age = np.array([(ft - b) / 96.0 for b in b0s]); wb = 0.5 ** (age / max(len(D.test_idx) / 2.0, 7.0)); wb /= wb.sum()
        score = {c: float(np.dot(wb, v)) for c, v in cand.items()}
        BASE = (None, al_grid[0], al_grid[0], 0.0, 0.0)
        base_blk = np.array(cand[BASE])
        wins = {c: float(np.dot(wb, np.array(v) < base_blk)) for c, v in cand.items()}
        ok = {c: v * (1 + 0.004 * ((c[3] > 0) + (c[4] > 0))) for c, v in score.items() if wins[c] >= MINWIN}
        if os.environ.get('RA_DEBUG'):
            print('blocks', [int((ft-b)/96) for b in b0s], 'base', np.round(base_blk*D.sd,3))
            for c in sorted(score, key=score.get)[:4]: print('  ', c, round(score[c]*D.sd,4), 'wins', wins[c], np.round(np.array(cand[c])*D.sd,3))
        bc = BASE
        if ok:
            c0 = min(ok, key=ok.get)
            if ok[c0] <= score[BASE] * (1 - GATE):
                near = [c for c in ok if ok[c] <= ok[c0] * (1.003 if short else 1.015)]
                bc = max(near, key=lambda c: (c[1] + c[2], c[0] is None))      # most shrinkage among near-ties
        base = score[BASE]
        (h_, al_c, as_c, lam_c, mu_c) = bc
        st = {tau: float(np.dot(wb, [nr(anchor(combine(Pf_, lev_, last_, Lv_[(h_, al_c)], Lv_[(h_, as_c)], lam_c, mu_c), last_, tau) - Yb_)
                                     for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS}
        tau = min(st, key=st.get)
        if st[tau] > st[0] * 0.999:
            tau = 0
        (half, a_l, a_s, lam, mu) = bc
        v = score[bc]; v_lam0 = base; a = a_l
        # test: shape head refit every 14 days, level head every day
        Pf, lev, Lv, last = blocks_pred(ra, D.test_idx, sorted({a_l, a_s}), [half], 14, None)
        pred = anchor(combine(Pf, lev, last, Lv[(half, a_l)], Lv[(half, a_s)], lam, mu), last, tau)
        err = pred - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_ra13{TAG}fsf_{key}_S{sc}.npy"), err)
        rows.append(dict(dataset=key, scenario=sc, half_life=half, level_alpha=a_l, shape_alpha=a_s, level_weight=lam, shape_weight=mu, tau_h=tau, test_C_0_6h=float(np.sqrt(np.nanmean(err[:, :24] ** 2, 1)).mean()) * D.sd, val_blocks=nbl,
                         val_C=v * D.sd, val_fsf0_C=v_lam0 * D.sd, test_C=nr(err) * D.sd, seconds=time.time() - t0))
        print(f"{key} S{sc}: half {half} alpha {a_l:g}/{a_s:g} lam {lam} mu {mu} tau {tau} blocks {nbl} | RA-FSF test {nr(err) * D.sd:.4f} "
              f"(roll-val {v * D.sd:.4f} vs FSF-0 {v_lam0 * D.sd:.4f}) {time.time() - t0:.0f}s", flush=True)
    return rows


if __name__ == "__main__":
    import glob
    keys = list(FB.DS) + ["kula"] if sys.argv[1] == "all" else [sys.argv[1]]
    d = os.path.join(HERE, "fliess_exp")
    for k in keys:                                   # one file per dataset: parallel jobs can never overwrite each other
        pd.DataFrame(run(k)).round(5).to_csv(os.path.join(d, "ra13%s_fsf_%s.csv" % (TAG, k)), index=False)
        parts = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "ra13%s_fsf_*.csv" % TAG)))]
        tmp = os.path.join(d, "ra13%s_fsf.tmp" % TAG)
        pd.concat(parts, ignore_index=True).to_csv(tmp, index=False); os.replace(tmp, os.path.join(d, "ra13%s_fsf.csv" % TAG))
