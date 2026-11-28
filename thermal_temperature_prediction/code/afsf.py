"""Adaptive FSF (A-FSF), 21 Nov night: FSF updated EVERY DAY with exponential forgetting.
Why: FSF is fitted in closed form from normal equations, so it can be updated daily at almost no cost (deep networks
and tree ensembles cannot). The whole-year test shows error peaks in early summer, when conditions drift away from the
training period; a forgetting factor lambda lets the weights follow the drift. lambda = 1 is plain daily refitting.
Protocol
  * depth M and ridge alpha: FSF's tuned values from the standard benchmark (bench_fsf_<ds>/cache)
  * lambda: chosen on the VALIDATION days of the standard split only (grid below)
  * standard split: test days scored once with the chosen lambda; compare with FSF (refit every 14 days)
  * whole-year walk-forward (same days and causal scaling as wholeyear.py): the chosen lambda; cached in wholeyear
    format as model "A-FSF", so wholeyear_report.py picks it up
  * at each forecast origin d only windows whose 96-step target ended before d are used (no look-ahead)
    paperrep python afsf.py <a2|m100>   ->  fliess_exp/afsf_<ds>.csv, wholeyear_<ds>_future/cache/S<sc>_A-FSF.pkl"""
import os, sys, time, pickle, argparse
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np, pandas as pd
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import fliess_forecaster as F
psutil.Process().cpu_affinity(list(range(psutil.cpu_count())))
B = F.B
H = 96
LAMBDAS = [1.0, 0.999, 0.997, 0.995, 0.99, 0.98, 0.97, 0.95]
DS = {"m100": ("m100_racks_15min.csv", "T_inlet", 14), "a2": ("a2_outlet_15min.csv", "T_outlet", 60)}


def log(m):
    print(time.strftime("[%H:%M:%S] ") + m, flush=True)


class NormalEq:
    """exponentially weighted sufficient statistics of a ridge regression (decay applied once per day)"""
    def __init__(s, p):
        s.w, s.sx, s.sy, s.sxx, s.sxy = 0.0, np.zeros(p), 0.0, np.zeros((p, p)), np.zeros(p)

    def decay(s, lam):
        s.w *= lam; s.sx *= lam; s.sy *= lam; s.sxx *= lam; s.sxy *= lam

    def add(s, X, y):
        s.w += len(y); s.sx += X.sum(0); s.sy += y.sum(); s.sxx += X.T @ X; s.sxy += X.T @ y

    def solve(s, alpha):
        mx, my = s.sx / s.w, s.sy / s.w
        Gc = s.sxx / s.w - np.outer(mx, mx); cy = s.sxy / s.w - mx * my
        dg = np.diag(Gc); keep = dg > 1e-10; sd = np.sqrt(np.clip(dg, 1e-12, None))
        Gs = Gc[np.ix_(keep, keep)] / np.outer(sd[keep], sd[keep])
        th = np.linalg.solve(Gs + alpha * np.eye(keep.sum()), cy[keep] / sd[keep])
        w = np.zeros(len(mx)); w[keep] = th / sd[keep]
        return w, my - mx @ w


def rows_of(D, C, Dn, nk, S, L, M, lag):
    X, last = F.design(D, C, Dn, nk, S, L, M, lag, "full")
    Y = D.y[np.asarray(S)[:, None] + np.arange(H)] - last[:, None]
    return X.reshape(-1, X.shape[2]), Y.reshape(-1).astype(np.float64)


def walk(D, C, Dn, nk, L, M, alpha, lag, starts, lams, stride=4):
    """forecast every origin in `starts` (chronological) for each lambda; daily update with only completed windows"""
    first = int(starts[0])
    S0 = D.train_starts(first, L, stride)                       # windows whose target ends before the first origin
    day_of = lambda s: (np.asarray(s) - first) // H             # negative for training windows
    eqs = {}
    for i in range(0, len(S0), 250):                             # chunks: all rows at once would need GBs
        Sc = S0[i:i + 250]
        Xa, ya = rows_of(D, C, Dn, nk, Sc, L, M, lag)
        age = np.repeat(-day_of(Sc), H).astype(float)            # age in days at the first origin (>= 1)
        for lam in lams:
            e = eqs.setdefault(lam, NormalEq(Xa.shape[1]))
            wgt = lam ** age
            Xw = Xa * wgt[:, None]
            e.w += wgt.sum(); e.sx += Xw.sum(0); e.sy += (ya * wgt).sum()
            e.sxx += Xw.T @ Xa; e.sxy += Xw.T @ ya
    done_until = int(S0[-1]) if len(S0) else 0                  # last window start already included
    allS = D.train_starts(int(starts[-1]) + H, L, stride)
    preds = {lam: [] for lam in lams}
    prev = first
    for s in starts:
        s = int(s)
        new = allS[(allS > done_until) & (allS + H <= s)]       # windows completed since the last origin
        if len(new):
            Xn, yn = rows_of(D, C, Dn, nk, new, L, M, lag)
        ndays = max(1, round((s - prev) / H)) if s != first else 0
        for lam in lams:
            if ndays:
                eqs[lam].decay(lam ** ndays)
            if len(new):
                eqs[lam].add(Xn, yn)
        if len(new):
            done_until = int(new[-1])
        prev = s
        Xs, last = F.design(D, C, Dn, nk, [s], L, M, lag, "full")
        for lam in lams:
            w, b = eqs[lam].solve(alpha)
            preds[lam].append(Xs[0] @ w + b + last[0])
    truth = D.y[np.asarray(starts)[:, None] + np.arange(H)]
    return {lam: np.array(p) - truth for lam, p in preds.items()}


def main():
    key = sys.argv[1]
    csv, target, vd = DS[key]
    rows = []
    # ---------------- standard split: choose lambda on validation, score the test days once
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="future", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A)
    chosen = {}
    for sc in (1, 2, 3):
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        with open(os.path.join(HERE, f"bench_fsf_{key}", "cache", f"S{sc}_FSF.pkl"), "rb") as f:
            hp = pickle.load(f)["best_hp"]
        M, alpha = int(hp["depth"]), float(hp["alpha"])
        t0 = time.time()
        ev = walk(D, C, Dn, nk, L, M, alpha, 0, D.val_idx, LAMBDAS)
        vals = {lam: F.nrmse(e) * D.sd for lam, e in ev.items()}
        lam = min(vals, key=vals.get)
        chosen[sc] = (M, alpha, lam)
        et = walk(D, C, Dn, nk, L, M, alpha, 0, D.test_idx, [lam])[lam]
        test = F.nrmse(et) * D.sd
        np.save(os.path.join(HERE, "fliess_exp", f"err_afsf_{key}_S{sc}.npy"), et)
        rows.append(dict(dataset=key, split="standard", scenario=sc, depth=M, alpha=alpha, lam=lam,
                         val_C=vals[lam], val_lam1_C=vals[1.0], test_C=test, secs=time.time() - t0))
        log(f"{key} standard S{sc}: lambda {lam} (val {vals[lam]:.3f} C; lambda=1 {vals[1.0]:.3f}) | TEST {test:.3f} C "
            f"({time.time() - t0:.0f} s)")
        pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"afsf_{key}.csv"), index=False)
    # ---------------- whole-year walk-forward with the chosen lambda (same days / scaling as wholeyear.py)
    sys.argv = ["wholeyear.py", "lane=cpu", "threads=1"]
    import wholeyear as W
    cfg, out, Dw, ov = W.setup(key, "future")
    for sc in (1, 2, 3):
        M, alpha, lam = chosen[sc]
        L, ext, C, nk = Dw.scenario(sc)
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        t0 = time.time()
        e = walk(Dw, C, Dn, nk, L, M, alpha, 0, Dw.test_idx, [lam])[lam]
        r = dict(err=e.astype(np.float32), params=0, fit_s=time.time() - t0, hp=dict(depth=M, alpha=alpha, lam=lam),
                 model="A-FSF", scenario=sc, mode="future", dataset=key, days=[d.date().isoformat() for d in Dw.test_days],
                 sd=Dw.sd, mu=Dw.mu, orig_val=[str(ov[0].date()), str(ov[1].date())], refit_days=1,
                 wall_s=time.time() - t0)
        p = os.path.join(out, "cache", f"S{sc}_A-FSF.pkl")
        with open(p + ".tmp", "wb") as f:
            pickle.dump(r, f)
        os.replace(p + ".tmp", p)
        rm = F.nrmse(e) * Dw.sd
        rows.append(dict(dataset=key, split="whole-year", scenario=sc, depth=M, alpha=alpha, lam=lam, test_C=rm,
                         secs=time.time() - t0))
        log(f"{key} whole-year S{sc}: A-FSF lambda {lam} -> {rm:.3f} C over {len(Dw.test_days)} days "
            f"({time.time() - t0:.0f} s)")
        pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"afsf_{key}.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
