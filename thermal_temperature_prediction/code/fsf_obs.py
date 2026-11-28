"""FSF-Obs: physics backbone + learned error observer (28 Nov 2026). Past data only [R]. CPU only.

Idea. FSF-0 (closed-form Chen-Fliess / signature model, time path only) gives a physically structured 24-h
trajectory. In control theory a model is kept on track by an OBSERVER: it feeds back the model's recent output
error. Here the observer is learned: a gradient-boosted tree model predicts FSF-0's error at each horizon from
  - FSF-0's own forecast and the thermal-state summary at the forecast origin,
  - FSF-0's error yesterday at the same time of day (error feedback; only when the lookback L allows it),
  - the target and drivers yesterday (and a week ago when L allows it) at the same time of day,
  - horizon, time of day, calendar at issue time.
Final forecast = FSF-0 + shrink * observer. Trees capture nonlinear regime effects the linear physics model
cannot; the physics model gives the trees a well-shaped baseline to correct (complementary errors: FSF-0 leads
on M100/DC1/DC2, trees lead on Frontier/A2 S2).

Protocol (same as fsf_bench / benchmark_all): data, splits, scenarios and scaling from benchmark_all.Data;
settings chosen on validation days only (FSF depth/alpha, observer grid + early stopping, shrink);
test scored once; both parts refitted every 14 test days; metric = mean of daily RMSEs.
Every input uses data before the forecast origin and inside the scenario lookback L only.

  python fsf_obs.py <a2|m100|frontier|dc1|dc2> [--cores 12-15]
Writes fliess_exp/fsf_obs_<ds>.csv, fliess_exp/err_fsfobs_<ds>_S<sc>.npy,
       bench_fsfobs_<ds>_past/cache/S<sc>_FSF-Obs.pkl (benchmark cache format)."""
import os, sys, time, pickle, argparse
ap = argparse.ArgumentParser()
ap.add_argument("ds"); ap.add_argument("--cores", default="20-23")
ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--mode", default="resid", choices=["resid", "feat"],
                help="resid: trees predict FSF-0's error (observer); feat: trees predict y - last with FSF-0 as an input")
a = ap.parse_args()
os.environ["FSF_CORES"] = a.cores
import numpy as np, pandas as pd
import lightgbm as lgb
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F
import fsf_bench as FB
B = F.B
H = 96
NTH = 4
NAME = "FSF-Obs" if a.mode == "resid" else "FSF-GB"
GRID = [dict(num_leaves=15, min_child_samples=200, learning_rate=0.05, feature_fraction=0.8),
        dict(num_leaves=63, min_child_samples=200, learning_rate=0.05, feature_fraction=0.8),
        dict(num_leaves=31, min_child_samples=1000, learning_rate=0.03, feature_fraction=0.6)]
SHRINK = [0.0, 0.25, 0.5, 0.75, 1.0]


def log(m):
    print(time.strftime("[%d %b %H:%M:%S] ") + m, flush=True)


def fsf_pred(m, D, C, S, al):
    out = []
    for i in range(0, len(S), 400):
        out.append(m.predict(D, C, np.asarray(S[i:i + 400]), al))
    return np.concatenate(out)


def features(D, C, Dn, nk, S, L, P, Pprev):
    """long table (origin x horizon). P: FSF-0 forecast from S; Pprev: FSF-0 forecast from S-96 (or None)"""
    S = np.asarray(S); n = len(S)
    y = D.y
    hh = np.arange(H)
    idx = S[:, None] + hh                                     # target steps (never read)
    last = y[S - 1]
    f = {"h": np.broadcast_to(hh, (n, H)),
         "tod_s": np.sin(2 * np.pi * (idx % 96) / 96), "tod_c": np.cos(2 * np.pi * (idx % 96) / 96),
         "fsf": P - last[:, None], "last": np.broadcast_to(last[:, None], (n, H)),
         "y_1d": y[idx - 96] - last[:, None]}                 # idx-96 <= S-1: inside every lookback (L >= 96)
    for w in (4, 24, 96):
        f[f"m{w}"] = np.broadcast_to((y[S[:, None] + np.arange(-w, 0)].mean(1) - last)[:, None], (n, H))
    if L >= 672:
        f["y_1w"] = y[idx - 672] - last[:, None]
        f["m672"] = np.broadcast_to((y[S[:, None] + np.arange(-672, 0)].mean(1) - last)[:, None], (n, H))
    for j in range(Dn):
        f[f"u{j}_1d"] = C[idx - 96, j]
        f[f"u{j}_m4"] = np.broadcast_to(C[S[:, None] + np.arange(-4, 0), j].mean(1)[:, None], (n, H))
    for j in range(nk):
        f[f"cal{j}"] = np.broadcast_to(C[S, Dn + j][:, None], (n, H))
    if Pprev is not None:                                     # error feedback: yesterday's FSF-0 error, same time of day
        e = y[idx - 96] - Pprev
        f["e_1d"] = e
        f["e_1d_mean"] = np.broadcast_to(e.mean(1)[:, None], (n, H))
        f["e_1d_tail"] = np.broadcast_to(e[:, -8:].mean(1)[:, None], (n, H))
    X = np.stack([np.asarray(v, np.float32).reshape(-1) for v in f.values()], 1)
    return X, list(f)


class Hybrid:
    def __init__(self, D, C, Dn, nk, L, M, al, fb):
        self.D, self.C, self.Dn, self.nk, self.L, self.M, self.al, self.fb = D, C, Dn, nk, L, M, al, fb

    def fsf_fit(self, end):
        S = self.D.train_starts(end, self.L, 4)
        if self.fb:
            S = S[S >= 96 + max(self.L, H)]                   # yesterday's origin must itself be valid
        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path")
        self.fsf.fit(self.D, self.C, S)
        return S

    def table(self, S):
        P = fsf_pred(self.fsf, self.D, self.C, S, self.al)
        Pp = fsf_pred(self.fsf, self.D, self.C, np.asarray(S) - 96, self.al) if self.fb else None
        X, names = features(self.D, self.C, self.Dn, self.nk, S, self.L, P, Pp)
        return X, P, names

    def fit(self, end, hp, n_trees, Sval=None):
        S = self.fsf_fit(end)
        S = S[::2]                                            # residual learner: every 8th step (memory)
        X, P, self.names = self.table(S)
        R = (self.D.y[np.asarray(S)[:, None] + np.arange(H)] - self.base(S, P)).reshape(-1)
        prm = dict(objective="l2", n_jobs=NTH, verbose=-1, seed=0, bagging_fraction=0.8, bagging_freq=1, **hp)
        dtr = lgb.Dataset(X, R, free_raw_data=True)
        if Sval is not None:                                  # validation: early stopping picks the tree count
            Xv, Pv, _ = self.table(Sval)
            Rv = (self.D.y[np.asarray(Sval)[:, None] + np.arange(H)] - self.base(Sval, Pv)).reshape(-1)
            self.gbm = lgb.train(prm, dtr, n_trees, valid_sets=[lgb.Dataset(Xv, Rv)],
                                 callbacks=[lgb.early_stopping(50, verbose=False)])
            self.best_iter = self.gbm.best_iteration or n_trees
        else:
            self.gbm = lgb.train(prm, dtr, n_trees)
            self.best_iter = n_trees
        return self

    def base(self, S, P):
        """what the trees add to: FSF-0 (resid) or the last observed value (feat)"""
        return P if a.mode == "resid" else np.broadcast_to(self.D.y[np.asarray(S) - 1][:, None], P.shape)

    def predict(self, S):
        X, P, _ = self.table(S)
        corr = self.gbm.predict(X, num_iteration=self.best_iter).reshape(len(S), H)
        if a.mode == "feat":                                  # express as a correction of FSF-0, so shrink 0 = FSF-0
            corr = self.base(S, P) + corr - P
        return P, corr


def main():
    key = a.ds
    csv, target, vd = FB.DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="past", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A)
    out_bench = os.path.join(HERE, (f"bench_fsfobs_{key}_past" if a.mode == "resid" else f"bench_fsfgb_{key}_past"), "cache")
    os.makedirs(out_bench, exist_ok=True)
    res_csv = os.path.join(HERE, "fliess_exp", (f"fsf_obs_{key}.csv" if a.mode == "resid" else f"fsf_gb_{key}.csv"))
    rows = pd.read_csv(res_csv).to_dict("records") if os.path.exists(res_csv) else []
    done = {r["scenario"] for r in rows}
    for sc in a.scenarios:
        if sc in done:
            log(f"{key} S{sc}: done already - skipped"); continue
        t0 = time.time()
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C)
        Dn = C.shape[1] - nk
        fb = L >= 192                                         # error feedback needs y back to S-192: only if L allows
        # 1) FSF-0 backbone, chosen on validation (same as the published FSF-0 numbers)
        (v0, M, al, npar), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        log(f"{key} S{sc}: FSF-0 depth {M} alpha {al:g} val {v0 * D.sd:.4f} C | feedback {fb}")
        # 2) observer settings + shrink on validation
        Yv = D.y[D.val_idx[:, None] + np.arange(H)]
        best = None
        for g, hp in enumerate(GRID):
            m = Hybrid(D, C, Dn, nk, L, M, al, fb).fit(D.first_val, hp, 3000, Sval=D.val_idx)
            P, corr = m.predict(D.val_idx)
            for s in SHRINK:
                v = F.nrmse(P + s * corr - Yv)
                log(f"   grid {g} trees {m.best_iter} shrink {s}: val {v * D.sd:.4f} C")
                if best is None or v < best[0]:
                    best = (v, g, s, m.best_iter)
        v, g, s, ntree = best
        log(f"{key} S{sc}: chosen grid {g} trees {ntree} shrink {s} | val {v * D.sd:.4f} C (FSF-0 {v0 * D.sd:.4f})")
        # 3) test once; refit FSF-0 + observer every 14 test days
        tsec = time.time()
        preds, base, m = [], [], None
        for k in range(0, len(D.test_idx), 14):
            block = D.test_idx[k:k + 14]
            m = Hybrid(D, C, Dn, nk, L, M, al, fb).fit(int(block[0]), GRID[g], max(ntree, 1))
            P, corr = m.predict(block)
            preds.append(P + s * corr); base.append(P)
        Yt = D.y[D.test_idx[:, None] + np.arange(H)]
        err = np.concatenate(preds) - Yt
        err0 = np.concatenate(base) - Yt
        rm, rm0 = F.nrmse(err), F.nrmse(err0)
        fit_s = time.time() - tsec
        np.save(os.path.join(HERE, "fliess_exp", (f"err_fsfobs_{key}_S{sc}.npy" if a.mode == "resid" else f"err_fsfgb_{key}_S{sc}.npy")), err)
        log(f"{key} S{sc}: TEST {NAME} {rm * D.sd:.4f} C | FSF-0 (same refits) {rm0 * D.sd:.4f} C | {fit_s:.0f}s")
        rows.append(dict(dataset=key, scenario=sc, L=L, feedback=fb, fsf_depth=M, fsf_alpha=al, grid=g, trees=ntree,
                         shrink=s, val_C=v * D.sd, val_fsf0_C=v0 * D.sd, test_C=rm * D.sd, test_fsf0_C=rm0 * D.sd,
                         wall_s=time.time() - t0, test_s=fit_s))
        pd.DataFrame(rows).round(5).to_csv(res_csv, index=False)
        res = dict(scenario=sc, model=NAME, family="ours",
                   seeds={0: dict(err=err, val=v, params=None, fit_s=fit_s, pred_ms=1000 * fit_s / len(D.test_idx),
                                  refits=(len(D.test_idx) + 13) // 14)},
                   trials=pd.DataFrame(), importance={}, tune_s=time.time() - t0 - fit_s,
                   best_hp=dict(depth=M, alpha=al, grid=g, trees=ntree, shrink=s), val=v, tuned=True,
                   deterministic=True, wall_s=time.time() - t0)
        with open(os.path.join(out_bench, f"S{sc}_{NAME}.pkl"), "wb") as fh:
            pickle.dump(res, fh)
    log(f"done {key}")


if __name__ == "__main__":
    main()
