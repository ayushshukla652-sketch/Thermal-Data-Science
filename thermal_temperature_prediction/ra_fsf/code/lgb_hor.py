"""LightGBM retrained at a longer horizon (RA_HOR steps: 192 = 48 h, 672 = 7 d) with the SAME tuned settings as the 24-h run
(seed 0, hourly outputs interpolated to 15 min, refit every 14 test days). usage: python lgb_hor.py <ds> ; env RA_HOR"""
import os, sys, time, glob, pickle, argparse
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fliess_forecaster as F, fsf_bench as FB
B = F.B
H = int(os.environ.get('RA_HOR', '192')); FB.H = H; B.H = H
SD = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534}
import lightgbm as lgb

def tabf(y, C, nk, S, L, lag):
    S = np.asarray(S); n = len(S); nh = H // 4
    hist = y[S[:, None] + np.arange(-L, 0)]; level = hist[:, -96:].mean(1); rel = hist - level[:, None]
    parts = [rel.reshape(n, L // 4, 4).mean(2), rel[:, -8:], level[:, None]]
    Dd = C.shape[1] - nk
    if Dd:
        meas = C[:, :Dd]
        past = meas[S[:, None] + np.arange(-96, 0)].reshape(n, 24, 4, Dd).mean(2).reshape(n, -1)
        fut = meas[S[:, None] + np.arange(H) - lag].reshape(n, nh, 4, Dd).mean(2).reshape(n, -1)
        parts += [past, fut]
    if nk: parts.append(C[S, -nk:])
    X = np.concatenate(parts, 1).astype(np.float32)
    return X, (y[S[:, None] + np.arange(H)] - level[:, None]).astype(np.float32), level.astype(np.float32)

def run(key):
    csv, target, vd = FB.DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd, cov_mode="past",
                             stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A); D.y = D.y.astype(np.float64)
    _o = D.train_starts
    D.train_starts = lambda end, L, stride=1: (lambda r: r[r + H <= end])(_o(end, L, 1))[::stride]
    D.test_idx = D.test_idx[D.test_idx + H <= len(D.y)]
    rows = []
    for sc in (1, 2, 3):
        t0 = time.time()
        hp = pickle.load(open(glob.glob(f"{HERE}/bench_{key}_past_full/cache/S{sc}_LightGBM.pkl")[0], "rb"))["best_hp"]
        L, ext, C, nk = D.scenario(sc); C = np.nan_to_num(C)
        xs = np.arange(H) / 4.0 - 0.375; nh = H // 4
        def fit(end):
            X, Y, _ = tabf(D.y, C, nk, D.train_starts(end, L, 4), L, H)
            Yh = Y.reshape(len(Y), nh, 4).mean(2)
            return [lgb.LGBMRegressor(n_estimators=hp["n_estimators"], num_leaves=hp["num_leaves"], learning_rate=hp["learning_rate"],
                    subsample=hp["subsample"], subsample_freq=1, colsample_bytree=hp["colsample_bytree"], min_child_samples=hp["min_child_samples"],
                    reg_lambda=hp["reg_lambda"], random_state=0, n_jobs=2, verbose=-1).fit(X, Yh[:, j]) for j in range(nh)]
        m = fit(D.first_test); P = []
        for k, s in enumerate(D.test_idx):
            if k and k % 14 == 0: m = fit(int(s))
            X, _, lev = tabf(D.y, C, nk, [int(s)], L, H)
            p = np.array([e.predict(X)[0] for e in m]); P.append(np.interp(xs, np.arange(nh), p) + lev[0])
        err = np.array(P) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_lgbH{H}_{key}_S{sc}.npy"), err)
        nr = float(np.sqrt(np.nanmean(err ** 2, 1)).mean())
        rows.append(dict(dataset=key, scenario=sc, horizon=H, test_C=nr, nrmse=nr / SD[key], days=len(err), seconds=time.time() - t0))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"lgbH{H}_{key}.csv"), index=False)

if __name__ == "__main__":
    for k in sys.argv[1:]: run(k)
