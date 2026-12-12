"""XGBoost and RF retrained at a longer horizon (RA_HOR steps: 192 = 48 h, 672 = 7 d) with the SAME tuned settings as the 24-h run
(bench_<ds>_past_full/cache/S<sc>_<model>.pkl), seed 0, refit every 14 test days, past data only - the same protocol as lgb_hor.py.
Features and targets: tabf() of lgb_hor.py (training rows whose H-step target ends before the fit point).
XGBoost: hourly outputs (multi-output tree, early stopping on the last 10% of rows), interpolated to 15 min - as in benchmark_all.py.
RF: hourly outputs interpolated to 15 min (benchmark_all.py fits 96 15-min outputs at 24 h; 672 outputs at 7 d would cost ~4x more).
usage: python tree_hor.py <XGBoost|RF> <ds> [<ds> ...] ; env RA_HOR  -> fliess_exp/{xgb,rf}H<H>_<ds>.csv, err_{xgb,rf}H<H>_<ds>_S<sc>.npy"""
import os, sys, time, glob, pickle, argparse
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lgb_hor as LH                                   # sets H, FB.H, B.H from RA_HOR; provides tabf
FB, B, H, SD, tabf = LH.FB, LH.B, LH.H, LH.SD, LH.tabf
TAGS = {"XGBoost": "xgb", "RF": "rf"}


def make(kind, hp):
    if kind == "RF":
        from sklearn.ensemble import RandomForestRegressor
        return lambda X, Y: RandomForestRegressor(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                                  max_features=hp["max_features"], max_samples=hp["max_samples"], n_jobs=2, random_state=0).fit(X, Y)
    import xgboost as xgb

    def f(X, Y):
        n_es = max(1, int(0.1 * len(X)))
        return xgb.XGBRegressor(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], learning_rate=hp["learning_rate"], subsample=hp["subsample"],
                                colsample_bytree=hp["colsample_bytree"], min_child_weight=hp["min_child_weight"], reg_lambda=hp["reg_lambda"],
                                tree_method="hist", multi_strategy="multi_output_tree", random_state=0, early_stopping_rounds=30, device="cpu",
                                n_jobs=2).fit(X[:-n_es], Y[:-n_es], eval_set=[(X[-n_es:], Y[-n_es:])], verbose=False)
    return f


def run(kind, key):
    csv, target, vd = FB.DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd, cov_mode="past",
                             stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A); D.y = D.y.astype(np.float64)
    _o = D.train_starts
    D.train_starts = lambda end, L, stride=1: (lambda r: r[r + H <= end])(_o(end, L, 1))[::stride]
    D.test_idx = D.test_idx[D.test_idx + H <= len(D.y)]
    rows, tag = [], TAGS[kind]
    for sc in (1, 2, 3):
        t0 = time.time()
        hp = pickle.load(open(glob.glob(f"{HERE}/bench_{key}_past_full/cache/S{sc}_{kind}.pkl")[0], "rb"))["best_hp"]
        L, ext, C, nk = D.scenario(sc); C = np.nan_to_num(C)
        xs = np.arange(H) / 4.0 - 0.375; nh = H // 4; mk = make(kind, hp)

        def fit(end):
            X, Y, _ = tabf(D.y, C, nk, D.train_starts(end, L, 4), L, H)
            return mk(X, Y.reshape(len(Y), nh, 4).mean(2))
        m = fit(D.first_test); P = []
        for k, s in enumerate(D.test_idx):
            if k and k % 14 == 0:
                m = fit(int(s))
            X, _, lev = tabf(D.y, C, nk, [int(s)], L, H)
            P.append(np.interp(xs, np.arange(nh), m.predict(X)[0]) + lev[0])
        err = np.array(P) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_{tag}H{H}_{key}_S{sc}.npy"), err)
        nr = float(np.sqrt(np.nanmean(err ** 2, 1)).mean())
        rows.append(dict(model=kind, dataset=key, scenario=sc, horizon=H, test_C=nr, nrmse=nr, days=len(err), seconds=time.time() - t0))   # y is standardised: test_C is N-RMSE
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"{tag}H{H}_{key}.csv"), index=False)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(sys.argv[1], k)
