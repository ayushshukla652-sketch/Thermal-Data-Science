"""Fairness check for the 'planned inlet' claim (21 Nov night).
FSF-planned knows tomorrow's inlet temperature (the operator's set-point) but not tomorrow's power (replaced by
yesterday's). Here the tuned tree models get EXACTLY the same information: in their forecast-day driver features
the power column is taken from the previous day, the inlet column is the measured one; history features unchanged.
Marconi A2, standard split (69 test days), tuned settings of the oracle benchmark, refit every 14 days, seed 0.
    paperrep python planned_baselines.py  ->  fliess_exp/planned_baselines_a2.csv (+ .npz errors)"""
import os, sys, argparse, pickle, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[v] = "2"
os.environ["BENCH_NJOBS"] = "2"                  # XGBoost on CPU ignores OMP limits (took 14 cores on 21 Nov)
import numpy as np, pandas as pd
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import benchmark_all as B

H = 96
B.A = argparse.Namespace(file=os.path.join(HERE, "a2_outlet_15min.csv"), target=None, drop=[], test_frac=0.2, val_days=60,
                         cov_mode="future", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"), rsmix_epochs=100,
                         seeds=[0], jobs=1, trials=0, sweep_points=0, tune="none")
B.A.target = B.resolve_target(B.A.file, "T_outlet")
D = B.Data(B.A)
PIDX = D.drivers.index("P_node_mean")
_orig = B.tab_features


def tab_features_planned(y, C, nk, S, L, lag):
    """as benchmark_all.tab_features, but the forecast-day POWER comes from the previous day (inlet stays measured)"""
    S = np.asarray(S)
    n = len(S)
    hist = y[S[:, None] + np.arange(-L, 0)]
    level = hist[:, -96:].mean(1)
    rel = hist - level[:, None]
    parts = [rel.reshape(n, L // 4, 4).mean(2), rel[:, -8:], level[:, None]]
    Dn = C.shape[1] - nk
    meas = C[:, :Dn]
    past = meas[S[:, None] + np.arange(-96, 0)].reshape(n, 24, 4, Dn).mean(2).reshape(n, -1)
    fut_idx = S[:, None] + np.arange(H)
    fut = meas[fut_idx].copy()                                       # (n, H, Dn) measured on the forecast day
    fut[:, :, PIDX] = meas[fut_idx - H][:, :, PIDX]                  # power: yesterday's profile instead
    fut = fut.reshape(n, 24, 4, Dn).mean(2).reshape(n, -1)
    parts += [past, fut]
    if nk:
        parts.append(C[S, -nk:])
    X = np.concatenate(parts, 1).astype(np.float32)
    Y = (y[S[:, None] + np.arange(H)] - level[:, None]).astype(np.float32)
    return X, Y, level.astype(np.float32)


B.tab_features = tab_features_planned
CSV, NPZ = os.path.join(HERE, "fliess_exp", "planned_baselines_a2.csv"), os.path.join(HERE, "fliess_exp", "planned_baselines_a2.npz")
rows = pd.read_csv(CSV).to_dict("records") if os.path.exists(CSV) else []          # resumable
errs = dict(np.load(NPZ)) if os.path.exists(NPZ) else {}
for sc in (1, 2, 3):
    for m in ("LightGBM", "XGBoost", "RF"):
        if f"S{sc}_{m}" in errs:
            continue
        p = os.path.join(HERE, "bench_a2", "checkpoints", f"S{sc}_{m}_tuned.pkl")
        with open(p, "rb") as f:
            hp = pickle.load(f)[0]
        t0 = time.time()
        r = B.run_external(D, sc, m, hp, 0)
        e = np.asarray(r["err"], float)
        rm = float(np.sqrt((e ** 2).mean(1)).mean() * D.sd)
        errs[f"S{sc}_{m}"] = e
        rows.append(dict(scenario=sc, model=m + " (planned inlet)", test_rmse_C=rm, secs=time.time() - t0))
        print(f"S{sc} {m:9s} planned inlet: {rm:.3f} C ({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", "planned_baselines_a2.csv"), index=False)
        np.savez_compressed(os.path.join(HERE, "fliess_exp", "planned_baselines_a2.npz"), **errs)
print("done")
