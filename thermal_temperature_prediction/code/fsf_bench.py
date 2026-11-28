"""FSF (Fliess-signature forecaster) under the benchmark protocol + ablations (19 Nov). CPU only, 4 cores, idle priority.
  python fsf_bench.py <m100|a2> <future|past>
Writes
  bench_fsf_<ds>[_past]/cache/S<sc>_FSF.pkl     same format as benchmark_all.py caches -> Kula tables, plots, cost
  fliess_exp/ablation_<ds>_<mode>.csv           test RMSE of each ablation (each chosen on validation only)
  fliess_exp/err_<csv>_<mode>_S<sc>[_<variant>].npy
Ablations (each re-selected on validation, same protocol):
  full       signature (depth 1-3) x state summary  - the model
  depth1     depth fixed at 1: driver increments only, no iterated integrals
  additive   signature and state side by side, no products (state-independent coefficients)
  time_path  forecast-day drivers removed from the path (time only), state summary kept"""
import os, sys, time, pickle, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F                    # pins this process to cores 20-23 (the main run has cores 0-19),
#                                                  below-normal priority (idle priority starved it: 19 Nov)
B = F.B
H = 96
DS = {"m100": ("m100_racks_15min.csv", "T_inlet", 14), "a2": ("a2_outlet_15min.csv", "T_outlet", 60),
      "frontier": ("frontier_15min.csv", "T_return", 14), "dc1": ("dc1_inlet_15min.csv", "T_target", 14),
      "dc2": ("dc2_cpu_15min.csv", "T_target", 14)}
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def select(D, C, L, Dn, nk, lag, variant, depths, stride):
    rows, best = [], None
    for M in depths:
        t0 = time.time()
        m = F.FSF(M, ALPHAS, L, Dn, nk, lag, variant).fit(D, C, D.train_starts(D.first_val, L, stride))
        secs = (time.time() - t0) / len(ALPHAS)
        for al in ALPHAS:
            v = F.nrmse(m.predict(D, C, D.val_idx, al) - D.y[D.val_idx[:, None] + np.arange(H)])
            rows.append(dict(trial=len(rows), val_nrmse=v, seconds=secs, depth=M, alpha=al))
            if best is None or v < best[0]:
                best = (v, M, al, m.n_params)
    return best, pd.DataFrame(rows)


def test(D, C, L, Dn, nk, lag, variant, M, al, stride):
    t0 = time.time()
    m = F.FSF(M, [al], L, Dn, nk, lag, variant).fit(D, C, D.train_starts(D.first_test, L, stride))
    preds, refits = [], 1
    for k, s in enumerate(D.test_idx):                  # refit every 14 test days, like the external models
        if k and k % 14 == 0:
            m = F.FSF(M, [al], L, Dn, nk, lag, variant).fit(D, C, D.train_starts(int(s), L, stride))
            refits += 1
        preds.append(m.predict(D, C, [int(s)], al)[0])
    err = np.array(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
    secs = time.time() - t0
    return err, secs, refits, m.n_params


def main():
    key, mode = sys.argv[1], sys.argv[2]
    csv, target, vd = DS[key]
    stride = 4
    # 19 Nov: two chains may share the work - skip a part that is finished or being run by another process
    done_csv = os.path.join(HERE, "fliess_exp", f"ablation_{key}_{mode}.csv")
    if os.path.exists(done_csv) and len(pd.read_csv(done_csv)) >= 12:
        log(f"{key} {mode}: already done - skipped"); return
    lock = os.path.join(HERE, "fliess_exp", f"running_{key}_{mode}.lock")
    if os.path.exists(lock):
        try:
            if psutil.pid_exists(int(open(lock).read().strip())):
                log(f"{key} {mode}: another process is running it - skipped"); return
        except ValueError:
            pass
    open(lock, "w").write(str(os.getpid()))
    out_bench = os.path.join(HERE, f"bench_fsf_{key}" + ("_past" if mode == "past" else ""), "cache")
    os.makedirs(out_bench, exist_ok=True)
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode=mode, stride=stride, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A)
    lag = 0 if mode == "future" else H
    stem = os.path.splitext(csv)[0]
    abl = []
    for sc in (1, 2, 3):
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C)
        Dn = C.shape[1] - nk
        for variant, depths in (("full", (1, 2, 3)), ("depth1", (1,)), ("additive", (1, 2, 3)), ("time_path", (1, 2, 3))):
            t0 = time.time()
            (v, M, al, npar), trials = select(D, C, L, Dn, nk, lag, "full" if variant == "depth1" else variant,
                                              depths, stride)
            tune_s = time.time() - t0
            err, fit_s, refits, npar = test(D, C, L, Dn, nk, lag, "full" if variant == "depth1" else variant,
                                            M, al, stride)
            rm = F.nrmse(err)
            np.save(os.path.join(HERE, "fliess_exp", f"err_{stem}_{mode}_S{sc}" + ("" if variant == "full" else f"_{variant}") + ".npy"), err)
            abl.append(dict(dataset=key, mode=mode, scenario=sc, variant=variant, depth=M, alpha=al, params=npar,
                            val_nrmse=v, test_nrmse=rm, test_rmse_C=rm * D.sd, val_rmse_C=v * D.sd,
                            tune_s=tune_s, fit_s=fit_s))
            log(f"{key} {mode} S{sc} {variant:9s}: depth {M} alpha {al:g} | val {v * D.sd:.3f} C | "
                f"TEST {rm * D.sd:.3f} C | {npar} params | select {tune_s:.0f}s test {fit_s:.0f}s")
            if variant == "full":
                res = dict(scenario=sc, model="FSF", family="ours",
                           seeds={0: dict(err=err, val=v, params=npar, fit_s=fit_s,
                                          pred_ms=1000 * fit_s / len(D.test_idx), refits=refits)},
                           trials=trials, importance={}, tune_s=tune_s, best_hp=dict(depth=M, alpha=al), val=v,
                           tuned=True, deterministic=True, wall_s=tune_s + fit_s)
                with open(os.path.join(out_bench, f"S{sc}_FSF.pkl"), "wb") as f:
                    pickle.dump(res, f)
        pd.DataFrame(abl).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"ablation_{key}_{mode}.csv"), index=False)
    os.remove(lock)
    log(f"done {key} {mode}")


if __name__ == "__main__":
    main()
