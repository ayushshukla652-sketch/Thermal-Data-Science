"""FSF+ (21 Nov night, 'best model' attempt #3). Two extensions of FSF, chosen on VALIDATION days only:
  hvar   horizon-varying weights: features X and X * (h/H), so the signature weights may drift with lead time
         (corrects mis-specification of the time-invariant Chen-Fliess weights at long horizons)
  richz  a richer state summary z: adds 2-, 12- and 48-hour mean deviations, the 24-hour standard deviation of the
         target and the 4-hour change of each driver (more of the hidden thermal state is observed)
  both   hvar + richz
Selection over {full, hvar, richz, both} x depth {1,2,3} x alpha on the validation days; the chosen setting is scored
once on the test days (refit every 14 days), exactly as fsf_bench.py. Standard rules (forecast-day drivers known).
    paperrep python fsf_plus.py <a2|m100>   ->  fliess_exp/fsf_plus_<ds>.csv, err_fsfplus_<ds>_S<sc>.npy"""
import os, sys, time, argparse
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
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
DS = {"m100": ("m100_racks_15min.csv", "T_inlet", 14), "a2": ("a2_outlet_15min.csv", "T_outlet", 60)}
_state, _design = F.state_features, F.design


def state_rich(y, C, Dn, S, L):
    z, last = _state(y, C, Dn, S, L)
    S = np.asarray(S)
    ex = []
    for w in (8, 48, 192):                                    # 2 h, 12 h, 48 h mean deviations from the last value
        if w <= L:
            ex.append(y[S[:, None] + np.arange(-w, 0)].mean(1) - last)
    ex.append(y[S[:, None] + np.arange(-96, 0)].std(1))       # 24-h variability
    for j in range(Dn):                                       # 4-h change of each driver
        ex.append(C[S - 1, j] - C[S - 17, j])
    return np.concatenate([z, np.stack(ex, 1)], 1), last


def design_plus(D, C, Dn, nk, S, L, M, lag, variant="full"):
    base = variant.replace("hvar", "").replace("+", "").strip() or "full"
    rich = "richz" in variant or variant == "both"
    hv = "hvar" in variant or variant == "both"
    F.state_features = state_rich if rich else _state
    try:
        X, last = _design(D, C, Dn, nk, S, L, M, lag, "full")
    finally:
        F.state_features = _state
    if hv:
        tau = ((np.arange(H) + 1) / H)[None, :, None]
        X = np.concatenate([X, X * tau], 2)
    return X, last


F.design = design_plus                                        # FSF.fit / predict call F.design(...variant)
VARIANTS = ["full", "hvar", "richz", "both"]


def main():
    key = sys.argv[1]
    csv, target, vd = DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="future", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A)
    rows = []
    for sc in (1, 2, 3):
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        t0 = time.time(); best = None; per_var = {}
        for var in VARIANTS:
            for M in (1, 2, 3):
                m = F.FSF(M, ALPHAS, L, Dn, nk, 0, var).fit(D, C, D.train_starts(D.first_val, L, 4), chunk=150)
                for al in ALPHAS:
                    v = F.nrmse(m.predict(D, C, D.val_idx, al) - D.y[D.val_idx[:, None] + np.arange(H)])
                    if var not in per_var or v < per_var[var][0]:
                        per_var[var] = (v, M, al)
                    if best is None or v < best[0]:
                        best = (v, var, M, al)
        v, var, M, al = best
        sel_s = time.time() - t0
        t0 = time.time()
        m = F.FSF(M, [al], L, Dn, nk, 0, var).fit(D, C, D.train_starts(D.first_test, L, 4), chunk=150)
        preds = []
        for k, s in enumerate(D.test_idx):
            if k and k % 14 == 0:
                m = F.FSF(M, [al], L, Dn, nk, 0, var).fit(D, C, D.train_starts(int(s), L, 4), chunk=150)
            preds.append(m.predict(D, C, [int(s)], al)[0])
        err = np.array(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_fsfplus_{key}_S{sc}.npy"), err)
        rm = F.nrmse(err) * D.sd
        rows.append(dict(dataset=key, scenario=sc, variant=var, depth=M, alpha=al, params=m.n_params, val_C=v * D.sd,
                         **{f"val_{k}_C": per_var[k][0] * D.sd for k in per_var}, test_C=rm, select_s=sel_s,
                         test_s=time.time() - t0))
        print(time.strftime("[%H:%M:%S] ") + f"{key} S{sc}: FSF+ chose {var} depth {M} alpha {al:g} | val "
              + ", ".join(f"{k} {per_var[k][0] * D.sd:.3f}" for k in VARIANTS) + f" | TEST {rm:.3f} C", flush=True)
        pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"fsf_plus_{key}.csv"), index=False)


if __name__ == "__main__":
    main()
