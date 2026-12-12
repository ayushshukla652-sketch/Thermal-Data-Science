"""Accuracy % and N-RMSE of RA-FSF versions (ra6, ra8, ra10) on 6 data sets; merges them into the all-model tables.
Kula: stored (standardised) values treated as temperature, as instructed. -> fliess_exp/ra_acc_nrmse.csv, *_merged.csv"""
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '2'
import sys, argparse, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fsf_bench as FB, fliess_forecaster as F
B = F.B; H = 96; X = os.path.join(HERE, "fliess_exp")
SG = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534}
TAGS = {"ra6": "RA-FSF v6", "ra8": "RA-FSF v8", "ra10": "RA-FSF v10", "ra29": "RA-FSF v29", "ra30": "RA-FSF v30", "ra32": "RA-FSF v32"}
rows = []
for ds in ("a2", "m100", "frontier", "dc1", "dc2", "kula"):
    if ds == "kula":
        from kula_fsf import KulaData
        D = KulaData(r"C:\Projects\ayush.s\prob1.csv"); D.y = D.y.astype(float)
    else:
        csv, t, vd = FB.DS[ds]
        B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd, cov_mode="past", stride=4, refit_days=14, out=X)
        B.A.target = B.resolve_target(B.A.file, t); D = B.Data(B.A); D.y = D.y.astype(float)
    truth = D.y[D.test_idx[:, None] + np.arange(H)] * D.sd + D.mu
    for tag, nm in TAGS.items():
        for sc in (1, 2, 3):
            e = np.load(os.path.join(X, f"err_{tag}fsf_{ds}_S{sc}.npy")); n = min(len(e), len(truth))
            ape = np.abs(e[:n] * D.sd) / np.abs(truth[:n]) * 100
            nr = float(np.sqrt(np.nanmean(e[:n] ** 2, 1)).mean())          # standardised-unit daily RMSE, mean over days
            rows.append(dict(dataset=ds, scenario=sc, model=nm, accuracy=100 - np.nanmean(ape), nrmse=nr * D.sd / SG.get(ds, 1.0) if ds != "kula" else nr))
T = pd.DataFrame(rows); T.to_csv(os.path.join(X, "ra_acc_nrmse_14dec.csv"), index=False)
print(T.pivot_table(index="model", columns="dataset", values=["accuracy", "nrmse"]).round(4).to_string())
