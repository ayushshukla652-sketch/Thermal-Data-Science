"""Significance of RA-FSF (v6, v7) 4 Dec 2026. CPU, light. Diebold-Mariano on daily MSE, Newey-West, Holm over all tests.
5 data sets: RA-FSF vs best of XGBoost/LightGBM/RF/TiDE/TSMixer, vs FSF-0, vs LS-FSF.
Kula: RA-FSF vs the best known model of each scenario (RSMix-H S1, RSMix-F S2, PPR S3), vs FSF-0, vs LS-FSF.
    python dm_ra.py <ra6|ra7>  -> paper/tables/table_dm_<ra>.csv"""
import os, sys, glob, pickle
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from realistic_dm import dm_test, holm
RA = sys.argv[1] if len(sys.argv) > 1 else "ra6"
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, "fliess_exp")
STEM = {"a2": "a2_outlet_15min", "m100": "m100_racks_15min", "frontier": "frontier_15min", "dc1": "dc1_inlet_15min", "dc2": "dc2_cpu_15min"}
SD = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534, "kula": 1.0}
BASE = ["XGBoost", "LightGBM", "RF", "TiDE", "TSMixer"]
KBEST = {1: "RSMix-H", 2: "RSMix-F", 3: "PPR"}
dmse = lambda e: np.nanmean(np.asarray(e, float) ** 2, 1)
rows = []
for ds in list(STEM) + ["kula"]:
    for sc in (1, 2, 3):
        L = {}
        L["RA"] = dmse(np.load(os.path.join(X, f"err_{RA}fsf_{ds}_S{sc}.npy")))
        L["LS-FSF"] = dmse(np.load(os.path.join(X, f"err_lsfsf_{ds}_S{sc}.npy")))
        if ds == "kula":
            L["FSF-0"] = L["LS-FSF"] if False else dmse(np.load(os.path.join(X, f"err_afsf_kula_S{sc}.npy"))) if os.path.exists(os.path.join(X, f"err_afsf_kula_S{sc}.npy")) else None
            for m in ("RSMix-H", "RSMix-F"):
                L[m] = dmse(np.load(os.path.join(os.path.dirname(HERE), "results_kula_rsmix_err", f"kula_err_{m}_S{sc}.npy")))
            L["PPR"] = dmse(np.load(os.path.join(X, f"err_ppr_kula_S{sc}.npy")))
            best = KBEST[sc]; cands = [best]
        else:
            for f in glob.glob(os.path.join(HERE, f"bench_{ds}_past_full", "cache", f"S{sc}_*.pkl")):
                with open(f, "rb") as fh:
                    r = pickle.load(fh)
                if r["model"] in BASE:
                    L[r["model"]] = np.mean([dmse(v["err"]) for v in r["seeds"].values()], 0)
            L["FSF-0"] = dmse(np.load(os.path.join(X, f"err_{STEM[ds]}_past_S{sc}_time_path.npy")))
        L = {k: v for k, v in L.items() if v is not None}
        m_ = min(len(v) for v in L.values()); L = {k: v[:m_] for k, v in L.items()}
        ok = np.all([np.isfinite(v) for v in L.values()], 0); L = {k: v[ok] for k, v in L.items()}
        rm = lambda k: float(np.sqrt(L[k]).mean() * SD[ds])
        if ds != "kula":
            best = min([k for k in BASE if k in L], key=rm)
        for b in dict.fromkeys([best, "FSF-0", "LS-FSF"]):
            if b not in L:
                continue
            st, p = dm_test(L["RA"], L[b])
            rows.append(dict(dataset=ds, scenario=sc, model="RA-FSF", vs=b, model_rmse=rm("RA"), vs_rmse=rm(b), gain_pct=100 * (rm(b) - rm("RA")) / rm(b),
                             model_wins_days_pct=100 * (L["RA"] < L[b]).mean(), dm=st, p=p, n_days=int(ok.sum())))
T = pd.DataFrame(rows); T["p_holm"] = holm(T.p.values); T["significant_5pct"] = T.p_holm < 0.05
os.makedirs(os.path.join(HERE, "paper", "tables"), exist_ok=True)
T.round(4).to_csv(os.path.join(HERE, "paper", "tables", f"table_dm_{RA}.csv"), index=False)
pd.set_option("display.width", 220)
print(T.round(3)[["dataset", "scenario", "vs", "gain_pct", "model_wins_days_pct", "p", "p_holm", "significant_5pct", "n_days"]].to_string(index=False))
print("significant after Holm:", int(T.significant_5pct.sum()), "of", len(T))
