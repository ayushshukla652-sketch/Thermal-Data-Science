"""Significance of the past-data-only (realistic) benchmark results (21 Nov night; a to-do item of the paper).
For each data set and scenario: our best realistic model (FSF-0 = FSF with no forecast-day input, FSF with yesterday's
drivers, or RSMix-CPL) against every other realistic model. Diebold-Mariano on daily MSE (seed-averaged), Newey-West
variance, Holm over the comparisons in a scenario.
    paperrep python realistic_dm.py   ->  paper/tables/table_dm_realistic.csv"""
import os, glob, pickle
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = {"FSF", "FSF-0", "RSMix-CPL", "RSMix-H"}
STEM = {"m100": "m100_racks_15min", "a2": "a2_outlet_15min"}


def dm_test(la, lb):
    d = np.asarray(la) - np.asarray(lb)
    n = len(d); dc = d - d.mean(); lag = int(np.floor(n ** (1 / 3)))
    v = dc @ dc / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (dc[l:] @ dc[:-l]) / n
    st = d.mean() / np.sqrt(v / n)
    return float(st), float(2 * stats.t.sf(abs(st), n - 1))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def daily_mse(err):
    return (np.asarray(err, float) ** 2).mean(1)


rows = []
for ds in ("m100", "a2"):
    for sc in (1, 2, 3):
        L = {}
        for f in glob.glob(os.path.join(HERE, f"bench_{ds}_past", "cache", f"S{sc}_*.pkl")):
            with open(f, "rb") as fh:
                r = pickle.load(fh)
            L[r["model"]] = np.mean([daily_mse(v["err"]) for v in r["seeds"].values()], 0)
        for f, m in ((os.path.join(HERE, f"bench_fsf_{ds}_past", "cache", f"S{sc}_FSF.pkl"), "FSF"),):
            if os.path.exists(f):
                with open(f, "rb") as fh:
                    L[m] = daily_mse(pickle.load(fh)["seeds"][0]["err"])
        p0 = os.path.join(HERE, "fliess_exp", f"err_{STEM[ds]}_past_S{sc}_time_path.npy")
        if os.path.exists(p0):
            L["FSF-0"] = daily_mse(np.load(p0))
        ar = os.path.join(HERE, f"bench_arima_{ds}", "cache", f"S{sc}_AutoARIMA.pkl")
        if os.path.exists(ar):
            with open(ar, "rb") as fh:
                L["AutoARIMA"] = daily_mse(pickle.load(fh)["seeds"][0]["err"])
        n = min(len(v) for v in L.values())
        L = {k: v[:n] for k, v in L.items()}
        rmse = {k: float(np.sqrt(v).mean()) for k, v in L.items()}       # in sd units; ranking only
        ours = min((m for m in L if m in OURS), key=lambda m: L[m].mean())
        others = [m for m in L if m not in OURS]
        res = [(m,) + dm_test(L[ours], L[m]) for m in others]
        adj = holm([r[2] for r in res])
        for (m, st, p), pa in zip(res, adj):
            rows.append(dict(dataset=ds, scenario=sc, ours=ours, other=m, ours_mse=L[ours].mean(), other_mse=L[m].mean(),
                             ours_wins_days_pct=100 * (L[ours] < L[m]).mean(), dm=st, p=p, p_holm=pa, n_days=n))
T = pd.DataFrame(rows)
os.makedirs(os.path.join(HERE, "paper", "tables"), exist_ok=True)
T.round(5).to_csv(os.path.join(HERE, "paper", "tables", "table_dm_realistic.csv"), index=False)
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
