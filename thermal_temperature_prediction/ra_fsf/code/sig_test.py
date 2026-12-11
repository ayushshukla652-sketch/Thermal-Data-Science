"""Is RA-FSF (v<N>) statistically different from the models ranked above it? Paired test on the per-day RMSE of the same test days:
mean daily difference with a 95 % block-bootstrap interval (7-day blocks, 5000 resamples) and a one-sided Wilcoxon p-value.
python sig_test.py ra10  -> fliess_exp/sig_<ver>.csv"""
import sys, glob, pickle, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
ver = sys.argv[1] if len(sys.argv) > 1 else "ra10"
nr_d = lambda e: np.sqrt(np.nanmean(e ** 2, 1))
ours = {"LS-FSF": "lsfsf", "FSF-Cell": "cell", "FSF-Obs": "fsfobs", "FSF-GB": "fsfgb", "PPR": "ppr", "KAF (literature)": "KAF", "LFM (literature)": "LFM-U"}
CSV = {"a2": "a2_outlet_15min", "m100": "m100_racks_15min", "frontier": "frontier_15min", "dc1": "dc1_inlet_15min", "dc2": "dc2_cpu_15min"}
rng = np.random.default_rng(0)
rows = []
for ds in ["a2", "dc1", "dc2", "frontier", "m100"]:
    for sc in (1, 2, 3):
        ra = nr_d(np.load(f"fliess_exp/err_{ver}fsf_{ds}_S{sc}.npy"))
        mods = {}
        for m, t in ours.items():
            f = f"fliess_exp/err_{t}_{ds}_S{sc}.npy"
            if os.path.exists(f): mods[m] = np.load(f)
        for m, f in (("SigMem", f"../sigmem/results/err_v11_{ds}_S{sc}.npy"), ("FSF-0", f"fliess_exp/err_{CSV[ds]}_past_S{sc}_time_path.npy")):
            if os.path.exists(f): mods[m] = np.load(f)
        f = f"fliess_exp/err_fsfgb_{ds}_S{sc}_v2.npy"
        if os.path.exists(f): mods["FSF-GB2"] = np.load(f)
        for p in glob.glob(f"bench_{ds}_past_full/cache/S{sc}_*.pkl"):
            o = pickle.load(open(p, "rb")); m = o["model"]
            if m == "SeasonalNaive": continue
            es = [s["err"] for s in o["seeds"].values() if "err" in s]
            if es: mods[m] = es                       # list of seeds
        for m, e in mods.items():
            d_ = np.mean([nr_d(x) for x in e], 0) if isinstance(e, list) else nr_d(e)
            if len(d_) != len(ra): continue
            diff = ra - d_                            # >0: RA worse
            n = len(diff); b = max(1, n // 7)
            bs = [diff[np.concatenate([np.arange(s, s + 7) % n for s in rng.integers(0, n, b)])].mean() for _ in range(5000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            try: p = wilcoxon(diff, alternative="greater").pvalue
            except ValueError: p = 1.0
            rows.append(dict(dataset=ds, scenario=sc, model=m, ra=ra.mean(), other=d_.mean(), gap_pct=100 * diff.mean() / d_.mean(),
                             ci_lo=lo, ci_hi=hi, other_sig_better=bool(lo > 0), p_one_sided=p, days=n))
t = pd.DataFrame(rows)
t.round(5).to_csv(f"fliess_exp/sig_{ver}.csv", index=False)
for (ds, sc), g in t.groupby(["dataset", "scenario"]):
    above = g[g.other < g.ra]; sig = above[above.other_sig_better]
    print(f"{ds:8s} S{sc} days {g.days.iloc[0]:3d} | models ahead {len(above)} | significantly ahead {len(sig)} {list(sig.model)}")
