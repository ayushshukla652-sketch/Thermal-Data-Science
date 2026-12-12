"""Where does a model's lead come from? Per test day: MSE = level^2 (daily mean error) + shape (within-day deviation).
python diag/level_shape_gap.py ra29 -> prints level/shape parts of RA vs LightGBM, FSF-GB and our best FSF variants (analysis only)"""
import sys, glob, pickle, os, numpy as np
ver = sys.argv[1]
def parts(e):
    e = e[:, :96] if e.shape[1] > 96 else e
    lev = np.nanmean(e, 1); sh = np.nanmean((e - lev[:, None]) ** 2, 1)
    return lev ** 2, sh
for ds, sc in (("dc2", 3), ("frontier", 3), ("m100", 3), ("frontier", 2), ("dc1", 3), ("a2", 1)):
    out = {ver: np.load(f"fliess_exp/err_{ver}fsf_{ds}_S{sc}.npy")}
    for p in glob.glob(f"bench_{ds}_past_full/cache/S{sc}_*.pkl"):
        o = pickle.load(open(p, "rb"))
        if o["model"] in ("LightGBM", "XGBoost"):
            es = [s["err"] for s in o["seeds"].values() if "err" in s]
            if es: out[o["model"]] = es
    for m, t in (("FSF-GB", "fsfgb"), ("FSF-Cell", "cell")):
        f = f"fliess_exp/err_{t}_{ds}_S{sc}.npy"
        if os.path.exists(f): out[m] = np.load(f)
    print(f"{ds} S{sc}:")
    for m, e in out.items():
        L, S = (np.mean([parts(x)[i] for x in e], 0) for i in (0, 1)) if isinstance(e, list) else parts(e)
        print(f"   {m:9s} MSE {np.mean(L + S):.4f} = level {np.mean(L):.4f} + shape {np.mean(S):.4f}   (days {len(L)})")
