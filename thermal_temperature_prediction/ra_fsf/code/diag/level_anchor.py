"""Analysis only: daily-level error (mean over the day of forecast - actual, squared) of simple anchors on the TEST days vs RA v29 and
LightGBM. Anchors: last reading, mean of the last 4 / 24 / 96 steps. python diag/level_anchor.py"""
import os, sys, glob, pickle, argparse
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
sys.path.insert(0, os.getcwd())
import fliess_forecaster as F, fsf_bench as FB
B = F.B
for ds, sc in (("frontier", 3), ("frontier", 2), ("dc2", 3), ("m100", 3), ("a2", 1)):
    csv, target, vd = FB.DS[ds]
    B.A = argparse.Namespace(file=csv, target=None, drop=[], test_frac=0.2, val_days=vd, cov_mode="past", stride=4, refit_days=14, out="fliess_exp")
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A); y = D.y.astype(float); T = D.test_idx
    act = np.nanmean(y[T[:, None] + np.arange(96)], 1)
    res = {f"mean last {w}": np.nanmean(y[T[:, None] + np.arange(-w, 0)], 1) - act for w in (1, 4, 24, 96)}
    e = np.load(f"fliess_exp/err_ra29fsf_{ds}_S{sc}.npy"); res["RA v29"] = np.nanmean(e, 1)
    o = [pickle.load(open(p, "rb")) for p in glob.glob(f"bench_{ds}_past_full/cache/S{sc}_LightGBM.pkl")][0]
    res["LightGBM"] = np.mean([np.nanmean(s["err"], 1) for s in o["seeds"].values() if "err" in s], 0)
    print(f"{ds} S{sc} ({len(T)} days):  " + "  ".join(f"{k} {np.nanmean(v ** 2):.4f}" for k, v in res.items()), flush=True)
