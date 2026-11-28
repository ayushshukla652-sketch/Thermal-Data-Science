"""FSF-led online ensemble on the whole-year walk-forward forecasts (21 Nov night, 'best model' attempt #2).
Same rule as blend_online.py: for every day d and every 6-hour block of the horizon, member weights ~ 1/MSE, where MSE
is the exponentially forgotten (half-life 7 days) squared error of the member on days BEFORE d; shrunk 25% towards equal
weights; equal weights for the first 3 days. Only past errors are used, so the blend is causal.
    paperrep python wy_blend.py <a2|m100> [future|past]  ->  fliess_exp/wy_blend_<ds>_<mode>.csv; cache "FSF-ensemble"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = sys.argv[1] if len(sys.argv) > 1 else "a2"
MODE = sys.argv[2] if len(sys.argv) > 2 else "future"
CACHE = os.path.join(HERE, f"wholeyear_{KEY}_{MODE}", "cache")
HALF_LIFE, SHRINK, WARM, BLOCK = 7.0, 0.25, 3, 24
MEMBERS = {"future": [["FSF", "LightGBM", "RSMix-CPL"], ["FSF", "LightGBM"], ["FSF", "RSMix-CPL"],
                      ["FSF", "LightGBM", "RSMix-CPL", "RSMix-H", "XGBoost"]],
           "past": [["FSF-0", "RSMix-CPL", "XGBoost"], ["FSF-0", "XGBoost"], ["RSMix-CPL", "XGBoost", "LightGBM"]]}[MODE]


def load(m, sc):
    p = os.path.join(CACHE, f"S{sc}_{m}.pkl")
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        r = pickle.load(f)
    return np.asarray(r["err"], float), r["sd"]


def blend(E):
    """E: (k, n_days, 96) member errors -> blended errors (n_days, 96)"""
    k, n, h = E.shape
    lam = 0.5 ** (1 / HALF_LIFE)
    nb = h // BLOCK
    mse = np.zeros((k, nb)); wsum = 0.0
    out = np.empty((n, h))
    for d in range(n):
        if d < WARM:
            w = np.full((k, nb), 1 / k)
        else:
            inv = 1 / (mse / wsum + 1e-12)
            w = inv / inv.sum(0, keepdims=True)
            w = (1 - SHRINK) * w + SHRINK / k
        out[d] = np.einsum("kbt,kb->bt", E[:, d].reshape(k, nb, BLOCK), w).reshape(h)
        mse = lam * mse + (E[:, d].reshape(k, nb, BLOCK) ** 2).mean(2)
        wsum = lam * wsum + 1
    return out


def dm(la, lb):
    d = la - lb; n = len(d); dc = d - d.mean(); lag = int(n ** (1 / 3))
    v = dc @ dc / n + sum(2 * (1 - l / (lag + 1)) * (dc[l:] @ dc[:-l]) / n for l in range(1, lag + 1))
    st = d.mean() / np.sqrt(v / n)
    return 2 * stats.t.sf(abs(st), n - 1)


rows = []
for sc in (1, 2, 3):
    base = "FSF" if MODE == "future" else "FSF-0"
    b = load(base, sc)
    if b is None:
        continue
    eb, sd = b
    for mem in MEMBERS:
        L = [load(m, sc) for m in mem]
        if any(x is None for x in L):
            continue
        E = np.stack([x[0] for x in L])
        eB = blend(E)
        rmse = lambda e: float(np.sqrt((e ** 2).mean(1)).mean() * sd)
        p = dm((eB ** 2).mean(1), (eb ** 2).mean(1))
        rows.append(dict(dataset=KEY, mode=MODE, scenario=sc, members="+".join(mem), blend_C=rmse(eB), base=base,
                         base_C=rmse(eb), gain_pct=100 * (rmse(eb) - rmse(eB)) / rmse(eb),
                         wins_days_pct=100 * (np.sqrt((eB ** 2).mean(1)) < np.sqrt((eb ** 2).mean(1))).mean(), p_vs_base=p))
        if mem == MEMBERS[0]:                                  # cache the main ensemble in whole-year format
            src = pickle.load(open(os.path.join(CACHE, f"S{sc}_{base}.pkl"), "rb"))
            src.update(err=eB.astype(np.float32), model="FSF-ensemble", params=0, hp=dict(members=mem))
            with open(os.path.join(CACHE, f"S{sc}_FSF-ensemble.pkl"), "wb") as f:
                pickle.dump(src, f)
T = pd.DataFrame(rows)
T.round(5).to_csv(os.path.join(HERE, "fliess_exp", f"wy_blend_{KEY}_{MODE}.csv"), index=False)
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
