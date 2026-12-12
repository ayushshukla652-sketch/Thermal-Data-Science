"""48 h / 7 d: LightGBM vs RA-FSF v10 (8 Dec run), v10 clean and v29 clean (gen_hor.py fixes). N-RMSE (lgb test_C already N-RMSE).
Kula: no LightGBM run at these horizons (RA-FSF only; Kula test_C is already normalised).
python hor_compare.py -> fliess_exp/hor_compare_clean.csv"""
import os, pandas as pd
X = "fliess_exp"; SG = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534, "kula": 1.0}
rows = []
get = lambda f, s: (pd.read_csv(f).set_index("scenario").test_C / s) if os.path.exists(f) else None
for T, h in ((192, "48h"), (672, "7d")):
    for ds in SG:
        lg = get(f"{X}/lgbH{T}_{ds}.csv", 1.0)
        old, c10, c29 = (get(f"{X}/{v}H{T}_fsf_{ds}.csv", SG[ds]) for v in ("ra10h", "ra10hc", "ra29hc"))
        for sc in (1, 2, 3):
            pick = lambda s: None if s is None or sc not in s.index else s[sc]
            rows.append(dict(horizon=h, dataset=ds, scenario=sc, LightGBM=pick(lg), v10_old=pick(old), v10_clean=pick(c10), v29_clean=pick(c29)))
t = pd.DataFrame(rows).round(4); t.to_csv(f"{X}/hor_compare_clean.csv", index=False)
print(t.to_string(index=False))
for h in ("48h", "7d"):
    g = t[(t.horizon == h) & t.LightGBM.notna()]
    for c in ("v10_old", "v10_clean", "v29_clean"):
        gg = g.dropna(subset=[c]); print(h, c, "ahead of LightGBM", int((gg[c] < gg.LightGBM).sum()), "/", len(gg), "| mean", round(gg[c].mean(), 4) if len(gg) else "-")
