"""rank a RA-family result (fliess_exp/<csv>) against all models, per setting. python rank_table.py ra2_fsf.csv"""
import sys, pandas as pd
sg = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534}
KULA_BEST = {1: 0.1178, 2: 0.1131, 3: 0.1126}           # best known per scenario (RSMix-H, RSMix-F, PPR)
ra = pd.read_csv("fliess_exp/" + sys.argv[1])
acc = pd.read_csv("fliess_exp/accuracy_nrmse_all.csv"); acc = acc[~acc.model.isin(["LSA", "TOP"])]
rows = []
for _, r in ra.iterrows():
    if r.dataset == "kula":
        n = r.test_C; rows.append((r.dataset, int(r.scenario), round(n, 4), 1 if n < KULA_BEST[int(r.scenario)] else "-", "best known", KULA_BEST[int(r.scenario)])); continue
    a = acc[(acc.dataset == r.dataset) & (acc.scenario == r.scenario)].sort_values("nrmse")
    n = r.test_C / sg[r.dataset]
    rows.append((r.dataset, int(r.scenario), round(n, 4), 1 + int((a.nrmse < n).sum()), a.iloc[0].model, round(a.iloc[0].nrmse, 4)))
t = pd.DataFrame(rows, columns=["ds", "sc", "nrmse", "rank", "best_other", "best_other_nrmse"])
print(t.to_string(index=False))
print("rank 1 in", (t["rank"] == 1).sum(), "of", len(t), "| mean", round(t.nrmse.mean(), 4))
