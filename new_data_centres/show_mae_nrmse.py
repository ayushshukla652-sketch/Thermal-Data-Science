"""
show_mae_nrmse.py - MAE and N-RMSE of every finished model, scenario and dataset.

Run from C:\\Projects\\ayush.s\\extra data set 1 (safe while the main run is going):
    python show_mae_nrmse.py
Writes the same table to mae_nrmse_summary.csv.
"""
from pathlib import Path
import pandas as pd

PREFIX = "results_dc_forecast"
FOLDERS = {"Scenario 1 (7-day history, Basic)": f"{PREFIX}_S1",
           "Scenario 2 (7-day history, Basic + Ext)": f"{PREFIX}_S2",
           "Scenario 3 (1-day history, Basic + Ext)": PREFIX}
NAMES = {"SeasonalNaive": "Same as yesterday", "RandomForest": "Random Forrest"}

rows = []
for scen, folder in FOLDERS.items():
    for lb in sorted(Path(folder).glob("*__*/leaderboard.csv")):
        d = pd.read_csv(lb)
        for _, r in d.iterrows():
            rows.append({"Scenario": scen, "Dataset": lb.parent.name.split("__")[0],
                         "Validation days": r["Validation days"],
                         "Model": NAMES.get(r["Model"], r["Model"]),
                         "MAE (degC)": round(r["MAE (°C)"], 4), "N-RMSE": round(r["N-RMSE"], 4)})
if not rows:
    raise SystemExit("No finished scenario reports found yet.")
t = pd.DataFrame(rows)
t.to_csv("mae_nrmse_summary.csv", index=False)
pd.set_option("display.width", 200)
for (scen, ds), g in t.groupby(["Scenario", "Dataset"], sort=False):
    print(f"\n=== {scen} | {ds} ===")
    print(g.pivot_table(index="Model", columns="Validation days", values=["MAE (degC)", "N-RMSE"])
           .sort_values(("N-RMSE", g["Validation days"].min())).round(4).to_string())
print("\nSaved: mae_nrmse_summary.csv")
