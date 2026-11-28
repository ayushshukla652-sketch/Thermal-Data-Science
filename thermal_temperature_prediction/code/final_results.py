"""Final results collector (25 Nov 2026). One table with every finished past-data-only [R] result of the frozen protocol
(100 Optuna trials + 12-point sweep, 14 validation days), for all five datasets, plus a coverage table (done / missing).
Feeds the final report and the slide deck; run it any time, it only reads result files.
    python final_results.py   ->  final_results/master_R.csv, final_results/coverage.csv, final_results/coverage.txt"""
import os, re, glob, csv, pickle
import numpy as np

ROOT = r"C:\Projects\ayush.s"
HERE = os.path.join(ROOT, "m100_next")
OUT = os.path.join(HERE, "final_results")
os.makedirs(OUT, exist_ok=True)

DS = {  # key: (label, csv, unit)
    "a2": ("Marconi A2", "a2_outlet_15min.csv"),
    "m100": ("Marconi100", "m100_racks_15min.csv"),
    "frontier": ("Frontier (ORNL)", "frontier_15min.csv"),
    "dc1": ("Melbourne DC1", "dc1_inlet_15min.csv"),
    "dc2": ("Melbourne DC2", "dc2_cpu_15min.csv"),
}
EXPECTED = ["XGBoost", "LightGBM", "RF", "TiDE", "TSMixer", "RSMix-CPL", "FSF", "FSF-0"]
FAMILY = {"RSMix-CPL": "ours", "RSMix-H": "ours", "FSF": "ours", "FSF-0": "ours", "SeasonalNaive": "reference"}


def sigma(csvname):
    """normalisation sigma printed by benchmark_all / fsf_bench ('... sigma X before validation')"""
    for f in glob.glob(os.path.join(HERE, "*.out.txt")):
        try:
            t = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if csvname in t:
            m = re.search(re.escape(csvname) + r".*?sigma ([0-9.]+) before validation", t, flags=re.S)
            if m:
                return float(m.group(1))
    return None


def rmse_from_errors(e):
    e = np.asarray(e, float)
    return float(np.nanmean(np.sqrt(np.nanmean(e ** 2, 1))))


def rmse_cache(path):
    r = pickle.load(open(path, "rb"))
    s = r["seeds"]
    s = list(s.values()) if isinstance(s, dict) else s
    errs = [np.asarray(x["err"], float) for x in s if isinstance(x, dict) and "err" in x]
    return rmse_from_errors(np.mean(errs, 0)) if errs else None


rows = []
for key, (lab, csvname) in DS.items():
    sd = sigma(csvname)
    for f in sorted(glob.glob(os.path.join(HERE, f"bench_{key}_past_full", "cache", "S*_*.pkl"))):
        sc, model = os.path.basename(f)[1], os.path.basename(f)[3:-4]
        v = rmse_cache(f)
        if v is not None and sd:
            rows.append(dict(dataset=lab, key=key, scenario=int(sc), model=model, family=FAMILY.get(model, "baseline"),
                             rmse=round(v * sd, 4), unit="°C", source=f"bench_{key}_past_full"))
    for sc in (1, 2, 3):                                            # FSF (yesterday's drivers) and FSF-0 (time path)
        for variant, model in (("", "FSF"), ("_time_path", "FSF-0")):
            f = os.path.join(HERE, "fliess_exp", f"err_{csvname[:-4]}_past_S{sc}{variant}.npy")
            if os.path.exists(f) and sd:
                rows.append(dict(dataset=lab, key=key, scenario=sc, model=model, family="ours",
                                 rmse=round(rmse_from_errors(np.load(f)) * sd, 4), unit="°C", source="fliess_exp"))

# Kula et al. (published benchmark): N-RMSE of the published table's scale = test_rmse_c of our summaries
PUB = {"TiDE (published)": (0.153, 0.154, 0.127), "TSMixer (published)": (0.136, 0.142, 0.145),
       "XGBoost (published)": (0.132, 0.132, 0.127), "Random forest (published)": (0.135, 0.138, 0.133)}
for m, v in PUB.items():
    for sc in (1, 2, 3):
        rows.append(dict(dataset="Kula et al.", key="kula", scenario=sc, model=m, family="published", rmse=v[sc - 1],
                         unit="N-RMSE", source="Kula et al. 2025, Table 10"))
for f in glob.glob(os.path.join(ROOT, "results_kula_pastcov_full*", "optimization_summary.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8")):
        name = {"tide": "TiDE", "tsmixer": "TSMixer", "xgboost": "XGBoost", "tft": "TFT"}.get(r["model"], r["model"])
        rows.append(dict(dataset="Kula et al.", key="kula", scenario=int(r["scenario"]), model=name, family="baseline",
                         rmse=round(float(r["test_rmse_c"]), 4), unit="N-RMSE", source=os.path.basename(os.path.dirname(f))))
FR = os.path.join(ROOT, "FINAL_RESULTS", "table_K2_realistic.csv")
if os.path.exists(FR):
    for r in csv.DictReader(open(FR, encoding="utf-8-sig")):
        if r["Model"] in ("RSMix-H", "RSMix-F", "RSMix-uniform", "RLinear", "DLinear", "SeasonalNaive"):
            rows.append(dict(dataset="Kula et al.", key="kula", scenario=int(r["Scenario"][1]), model=r["Model"],
                             family="ours" if r["Model"].startswith("RSMix") else "baseline",
                             rmse=round(float(r["Test N-RMSE"]), 4), unit="N-RMSE", source="FINAL_RESULTS/table_K2_realistic.csv"))

with open(os.path.join(OUT, "master_R.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "key", "scenario", "model", "family", "rmse", "unit", "source"])
    w.writeheader()
    w.writerows(rows)

# coverage: expected (dataset, model, scenario) cells of the frozen protocol
have = {(r["key"], r["model"], r["scenario"]) for r in rows}
cov, lines = [], []
for key, (lab, _) in DS.items():
    for m in EXPECTED:
        done = [sc for sc in (1, 2, 3) if (key, m, sc) in have]
        cov.append(dict(dataset=lab, model=m, done=len(done), of=3))
for m in ("TiDE", "TSMixer", "XGBoost", "RSMix-H", "TFT"):
    done = [sc for sc in (1, 2, 3) if ("kula", m, sc) in have]
    cov.append(dict(dataset="Kula et al.", model=m, done=len(done), of=3))
with open(os.path.join(OUT, "coverage.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "model", "done", "of"])
    w.writeheader()
    w.writerows(cov)
tot = sum(c["done"] for c in cov)
alls = sum(c["of"] for c in cov)
by = {}
for c in cov:
    by.setdefault(c["dataset"], [0, 0])
    by[c["dataset"]][0] += c["done"]
    by[c["dataset"]][1] += c["of"]
lines.append(f"coverage {tot}/{alls} model-scenario results ({100 * tot / alls:.0f}%)")
lines += [f"  {d:18s} {a:3d}/{b:3d}" for d, (a, b) in by.items()]
open(os.path.join(OUT, "coverage.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(len(rows), "results ->", os.path.join(OUT, "master_R.csv"))
