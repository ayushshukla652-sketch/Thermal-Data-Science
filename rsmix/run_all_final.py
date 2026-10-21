"""
run_all_final.py - ONE command that runs every final RSMix experiment and
builds a publication-ready results folder.

Put in one folder:  rsmix_final.py, run_all_final.py, prob1.csv
                    (optional) dataset1_combined.csv, dataset2_combined.csv
                    (optional) baselines\\daily_*.csv  (your tuned TiDE/TSMixer/XGBoost)
Then:               python run_all_final.py
Quick smoke test:   python run_all_final.py --quick        (a few minutes)

The script is RESUMABLE: a step whose report.txt already exists is skipped,
so after any interruption just run the same command again.

Experiments (all with rsmix_final.py)
-------------------------------------
 K1  Kula, benchmark setting (forecast-day drivers known, as in the paper):
     baselines + RSMix-uniform (main) + ablations + variants, 5 seeds
 K2  Kula, realistic setting (drivers only up to midnight), same models
 K3  Kula, tanh + 15 epochs (fast variant) for RSMix-uniform and RSMix-H
 K4  Kula, robust Optuna tuning (200 trials / scenario, validation only)
     vs the defaults  -> robustness of the settings
 K5  Kula, test-blind selection curves (one setting at a time, validation
     only) -> sensitivity figure for the appendix
 D1  Melbourne D1 (server inlet air), realistic, 3 seeds
 D2  Melbourne D2 (server CPU temperature), realistic, 3 seeds
Then everything is aggregated into  FINAL_RESULTS/ :
     FINAL_REPORT.md, results_tables.xlsx, *.csv, *.png
"""
import argparse, glob, json, os, shutil, subprocess, sys, time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "rsmix_final.py")
RUNS = os.path.join(HERE, "final_runs")
OUT = os.path.join(HERE, "FINAL_RESULTS")

KULA_MODELS = ["SeasonalNaive", "RLinear", "DLinear", "RSMix-uniform", "RSMix-noPRS", "PRS-only",
               "RSMix", "RSMix-H", "RSMix-F", "Fourier-only"]
MEL_MODELS = ["SeasonalNaive", "RLinear", "DLinear", "RSMix-uniform", "RSMix-noPRS", "PRS-only",
              "RSMix-H", "RSMix-F"]

PAPER = {1: 0.132, 2: 0.132, 3: 0.127}
TUNED = {("TiDE", 1): 0.1155, ("TiDE", 2): 0.1152, ("TiDE", 3): 0.1074,
         ("TSMixer", 1): 0.1014, ("TSMixer", 2): 0.1110, ("TSMixer", 3): 0.1100,
         ("XGBoost", 1): 0.1050, ("XGBoost", 2): 0.1037, ("XGBoost", 3): 0.1064}
# earlier tuned results on the Melbourne files (our dc_temperature_forecast pipeline)
MEL_REF = {"D1": {1: ("RF", 0.1275), 2: ("RF/XGB", 0.1273), 3: ("XGBoost", 0.1259)},
           "D2": {1: ("RF", 0.2002), 2: ("RF", 0.2014), 3: ("RF", 0.2003)}}
SCEN = {1: "S1: 7 days, basic", 2: "S2: 7 days, + calendar", 3: "S3: 1 day, + calendar"}


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(HERE, "run_all_final.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except Exception:
        return os.cpu_count() or 4


def build_steps(q):
    seeds_k = ["0"] if q else ["0", "1", "2", "3", "4"]
    seeds_m = ["0"] if q else ["0", "1", "2"]
    quick_k = ["--scenarios", "3", "--epochs", "3"] if q else []
    quick_m = ["--scenarios", "3", "--epochs", "2", "--max_servers", "3",
               "--epoch_samples", "1000", "--ft_samples", "500"] if q else []
    kula = os.path.join(HERE, "prob1.csv")
    d1 = os.path.join(HERE, "dataset1_combined.csv")
    d2 = os.path.join(HERE, "dataset2_combined.csv")
    steps = []
    # long steps first so they overlap with the short ones
    # the two longest experiments run as ONE PROCESS PER SCENARIO, all at the same time
    if not q:
        for sc in ("1", "2", "3"):
            steps.append((f"K4_robust_tuning_s{sc}", [kula, "--protocol", "kula", "--scenarios", sc, "--tune", "200",
                                                      "--tune_robust", "--seeds", "0", "1", "2"], kula))
        for sc in ("1", "2", "3"):
            steps.append((f"K5_selection_curves_s{sc}", [kula, "--protocol", "kula", "--scenarios", sc, "--select",
                                                         "--seeds", *seeds_k], kula))
    else:   # tiny versions, to test the whole chain
        steps.append(("K4_robust_tuning_s3", [kula, "--protocol", "kula", "--scenarios", "3", "--tune", "2",
                                              "--tune_robust", "--seeds", "0", "--epochs", "3"], kula))
    steps += [
        ("D1_inlet_air", [d1, "--protocol", "ilager", "--models", *MEL_MODELS, "--seeds", *seeds_m, *quick_m], d1),
        ("D2_cpu", [d2, "--protocol", "ilager", "--models", *MEL_MODELS, "--seeds", *seeds_m, *quick_m], d2),
        ("K1_benchmark", [kula, "--protocol", "kula", "--models", *KULA_MODELS, "--seeds", *seeds_k, *quick_k], kula),
        ("K2_realistic", [kula, "--protocol", "kula", "--cov_mode", "past", "--models", *KULA_MODELS,
                          "--seeds", *seeds_k, *quick_k], kula),
        ("K3_tanh_fast", [kula, "--protocol", "kula", "--models", "RSMix-uniform", "RSMix-H", "--act", "tanh",
                          "--epochs", "3" if q else "15", "--seeds", *seeds_k] + (["--scenarios", "3"] if q else []), kula),
    ]
    return steps


_GPU_WORKERS = {"K1_benchmark": 3, "K2_realistic": 3, "K3_tanh_fast": 2, "K5_selection_curves": 2}  # others: 1
_CPU_WEIGHT = {"K4_robust_tuning": 2}     # sequential Optuna trials: a bigger share of threads


class _ByPrefix(dict):
    """Look settings up by experiment name, ignoring the _s1/_s2/_s3 suffix."""
    def get(self, name, default=None):
        for k, v in self.items():
            if name.startswith(k):
                return v
        return default


GPU_WORKERS = _ByPrefix(_GPU_WORKERS)
CPU_WEIGHT = _ByPrefix(_CPU_WEIGHT)


def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def run_steps(steps, max_parallel):
    os.makedirs(RUNS, exist_ok=True)
    ncore = cores()
    if max_parallel <= 0:
        max_parallel = len(steps)               # everything at once
    cuda = has_cuda()
    w = lambda n: (GPU_WORKERS.get(n, 1) if cuda else 1) * CPU_WEIGHT.get(n, 1)
    slots = sum(w(n) for n, _, _ in steps[:max_parallel]) or 1
    log(f"{len(steps)} experiment steps, up to {max_parallel} at once; {ncore} cores shared by "
        f"{slots} worker processes; GPU: {'yes' if cuda else 'no'}")
    pending = []
    for name, args, needed in steps:
        out = os.path.join(RUNS, name)
        if os.path.exists(os.path.join(out, "report.txt")):
            log(f"  skip {name}: already finished")
            continue
        if not os.path.exists(needed):
            log(f"  skip {name}: input file not found ({os.path.basename(needed)})")
            continue
        pending.append((name, args, out))
    running = []
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    while pending or running:
        while pending and len(running) < max_parallel:
            name, args, out = pending.pop(0)
            os.makedirs(out, exist_ok=True)
            gw = GPU_WORKERS.get(name, 1) if cuda else 1
            thr = max(1, ncore * w(name) // slots)  # this step's share of the cores
            cmd = [sys.executable, CODE, *args, "--max_threads", str(thr), "--gpu_workers", str(gw), "--out", out]
            lf = open(os.path.join(RUNS, name + ".log"), "w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=HERE, creationflags=flags)
            running.append((name, p, lf, time.time()))
            log(f"  start {name}  ({thr} threads, {gw} GPU worker(s))")
        time.sleep(20)
        for item in running[:]:
            name, p, lf, t0 = item
            if p.poll() is not None:
                lf.close(); running.remove(item)
                ok = p.returncode == 0 and os.path.exists(os.path.join(RUNS, name, "report.txt"))
                log(f"  {'done' if ok else 'FAILED'} {name} after {(time.time() - t0) / 60:.1f} min"
                    + ("" if ok else f" (see final_runs/{name}.log)"))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def step_dirs(name):
    """the finished folder(s) of one experiment: NAME or NAME_s1, NAME_s2, NAME_s3"""
    cands = [os.path.join(RUNS, name)] + sorted(glob.glob(os.path.join(RUNS, name + "_s*")))
    return [d for d in cands if os.path.exists(os.path.join(d, "kula_runs.csv"))]


def load(name, dirs=None):
    import pandas as pd
    dirs = dirs if dirs is not None else step_dirs(name)
    if not dirs:
        return None, None
    runs = pd.concat([pd.read_csv(os.path.join(d, "kula_runs.csv")) for d in dirs], ignore_index=True)
    dl = [pd.read_csv(os.path.join(d, "kula_daily.csv")) for d in dirs
          if os.path.exists(os.path.join(d, "kula_daily.csv"))]
    return runs, (pd.concat(dl, ignore_index=True) if dl else None)


def paired(daily, sc, a, b):
    from scipy import stats
    import numpy as np
    x = daily[(daily.scenario == sc) & (daily.model == a)].groupby("day").rmse.mean()
    y = daily[(daily.scenario == sc) & (daily.model == b)].groupby("day").rmse.mean()
    j = x.index.intersection(y.index)
    j = [d for d in j if not (np.isnan(x[d]) or np.isnan(y[d]))]
    if len(j) < 3:
        return float("nan"), 0, 0
    return float(stats.ttest_rel(x[j], y[j]).pvalue), int((x[j] < y[j]).sum()), len(j)


def mdtable(t):
    """Markdown table; falls back to plain text if 'tabulate' is not installed."""
    try:
        return t.to_markdown(index=False)
    except Exception:
        return "```\n" + t.to_string(index=False) + "\n```"


def summary(runs):
    return runs.groupby(["scenario", "model"]).agg(test=("test", "mean"), sd=("test", "std"),
                                                   mae=("mae", "mean"), params=("params", "first"),
                                                   seeds=("seed", "nunique"), sec=("sec", "mean")).reset_index()


def aggregate():
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    md, tables, find = [], {}, []
    md.append("# RSMix - final results\n")
    md.append(f"Generated {datetime.now():%Y-%m-%d %H:%M}. Test N-RMSE = mean of daily RMSE over the test days "
              "(Kula: 53 days; Melbourne: last 30% of days, normalised by the pre-validation sigma). "
              "Lower is better. All our models use default settings unless marked 'tuned'.\n")
    COLORS = {"RSMix-uniform": "#E4572E", "RSMix-noPRS": "#F2A541", "PRS-only": "#1C7293", "RLinear": "#9AA5B1",
              "DLinear": "#5B6B7C", "SeasonalNaive": "#C9D6E3", "RSMix-H": "#7B2D26", "RSMix-F": "#2F4B7C",
              "RSMix": "#B8B8B8", "Fourier-only": "#DDDDDD"}

    # ---------------- Kula: main table ----------------
    for name, title in (("K1_benchmark", "Kula, benchmark setting (forecast-day drivers known, as in the paper)"),
                        ("K2_realistic", "Kula, realistic setting (drivers known only up to midnight)")):
        runs, daily = load(name)
        if runs is None:
            continue
        s = summary(runs)
        rows = []
        for sc in sorted(s.scenario.unique()):
            g = s[s.scenario == sc].sort_values("test")
            tb_m, tb = min(((m, v) for (m, k), v in TUNED.items() if k == sc), key=lambda t: t[1])
            for _, r in g.iterrows():
                p, wins, n = paired(daily, sc, "RSMix-uniform", r.model) if r.model != "RSMix-uniform" else (np.nan, 0, 0)
                rows.append({"Scenario": SCEN[sc], "Model": r.model, "Test N-RMSE": round(r.test, 4),
                             "SD (seeds)": round(r.sd, 4) if r.seeds > 1 else np.nan,
                             "vs paper %": round(100 * (r.test / PAPER[sc] - 1), 1),
                             f"vs tuned best %": round(100 * (r.test / tb - 1), 1),
                             "RSMix-uniform vs this: paired p": round(p, 4) if p == p else np.nan,
                             "RSMix wins (days)": f"{wins}/{n}" if n else "", "Params": int(r.params)})
        t = pd.DataFrame(rows); tables[name] = t
        md.append(f"\n## {title}\n")
        md.append("Paper best: S1 0.132, S2 0.132, S3 0.127. Our earlier Optuna-tuned best: "
                  "S1 0.1014 (TSMixer), S2 0.1037 (XGBoost), S3 0.1064 (XGBoost).\n")
        md.append(mdtable(t))
        main = s[s.model == "RSMix-uniform"].set_index("scenario").test
        for sc, v in main.items():
            tb = min(v2 for (m, k), v2 in TUNED.items() if k == sc)
            find.append(f"{name} {SCEN[sc]}: RSMix {v:.4f} = {100 * (v / PAPER[sc] - 1):+.1f}% vs paper best, "
                        f"{100 * (v / tb - 1):+.1f}% vs our tuned best.")
        # figure
        fig, ax = plt.subplots(figsize=(10, 4.5))
        models = [m for m in ["SeasonalNaive", "DLinear", "RLinear", "Fourier-only", "PRS-only", "RSMix-noPRS",
                              "RSMix-F", "RSMix-H", "RSMix-uniform"] if m in set(s.model)]
        x = np.arange(len(s.scenario.unique())); w = 0.8 / (len(models) + 2)
        scs = sorted(s.scenario.unique())
        ax.bar(x - w * (len(models) + 1) / 2, [PAPER[k] for k in scs], w, color="#444444", label="Paper best")
        ax.bar(x - w * (len(models) - 1) / 2, [min(v for (m, k2), v in TUNED.items() if k2 == k) for k in scs], w,
               color="#2F4B7C", alpha=0.5, label="Our tuned best")
        for i, m in enumerate(models):
            vals = [s[(s.scenario == k) & (s.model == m)].test.mean() for k in scs]
            ax.bar(x - w * (len(models) - 3) / 2 + i * w, vals, w, color=COLORS.get(m, "#999"), label=m)
        ax.set_xticks(x, [SCEN[k] for k in scs]); ax.set_ylabel("Test N-RMSE"); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_{name}.png"), dpi=200); plt.close(fig)

    # ---------------- Kula: variants (tanh/fast) ----------------
    runs, _ = load("K3_tanh_fast")
    base, _ = load("K1_benchmark")
    if runs is not None:
        s = summary(runs)
        md.append("\n## Kula, fast variant (tanh activation, max 15 epochs)\n")
        rows = []
        for _, r in s.iterrows():
            ref = base[(base.scenario == r.scenario) & (base.model == r.model)].test.mean() if base is not None else np.nan
            rows.append({"Scenario": SCEN[r.scenario], "Model": r.model + " (tanh, 15 ep)",
                         "Test N-RMSE": round(r.test, 4), "Default-settings N-RMSE": round(ref, 4),
                         "Change %": round(100 * (r.test / ref - 1), 1) if ref == ref else np.nan,
                         "Seconds per run": round(r.sec, 1)})
        t = pd.DataFrame(rows); tables["K3_tanh_fast"] = t
        md.append(mdtable(t))

    # ---------------- tuning robustness ----------------
    tdirs = step_dirs("K4_robust_tuning")
    if not tdirs and os.path.exists(os.path.join(HERE, "results_tuned_v9", "kula_runs.csv")):
        tdirs = [os.path.join(HERE, "results_tuned_v9")]          # your earlier v9 run, if present
    if tdirs:
        runs, daily = load(None, tdirs)
        s = summary(runs)
        rows = []
        for sc in sorted(s.scenario.unique()):
            d = s[(s.scenario == sc) & (s.model == "RSMix-uniform")].test.mean()
            t_ = s[(s.scenario == sc) & (s.model == "RSMix-tuned")].test.mean()
            n_ = s[(s.scenario == sc) & (s.model == "RSMix-noPRS-tuned")].test.mean()
            p1, _, _ = paired(daily, sc, "RSMix-tuned", "RSMix-uniform")
            p2, _, _ = paired(daily, sc, "RSMix-tuned", "RSMix-noPRS-tuned")
            rows.append({"Scenario": SCEN[sc], "Default": round(d, 4), "Robust-tuned (200 trials)": round(t_, 4),
                         "Tuned vs default %": round(100 * (t_ / d - 1), 1), "p (tuned vs default)": round(p1, 4),
                         "Tuned without physics": round(n_, 4), "p (physics, tuned)": round(p2, 4)})
        t = pd.DataFrame(rows); tables["K4_tuning"] = t
        md.append("\n## Robustness of the settings: 200-trial robust tuning vs defaults\n")
        md.append("Selection on validation only: early stopping on the 7 days before validation, trials scored by "
                  "walking through the 14 validation days with daily retraining, 2 seeds per trial.\n")
        md.append(mdtable(t))
        find.append(f"Tuning: mean default {t.Default.mean():.4f} vs tuned {t['Robust-tuned (200 trials)'].mean():.4f}.")
        for d in tdirs:
            for f in glob.glob(os.path.join(d, "best_*.json")):
                shutil.copy(f, OUT)

    # ---------------- selection curves ----------------
    sdirs = [d for d in [os.path.join(RUNS, "K5_selection_curves")] +
             sorted(glob.glob(os.path.join(RUNS, "K5_selection_curves_s*"))) if os.path.isdir(d)]
    if sdirs:
        for sdir in sdirs:
            for f in glob.glob(os.path.join(sdir, "*.png")) + glob.glob(os.path.join(sdir, "selected_s*.json")):
                shutil.copy(f, OUT)
        md.append("\n## Sensitivity (validation-only curves, one setting at a time)\n")
        md.append("See selection_curves_s1/2/3.png and learning_curve_s*.png; chosen settings in selected_s*.json.\n")
        runs, daily = load("K5_selection_curves")
        if runs is not None:
            s = summary(runs)
            t = s[s.model.isin(["RSMix-tuned", "RSMix-uniform", "RSMix-noPRS-tuned"])][["scenario", "model", "test", "sd"]]
            tables["K5_selection_test"] = t
            md.append(mdtable(t.round(4)))

    # ---------------- Melbourne ----------------
    for name, key, title in (("D1_inlet_air", "D1", "Melbourne D1: server inlet air (76 servers, realistic)"),
                             ("D2_cpu", "D2", "Melbourne D2: server CPU temperature (64 servers, realistic)")):
        runs, daily = load(name)
        if runs is None:
            continue
        s = summary(runs)
        rows = []
        for sc in sorted(s.scenario.unique()):
            ref_m, ref = MEL_REF[key][sc]
            for _, r in s[s.scenario == sc].sort_values("test").iterrows():
                p, wins, n = paired(daily, sc, "RSMix-uniform", r.model) if r.model != "RSMix-uniform" else (np.nan, 0, 0)
                rows.append({"Scenario": SCEN[sc], "Model": r.model, "Test N-RMSE": round(r.test, 4),
                             "SD": round(r.sd, 4) if r.seeds > 1 else np.nan, "MAE (deg C)": round(r.mae, 3),
                             f"vs earlier tuned {ref_m} ({ref}) %": round(100 * (r.test / ref - 1), 1),
                             "RSMix-uniform vs this: paired p": round(p, 4) if p == p else np.nan,
                             "Params": int(r.params)})
        t = pd.DataFrame(rows); tables[name] = t
        md.append(f"\n## {title}\n")
        md.append(mdtable(t))
        best = s.sort_values("test").groupby("scenario").first()
        for sc, r in best.iterrows():
            find.append(f"{key} {SCEN[sc]}: best model {r.model} {r.test:.4f} "
                        f"(earlier tuned {MEL_REF[key][sc][0]} {MEL_REF[key][sc][1]}).")

    # ---------------- physics effect across datasets ----------------
    eff = []
    for name, lab in (("K1_benchmark", "Kula (benchmark)"), ("K2_realistic", "Kula (realistic)"),
                      ("D1_inlet_air", "D1 inlet air"), ("D2_cpu", "D2 CPU")):
        runs, daily = load(name)
        if runs is None:
            continue
        s = summary(runs)
        for sc in sorted(s.scenario.unique()):
            a = s[(s.scenario == sc) & (s.model == "RSMix-uniform")].test.mean()
            b = s[(s.scenario == sc) & (s.model == "RSMix-noPRS")].test.mean()
            if a == a and b == b:
                p, _, _ = paired(daily, sc, "RSMix-uniform", "RSMix-noPRS")
                eff.append({"Dataset": lab, "Scenario": f"S{sc}", "With physics": round(a, 4),
                            "Without physics": round(b, 4), "Gain from physics %": round(100 * (b / a - 1), 1),
                            "paired p": round(p, 4)})
    if eff:
        t = pd.DataFrame(eff); tables["physics_effect"] = t
        md.append("\n## Contribution of the physics (PRS) expert on every dataset\n")
        md.append("Positive gain = removing the physics expert makes the error worse.\n")
        md.append(mdtable(t))
        fig, ax = plt.subplots(figsize=(9, 4))
        labs = [f"{r['Dataset']}\n{r['Scenario']}" for _, r in t.iterrows()]
        cols = ["#E4572E" if v > 0 else "#2F4B7C" for v in t["Gain from physics %"]]
        ax.bar(range(len(t)), t["Gain from physics %"], color=cols)
        for i, (v, p) in enumerate(zip(t["Gain from physics %"], t["paired p"])):
            ax.text(i, v + (0.4 if v >= 0 else -1.2), f"{v:+.1f}%\np={p:.3f}", ha="center", fontsize=7)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(t)), labs, fontsize=7); ax.set_ylabel("% error increase without physics")
        ax.set_title("Where the physics expert helps", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_physics_effect.png"), dpi=200); plt.close(fig)

    # ---------------- baselines (optional paired tests vs tuned models) ----------------
    bdir = os.path.join(HERE, "baselines")
    runs, daily = load("K1_benchmark")
    if os.path.isdir(bdir) and daily is not None:
        import re
        rows = []
        for f in glob.glob(os.path.join(bdir, "**", "*.csv"), recursive=True):
            nm = os.path.basename(f).lower()
            mm = re.search(r"(tide|tsmixer|xgboost)", nm); ss = re.search(r"s(?:cenario)?_?([123])", nm)
            if not (mm and ss):
                continue
            x = pd.read_csv(f)
            col = "n_rmse" if "n_rmse" in x.columns else ("rmse" if "rmse" in x.columns else None)
            if col is None or "day" not in x.columns:
                continue
            sc = int(ss.group(1))
            x["day"] = pd.to_datetime(x["day"]).dt.strftime("%Y-%m-%d")
            ser = x.groupby("day")[col].mean()
            rs = daily[(daily.scenario == sc) & (daily.model == "RSMix-uniform")].groupby("day").rmse.mean()
            j = rs.index.intersection(ser.index)
            if len(j) > 2:
                from scipy import stats
                rows.append({"Scenario": SCEN[sc], "Tuned model": mm.group(1), "RSMix": round(rs[j].mean(), 4),
                             "Tuned": round(ser[j].mean(), 4), "paired p": round(stats.ttest_rel(rs[j], ser[j]).pvalue, 4),
                             "RSMix better on days": f"{int((rs[j] < ser[j]).sum())}/{len(j)}"})
        if rows:
            t = pd.DataFrame(rows); tables["vs_tuned_daily"] = t
            md.append("\n## Day-by-day comparison with our tuned TiDE / TSMixer / XGBoost\n")
            md.append(mdtable(t))

    # ---------------- write ----------------
    md.insert(2, "\n## Key findings (auto-generated)\n\n" + "\n".join(f"- {x}" for x in find) + "\n")
    with open(os.path.join(OUT, "FINAL_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    for k, t in tables.items():
        t.to_csv(os.path.join(OUT, f"table_{k}.csv"), index=False)
    try:
        with pd.ExcelWriter(os.path.join(OUT, "results_tables.xlsx")) as xw:
            for k, t in tables.items():
                t.to_excel(xw, sheet_name=k[:31], index=False)
    except Exception as e:
        log(f"(Excel skipped: {e})")
    log(f"Results written to {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (a few minutes)")
    ap.add_argument("--parallel", type=int, default=0,
                    help="experiments run at the same time (default 0 = all at once)")
    ap.add_argument("--aggregate_only", action="store_true", help="only rebuild FINAL_RESULTS from finished runs")
    a = ap.parse_args()
    global RUNS, OUT
    if a.quick:
        RUNS, OUT = os.path.join(HERE, "final_runs_quick"), os.path.join(HERE, "FINAL_RESULTS_quick")
    if not os.path.exists(CODE):
        sys.exit("rsmix_final.py must be in the same folder as run_all_final.py")
    t0 = time.time()
    log("=" * 70)
    log(f"RSMix final pipeline {'(QUICK TEST)' if a.quick else ''} started")
    if not a.aggregate_only:
        run_steps(build_steps(a.quick), a.parallel)
    aggregate()
    log(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h")
    with open(os.path.join(HERE, "FINAL_STATUS.txt"), "w") as f:
        f.write(f"DONE {datetime.now():%Y-%m-%d %H:%M}\n")


if __name__ == "__main__":
    main()
