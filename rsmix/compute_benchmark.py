"""
compute_benchmark.py - fair accuracy / time / resource comparison of ALL methods
=================================================================================
Every method is run ALONE (one at a time, nothing else running), on the same
machine, with the same Kula protocol (forecast at midnight, 96 steps,
retrained/updated every day), and the script records for each method and
scenario:

  * accuracy      test N-RMSE on the measured days (+ full 53-day value
                  from FINAL_RESULTS / your tuned runs for reference)
  * time          full daily-retraining protocol time (53 days), time per
                  daily update, and pure forecast latency (one forecast)
  * resources     parameters, peak GPU memory, peak process RAM
  * tuning cost   total Optuna search time (from your *_trials.csv files)

Methods
  ours       RSMix-uniform, RSMix-H, RSMix-F, PRS-only     (rsmix_final.py)
  baselines  RLinear, DLinear, SeasonalNaive               (rsmix_final.py)
  tuned      TiDE, TSMixer, XGBoost with YOUR best Optuna settings
             (cuda_opt_code_val.py + best_<model>_s<scenario>.json)

Usage (in the project folder, with nothing else running):
  python compute_benchmark.py --quick             # 5-10 min check
  python compute_benchmark.py                     # full benchmark
  python compute_benchmark.py --tuned_dir results_cuda_longval
Options: --days N   number of test days timed for TiDE/TSMixer/XGBoost
                    (each day is a full refit; total time = per-day x 53)
         --skip_tuned   only our models and the linear baselines
Output: COMPUTE_RESULTS/  compute_table.csv, COMPUTE_REPORT.md,
        fig_accuracy_vs_time.png, fig_time_bars.png
"""
import argparse, gc, glob, importlib.util, json, math, os, sys, time, traceback
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "COMPUTE_RESULTS")
SCEN = {1: "S1: 7 days, basic", 2: "S2: 7 days, + calendar", 3: "S3: 1 day, + calendar"}
OURS = ["RSMix-uniform", "RSMix-H", "RSMix-F", "PRS-only", "RLinear", "DLinear", "SeasonalNaive"]
TUNED_NAMES = {"tide": "TiDE (tuned)", "tsmixer": "TSMixer (tuned)", "xgboost": "XGBoost (tuned)"}
# full 53-day test N-RMSE of your tuned models (100 Optuna trials, 14-day validation)
TUNED_REF = {("tide", 1): 0.1155, ("tide", 2): 0.1152, ("tide", 3): 0.1074,
             ("tsmixer", 1): 0.1014, ("tsmixer", 2): 0.1110, ("tsmixer", 3): 0.1100,
             ("xgboost", 1): 0.1050, ("xgboost", 2): 0.1037, ("xgboost", 3): 0.1064}
PAPER = {1: 0.132, 2: 0.132, 3: 0.127}


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "compute_benchmark.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        return float("nan")


def gpu_reset():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb():
    import torch
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0


def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Our models: full 53-day protocol through rsmix_final.py, in this process
# ---------------------------------------------------------------------------
def bench_ours(r, kula, scenarios, models, quick):
    import pandas as pd
    import torch
    rows = []
    tmp = os.path.join(OUT, "_ours_runs")
    for sc in scenarios:
        L = {1: 672, 2: 672, 3: 96}[sc]
        n_cov = 5 if sc == 1 else 10
        subs = [l for l in (96, 192, 384, 672) if l <= L]
        for m in models:
            out = os.path.join(tmp, f"{m}_s{sc}")
            argv = ["rsmix_final.py", kula, "--protocol", "kula", "--models", m, "--seeds", "0",
                    "--scenarios", str(sc), "--out", out] + (["--epochs", "3"] if quick else [])
            gc.collect(); gpu_reset()
            ram0 = rss_mb()
            old = sys.argv
            sys.argv = argv
            t0 = time.perf_counter()
            try:
                r.main()
            finally:
                sys.argv = old
            sync()
            wall = time.perf_counter() - t0
            runs = pd.read_csv(os.path.join(out, "kula_runs.csv"))
            row = runs.iloc[0]
            # pure forecast latency: one forecast (batch of 1), after warm-up
            dev = r.DEVICE
            model = r.build_model(m, L, 96, 96, n_cov, subs).to(dev).eval()
            y = torch.randn(1, L, device=dev); x = torch.randn(1, L, n_cov, device=dev)
            fx = torch.randn(1, 96, n_cov, device=dev)
            with torch.inference_mode():
                for _ in range(20):
                    model(y, x, fx)
                sync(); t1 = time.perf_counter()
                for _ in range(200):
                    model(y, x, fx)
                sync()
            lat_ms = (time.perf_counter() - t1) / 200 * 1000
            rows.append(dict(method=m, family="ours" if m.startswith(("RSMix", "PRS")) else "baseline",
                             scenario=sc, test_nrmse_measured=float(row["test"]), days_measured=53,
                             protocol_53d_s=float(row["sec"]), per_day_update_s=float("nan"),
                             wall_incl_startup_s=wall, latency_ms=lat_ms, params=int(row["params"]),
                             gpu_peak_mb=gpu_peak_mb(), ram_mb=max(rss_mb(), ram0),
                             tuning_s=0.0, note="default settings, no tuning"))
            log(f"  {m:14s} S{sc}: 53-day protocol {row['sec']:.1f} s, forecast {lat_ms:.2f} ms, "
                f"{int(row['params'])} params, N-RMSE {row['test']:.4f}")
    return rows


# ---------------------------------------------------------------------------
# Tuned TiDE / TSMixer / XGBoost through YOUR cuda_opt_code_val.py
# ---------------------------------------------------------------------------
def find_best_json(tuned_dir, model, sc):
    pats = [os.path.join(tuned_dir, "**", f"best_{model}_s{sc}.json")] if tuned_dir else \
           [os.path.join(HERE, "**", f"best_{model}_s{sc}.json")]
    hits = [h for p in pats for h in glob.glob(p, recursive=True)
            if "COMPUTE_RESULTS" not in h and "old_versions" not in h]
    if not hits:
        return None, None
    best = max(hits, key=os.path.getmtime)
    with open(best) as f:
        js = json.load(f)
    return js.get("params", js), best


def tuning_cost_s(json_path, model, sc):
    import pandas as pd
    d = os.path.dirname(json_path)
    f = os.path.join(d, f"{model}_s{sc}_trials.csv")
    if not os.path.exists(f):
        return float("nan")
    t = pd.read_csv(f)
    if "duration" in t.columns:
        return float(pd.to_timedelta(t["duration"]).dt.total_seconds().sum())
    if {"datetime_start", "datetime_complete"} <= set(t.columns):
        return float((pd.to_datetime(t.datetime_complete) - pd.to_datetime(t.datetime_start)).dt.total_seconds().sum())
    return float("nan")


def count_params(dm):
    try:
        return int(sum(p.numel() for p in dm.model.parameters()))
    except Exception:
        pass
    try:   # XGBoost: number of trees x leaves is the closest analogue
        boosters = [est.get_booster() for est in getattr(dm.model, "estimators_", [dm.model])]
        return int(sum(len(b.get_dump()) for b in boosters))
    except Exception:
        return -1


def bench_tuned(bc, scenarios, days, tuned_dir):
    import numpy as np
    import pandas as pd
    rows = []
    df = bc.load_data(bc.find_file("prob1.csv"))
    test_days = pd.date_range(bc.TEST_START, bc.TEST_END, freq="D")
    for sc in scenarios:
        target, covs, lookback = bc.prepare_series(df, sc)
        for model in ("xgboost", "tsmixer", "tide"):
            params, path = find_best_json(tuned_dir, model, sc)
            if params is None:
                log(f"  {TUNED_NAMES[model]} S{sc}: no best_{model}_s{sc}.json found - skipped")
                continue
            log(f"  {TUNED_NAMES[model]} S{sc}: settings from {os.path.relpath(path, HERE)}")
            gc.collect(); gpu_reset()
            ram0 = rss_mb()
            per_day, errs = [], []
            for day in test_days:
                if len(per_day) >= days:
                    break
                sync(); t0 = time.perf_counter()
                yp, yt = bc.fit_predict_one(model_name=model, params=params, target=target, covs=covs,
                                            train_end=day, forecast_start=day, lookback=lookback)
                sync()
                if yp is None:
                    continue
                per_day.append(time.perf_counter() - t0)
                errs.append(math.sqrt(float(np.mean((yp - yt) ** 2))))
            if not per_day:
                continue
            # one more fit to measure the model size and the pure forecast latency
            from darts.dataprocessing.transformers import Scaler
            from sklearn.preprocessing import StandardScaler
            day = test_days[0]
            train = target.drop_after(day)
            if model in bc.NEURAL_MODELS:
                ts = Scaler(StandardScaler()); cs = Scaler(StandardScaler())
                tr = ts.fit_transform(train); cs.fit(covs.drop_after(day)); cv = cs.transform(covs)
                dm = bc.build_tide(params, lookback) if model == "tide" else bc.build_tsmixer(params, lookback)
                dm.fit(tr, future_covariates=cv)
                def pred():
                    try:
                        return dm.predict(bc.HORIZON, series=tr, future_covariates=cv, verbose=False)
                    except TypeError:            # older darts without the verbose argument
                        return dm.predict(bc.HORIZON, series=tr, future_covariates=cv)
            else:
                dm = bc.build_xgboost(params, lookback)
                dm.fit(train, future_covariates=covs)
                pred = lambda: dm.predict(bc.HORIZON, series=train, future_covariates=covs)
            for _ in range(3):
                pred()
            sync(); t1 = time.perf_counter()
            for _ in range(20):
                pred()
            sync()
            lat_ms = (time.perf_counter() - t1) / 20 * 1000
            pd_s = float(np.mean(per_day))
            rows.append(dict(method=TUNED_NAMES[model], family="tuned deep/tree", scenario=sc,
                             test_nrmse_measured=float(np.mean(errs)), days_measured=len(per_day),
                             protocol_53d_s=pd_s * 53, per_day_update_s=pd_s,
                             wall_incl_startup_s=float(sum(per_day)), latency_ms=lat_ms, params=count_params(dm),
                             gpu_peak_mb=gpu_peak_mb(), ram_mb=max(rss_mb(), ram0),
                             tuning_s=tuning_cost_s(path, model, sc),
                             note=f"full refit every day; 53-day time = {len(per_day)} measured days x 53"))
            log(f"  {TUNED_NAMES[model]:16s} S{sc}: {pd_s:.1f} s per daily refit -> 53 days about "
                f"{pd_s * 53 / 60:.1f} min, forecast {lat_ms:.1f} ms")
            del dm; gc.collect()
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def report(rows):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.DataFrame(rows)
    # reference accuracy: full 53-day values
    def ref(r):
        if r.family == "tuned deep/tree":
            key = {"TiDE (tuned)": "tide", "TSMixer (tuned)": "tsmixer", "XGBoost (tuned)": "xgboost"}[r.method]
            return TUNED_REF[(key, r.scenario)]
        return r.test_nrmse_measured
    t["test_nrmse_53d"] = t.apply(ref, axis=1)
    t["vs_paper_pct"] = [100 * (v / PAPER[s] - 1) for v, s in zip(t.test_nrmse_53d, t.scenario)]
    t.to_csv(os.path.join(OUT, "compute_table.csv"), index=False)

    md = ["# Compute benchmark: accuracy, time and resources\n",
          f"Generated {datetime.now():%Y-%m-%d %H:%M}. Every method ran ALONE on the same machine, "
          "with the same Kula protocol (one 96-step forecast per day, retrained or updated daily). "
          "N-RMSE: lower is better (full 53 test days). Times in seconds unless stated.\n"]
    for sc in sorted(t.scenario.unique()):
        g = t[t.scenario == sc].sort_values("test_nrmse_53d")
        show = pd.DataFrame({
            "Method": g.method, "Test N-RMSE": g.test_nrmse_53d.round(4), "vs paper %": g.vs_paper_pct.round(1),
            "53-day protocol (min)": (g.protocol_53d_s / 60).round(2),
            "Forecast latency (ms)": g.latency_ms.round(2), "Parameters": g.params,
            "Peak GPU (MB)": g.gpu_peak_mb.round(0),
            "Tuning cost (min)": (g.tuning_s / 60).round(1)})
        md.append(f"\n## {SCEN[sc]}  (paper best {PAPER[sc]})\n")
        try:
            md.append(show.to_markdown(index=False))
        except Exception:
            md.append("```\n" + show.to_string(index=False) + "\n```")
    # headline ratios
    md.append("\n## Speed ratios (53-day protocol time, per scenario)\n")
    for sc in sorted(t.scenario.unique()):
        g = t[t.scenario == sc].set_index("method")
        if "RSMix-H" in g.index:
            base = g.loc["RSMix-H", "protocol_53d_s"]
            parts = [f"{m}: {g.loc[m, 'protocol_53d_s'] / base:.1f}x" for m in g.index
                     if m != "RSMix-H" and g.loc[m, "protocol_53d_s"] > 0]
            md.append(f"- {SCEN[sc]}: relative to RSMix-H -> " + ", ".join(parts))
    with open(os.path.join(OUT, "COMPUTE_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # figure 1: accuracy vs time (log scale)
    col = {"ours": "#E4572E", "baseline": "#9AA5B1", "tuned deep/tree": "#2F4B7C"}
    scs = sorted(t.scenario.unique())
    fig, axs = plt.subplots(1, len(scs), figsize=(5.2 * len(scs), 4.2), squeeze=False)
    for ax, sc in zip(axs[0], scs):
        g = t[(t.scenario == sc) & (t.method != "SeasonalNaive")]
        for _, r in g.iterrows():
            ax.scatter(max(r.protocol_53d_s, 0.1), r.test_nrmse_53d, s=60, color=col[r.family], zorder=3)
            ax.annotate(r.method.replace(" (tuned)", "*"), (max(r.protocol_53d_s, 0.1), r.test_nrmse_53d),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.axhline(PAPER[sc], ls="--", color="#444", lw=1)
        ax.text(0.02, PAPER[sc], "paper best", transform=ax.get_yaxis_transform(), fontsize=7, va="bottom")
        ax.set_xscale("log"); ax.set_xlabel("53-day protocol time (s, log)"); ax.set_ylabel("Test N-RMSE")
        ax.set_title(SCEN[sc], fontsize=10); ax.grid(alpha=0.3)
    axs[0][0].scatter([], [], color=col["ours"], label="ours"); axs[0][0].scatter([], [], color=col["baseline"], label="linear baselines")
    axs[0][0].scatter([], [], color=col["tuned deep/tree"], label="tuned TiDE / TSMixer / XGBoost (*)")
    axs[0][0].legend(fontsize=7, loc="center right")
    fig.suptitle("Accuracy vs. compute (lower-left is better)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_accuracy_vs_time.png"), dpi=200); plt.close(fig)

    # figure 2: time bars incl. tuning
    g = t.groupby("method").agg(protocol=("protocol_53d_s", "mean"), tuning=("tuning_s", "mean")).fillna(0)
    g = g.sort_values("protocol")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(g) + 1.2))
    ax.barh(g.index, g.protocol / 60, color="#E4572E", label="53-day protocol (train + daily updates)")
    ax.barh(g.index, g.tuning / 60, left=g.protocol / 60, color="#9AA5B1", label="hyper-parameter tuning")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("minutes (mean over scenarios, log scale)")
    ax.legend(fontsize=8); ax.set_title("Total compute per method", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_bars.png"), dpi=200); plt.close(fig)
    log(f"Wrote {OUT}: COMPUTE_REPORT.md, compute_table.csv, fig_accuracy_vs_time.png, fig_time_bars.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short check: S3 only, few epochs, 2 refit days")
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--days", type=int, default=10, help="refit days timed for TiDE/TSMixer/XGBoost")
    ap.add_argument("--tuned_dir", help="folder with best_<model>_s<sc>.json (default: search here)")
    ap.add_argument("--bench_code", default="cuda_opt_code_val.py")
    ap.add_argument("--skip_tuned", action="store_true")
    ap.add_argument("--models", nargs="+", default=OURS)
    a = ap.parse_args()
    scen = [3] if a.quick else a.scenarios
    days = 2 if a.quick else a.days
    os.chdir(HERE)
    log("=" * 60)
    log(f"Compute benchmark started (scenarios {scen}); run with NOTHING else on the machine")
    import torch
    log(f"Hardware: {os.cpu_count()} logical CPUs, GPU: "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    rows = []
    r = load_module(os.path.join(HERE, "rsmix_final.py"), "rsmix_final")
    log("Our models and linear baselines (full 53-day protocol each):")
    rows += bench_ours(r, os.path.join(HERE, "prob1.csv"), scen, a.models, a.quick)
    if not a.skip_tuned:
        bpath = os.path.join(HERE, a.bench_code)
        if not os.path.exists(bpath):
            log(f"{a.bench_code} not found - tuned models skipped")
        else:
            try:
                bc = load_module(bpath, "bench_code")
                log(f"Tuned models ({days} refit days timed per scenario, scaled to 53):")
                rows += bench_tuned(bc, scen, days, a.tuned_dir)
            except Exception:
                log("Tuned-model benchmark failed:\n" + traceback.format_exc())
    report(rows)
    log("DONE")


if __name__ == "__main__":
    main()
