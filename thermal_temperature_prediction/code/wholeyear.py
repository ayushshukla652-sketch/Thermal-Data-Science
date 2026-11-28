"""Whole-year walk-forward test (21 Nov 2026).
Why: the standard benchmark (Kula protocol, test_frac 0.2) scores only the LAST 20 % of each record
(Marconi A2: 23 Oct - 30 Dec 2019, 69 days), so most of the year is never tested. Here every complete day from
`start` to the end of the record is forecast and scored, with the same models and the same code as benchmark_all.py.

Protocol (per data set, mode and scenario):
  * test days  = every complete day (same rule as rsmix_final.load_series) from `start` on (A2: 1 Mar 2019 ->)
  * validation = the 14 complete days before `start` (only RSMix-type models use it, for early stopping)
  * scaling    = target mean/sd and driver mean/sd from data BEFORE the new validation period only (strictly causal)
  * settings   = each model's tuned settings from the standard benchmark, kept fixed (no re-tuning). They were tuned on
                 the original validation days (A2: 24 Aug - 22 Oct 2019), which now lie inside the test period: the report
                 therefore also gives every score with those days excluded.
  * refit      = every `refit` days (default 28) with all data up to that day (trees from scratch, neural nets warm-started,
                 RSMix fine-tuned daily as in the benchmark); 1 seed (0)
  * references = Persistence (last value held for 24 h) and SeasonalNaive (yesterday's profile)

Usage (detached, via WMI + pythonw, see memory runs-detached):
  pythonw wholeyear.py lane=gpu threads=1 gpu_frac=0.45 jobs=a2:future,a2:past
  pythonw wholeyear.py lane=cpu threads=3 jobs=a2:future,a2:past
Output: wholeyear_<ds>_<mode>/cache/S<sc>_<model>.pkl (resumable), wholeyear_<ds>_<mode>/wholeyear_<lane>.log"""
import os, sys

ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
LANE, TH = ARGS.get("lane", "cpu"), ARGS.get("threads", "2")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[v] = TH                       # sklearn/LightGBM use n_jobs=-1: this caps them (CPU must stay < 90 %)
os.environ["BENCH_NJOBS"] = TH               # 21 Nov: XGBoost on CPU ignores the OMP cap -> explicit n_jobs
os.environ["CUDA_VISIBLE_DEVICES"] = "0" if LANE == "gpu" else "-1"
import time, pickle, argparse, traceback, shutil
import numpy as np, pandas as pd
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
_me = psutil.Process()
_me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)   # lane=arima runs in WSL (Linux)
if LANE in ("cpu", "m100cpu"):
    import fliess_forecaster as F            # pins to cores 20-23 on import: undo, threads are capped instead
    _me.cpu_affinity(list(range(psutil.cpu_count())))
import benchmark_all as B
import torch

torch.set_num_threads(int(TH))
if LANE == "gpu" and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(ARGS.get("gpu_frac", 0.45)))   # the user's own GPU job runs too
H = 96
REFIT = int(ARGS.get("refit", 28))
DS = {"a2": dict(csv="a2_outlet_15min.csv", target="T_outlet", vd=60, start="2019-03-01",
                 bench={"future": "bench_a2", "past": "bench_a2_past"},
                 fsf={"future": "bench_fsf_a2", "past": "bench_fsf_a2_past"},
                 extra=["bench_fourier_a2", "bench_fourierL_a2"]),
      # 21 Nov night: Marconi100 (record Mar 2020 - Sep 2022 with gaps); walk-forward from 1 Sep 2020 (~2 years scored).
      # Tuned settings are spread over the main M100 run (m100_fast) and the later redo folders; first match wins.
      "m100": dict(csv="m100_racks_15min.csv", target="T_inlet", vd=14, start="2020-09-01",
                   bench={"future": ["bench_m100_tide", "bench_m100_extra", os.path.join("..", "m100_fast", "bench_m100")],
                          "past": ["bench_m100_past"]},
                   fsf={"future": "bench_fsf_m100", "past": "bench_fsf_m100_past"},
                   extra=["bench_fourier_m100", "bench_fourierL_m100"])}
LANES = {"gpu": ["RSMix-CPL", "XGBoost", "TSMixer", "TiDE", "RSMix-H"],
         "cpu": ["Persistence", "SeasonalNaive", "FSF", "FSF-0", "FSF-planned", "LightGBM", "RF",
                 "Fourier-only", "Fourier-learned"],
         "arima": ["AutoARIMA"],   # 21 Nov: Windows Application Control blocks statsforecast -> runs in WSL
         # 21 Nov night: Marconi100 on CPU only (the GPU is promised back to the user's other project)
         "m100cpu": ["Persistence", "SeasonalNaive", "FSF", "FSF-0", "DLinear", "AR", "LightGBM", "XGBoost", "RF",
                     "Fourier-only", "RSMix-CPL"]}
PAST_SET = {"Persistence", "SeasonalNaive", "FSF", "FSF-0", "AutoARIMA", "LightGBM", "RF", "XGBoost", "TiDE",
            "RSMix-CPL"}                     # the models of the realistic (past-data-only) benchmark
NO_DRIVERS = {"Persistence", "SeasonalNaive", "AutoARIMA"}   # identical in both modes: copied, not rerun
LOGF = None


def log(msg):
    line = time.strftime("[%d %b %H:%M:%S] ") + msg
    print(line, flush=True)
    if LOGF:
        with open(LOGF, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def tuned_hp(cfg, mode, sc, m):
    b = cfg["bench"][mode]
    for d in (b if isinstance(b, list) else [b]) + cfg["extra"]:
        p = os.path.join(HERE, d, "checkpoints", f"S{sc}_{m}_tuned.pkl")
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)[0], d
    return None, None


def fsf_hp(key, cfg, mode, sc, variant):
    if variant == "full":
        with open(os.path.join(HERE, cfg["fsf"][mode], "cache", f"S{sc}_FSF.pkl"), "rb") as f:
            hp = pickle.load(f)["best_hp"]
        return int(hp["depth"]), float(hp["alpha"])
    if variant == "time_path":
        a = pd.read_csv(os.path.join(HERE, "fliess_exp", f"ablation_{key}_{mode}.csv"))
        r = a[(a.scenario == sc) & (a.variant == "time_path")].iloc[0]
        return int(r.depth), float(r.alpha)
    r = pd.read_csv(os.path.join(HERE, "a2_racks", "results", "ALL.csv"))       # planned: system-series selection
    r = r[(r.scenario == sc) & (r.model == "FSF-planned")].iloc[0]
    return int(r.depth), float(r.alpha)


def setup(key, mode):
    cfg = DS[key]
    out = os.path.join(HERE, f"wholeyear_{key}_{mode}")
    os.makedirs(os.path.join(out, "cache"), exist_ok=True)
    B.A = argparse.Namespace(file=os.path.join(HERE, cfg["csv"]), target=None, drop=[], test_frac=0.2,
                             val_days=cfg["vd"], cov_mode=mode, stride=4, refit_days=REFIT, out=out, rsmix_epochs=100,
                             seeds=[0], jobs=1, trials=0, sweep_points=0, tune="none")
    B.A.target = B.resolve_target(B.A.file, cfg["target"])
    D = B.Data(B.A)
    orig_val = (D.val_days[0], D.val_days[-1])
    # ---- complete days, exactly as rsmix_final.load_series
    t = D.df.index
    raw = D.raw[~D.raw.index.duplicated()]
    real = raw[B.A.target].astype(float).reindex(t).notna().to_numpy()
    isna = pd.Series(~real)
    run = isna.groupby((~isna).cumsum()).transform("sum").to_numpy()
    real_or_short = real | (~real & (run <= 8))
    days = pd.date_range(t[0].normalize() + pd.Timedelta(days=8), t[-1].normalize() - pd.Timedelta(days=1))
    ok = [d for d in days if real[D.at(d):D.at(d) + 96].all() and real_or_short[max(0, D.at(d) - 672):D.at(d)].mean() > 0.9]
    start = pd.Timestamp(ARGS.get("start", cfg["start"]))
    test_days = [d for d in ok if d >= start]
    val_days = [d for d in ok if d < start][-14:]
    D.val_days, D.test_days = val_days, test_days
    D.val_idx = np.array([D.at(d) for d in val_days]); D.test_idx = np.array([D.at(d) for d in test_days])
    D.first_val, D.first_test = int(D.val_idx[0]), int(D.test_idx[0])
    yC = D.y.astype(np.float64) * D.sd + D.mu                   # back to degrees C, then causal re-scaling
    mu2, sd2 = float(yC[:D.first_val].mean()), float(yC[:D.first_val].std(ddof=1))
    D.y = ((yC - mu2) / sd2).astype(np.float32)
    D.df["T_HC"] = D.y
    D.mu, D.sd = mu2, sd2
    log(f"{key} {mode}: {len(test_days)} test days {test_days[0].date()} -> {test_days[-1].date()}, validation "
        f"{val_days[0].date()} -> {val_days[-1].date()}, scaling mean {mu2:.2f} sd {sd2:.2f} C (data before validation); "
        f"original tuning days {orig_val[0].date()} -> {orig_val[1].date()}; refit every {REFIT} days")
    return cfg, out, D, orig_val


def run_fsf(D, sc, variant, M, al, lag):
    L, ext, C, nk = D.scenario(sc)
    C = np.nan_to_num(C)
    Dn = C.shape[1] - nk
    t0 = time.time()
    m = F.FSF(M, [al], L, Dn, nk, lag, variant).fit(D, C, D.train_starts(D.first_test, L, 4))
    preds, refits = [], 0
    for k, s in enumerate(D.test_idx):
        if k and k % REFIT == 0:
            m = F.FSF(M, [al], L, Dn, nk, lag, variant).fit(D, C, D.train_starts(int(s), L, 4))
            refits += 1
        preds.append(m.predict(D, C, [int(s)], al)[0])
    return dict(err=B.score_days(np.array(preds), D.y, D.test_idx), params=m.n_params, fit_s=time.time() - t0,
                refits=refits, hp=dict(depth=M, alpha=al))


def run_one(key, cfg, mode, D, sc, m):
    lag = 0 if mode == "future" else H
    y, S = D.y, D.test_idx
    if m == "Persistence":
        return dict(err=B.score_days(np.repeat(y[S - 1][:, None], H, 1), y, S), params=0, fit_s=0.0)
    if m == "SeasonalNaive":
        return dict(err=B.score_days(y[S[:, None] - H + np.arange(H)], y, S), params=0, fit_s=0.0)
    if m == "AutoARIMA":
        pt, secs = B.run_autoarima(D, sc, S)
        return dict(err=B.score_days(pt, y, S), params=0, fit_s=secs)
    if m.startswith("FSF"):
        variant = {"FSF": "full", "FSF-0": "time_path", "FSF-planned": "planned"}[m]
        M, al = fsf_hp(key, cfg, mode, sc, variant)
        return run_fsf(D, sc, variant, M, al, lag)
    hp, src = tuned_hp(cfg, mode, sc, m)
    if hp is None:
        raise RuntimeError(f"no tuned settings for {m} S{sc} ({mode})")
    if m in B.RSMIX_DEFAULT:
        r = B.run_rsmix(D, sc, m, 0, hp=hp)
    else:
        r = B.run_external(D, sc, m, hp, 0)
    r["hp"], r["hp_from"] = hp, src
    return r


def main():
    global LOGF
    jobs = [j.split(":") for j in ARGS.get("jobs", "a2:future").split(",")]
    for key, mode in jobs:
        out = os.path.join(HERE, f"wholeyear_{key}_{mode}")
        os.makedirs(out, exist_ok=True)
        LOGF = os.path.join(out, f"wholeyear_{LANE}.log")
        models = [m for m in LANES[LANE] if mode == "future" or m in PAST_SET]
        if key != "a2":
            models = [m for m in models if m != "FSF-planned"]
        if mode == "past":
            models = [m for m in models if m != "FSF-planned"]
        todo = [(sc, m) for m in models for sc in (1, 2, 3)
                if not os.path.exists(os.path.join(out, "cache", f"S{sc}_{m}.pkl"))]
        if not todo:
            log(f"{key} {mode} lane {LANE}: all done"); continue
        if ARGS.get("order") == "rev":             # 21 Nov night: a 2nd lane works from the other end of the list
            todo = todo[::-1]
        cfg, out, D, orig_val = setup(key, mode)
        for sc, m in todo:
            p = os.path.join(out, "cache", f"S{sc}_{m}.pkl")
            if os.path.exists(p):
                continue                           # finished by the other lane meanwhile
            lock = p + ".lock"                     # two lanes share one list: skip what the other one is running
            try:
                other = int(open(lock).read().strip()) if os.path.exists(lock) else None
            except ValueError:
                other = None
            if other and other != os.getpid() and psutil.pid_exists(other):
                continue
            with open(lock, "w") as f:
                f.write(str(os.getpid()))
            if m in NO_DRIVERS and mode == "past":
                src = os.path.join(HERE, f"wholeyear_{key}_future", "cache", f"S{sc}_{m}.pkl")
                if os.path.exists(src):
                    shutil.copy(src, p); log(f"  S{sc} {m}: copied from the future-mode run (uses no drivers)")
                    os.remove(lock)
                    continue
            t0 = time.time()
            try:
                r = run_one(key, cfg, mode, D, sc, m)
            except Exception as e:
                log(f"  S{sc} {m}: FAILED {str(e)[:300]}\n{traceback.format_exc()[-1500:]}")
                if B.DEV.type == "cuda":
                    torch.cuda.empty_cache()
                os.remove(lock)
                continue
            r.update(model=m, scenario=sc, mode=mode, dataset=key, days=[d.date().isoformat() for d in D.test_days],
                     sd=D.sd, mu=D.mu, orig_val=[str(orig_val[0].date()), str(orig_val[1].date())], refit_days=REFIT,
                     wall_s=time.time() - t0)
            r["err"] = np.asarray(r["err"], np.float32)
            with open(p + ".tmp", "wb") as f:
                pickle.dump(r, f)
            os.replace(p + ".tmp", p)
            if os.path.exists(lock):
                os.remove(lock)
            rm = np.sqrt((r["err"] ** 2).mean(1)).mean() * D.sd
            log(f"  S{sc} {m:14s}: {len(D.test_days)} days, mean daily RMSE {rm:.3f} C ({time.time() - t0:.0f} s)")
            if B.DEV.type == "cuda":
                torch.cuda.empty_cache()
    log(f"lane {LANE} finished")


if __name__ == "__main__":
    main()
