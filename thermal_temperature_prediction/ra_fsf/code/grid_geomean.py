# Author: Ayush Shukla
# Last updated: 2026-12-22 18:42 IST
"""Grid study: choose the neural model / hyper-parameters by the GEOMETRIC MEAN of the relative error over several datasets,
and show what the GPU (and its memory) does while doing it.

Selection rule (validation days only; test days are scored once, for the winner, at the end):
    score(cfg) = geometric mean over datasets d of  RMSE_val(cfg, d) / RMSE_val(persistence, d)
    persistence = "hold the last measured value for the next 24 h".  score < 1 means better than persistence on (geometric) average.
The geometric mean is scale-free (A2, Marconi100 and Frontier are in different units/ranges) and one bad dataset cannot hide behind a good one.

Outputs (folder --outdir): grid_results.csv (every config x dataset), grid_ranking.csv, winner_test.csv, gpu_samples.csv (1 Hz nvidia-smi),
memory_scaling.csv, and PNGs.  Run:  python grid_geomean.py --gpu --cores 12-19 --threads 8
"""
import os, sys, time, argparse, subprocess, threading, itertools
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--cores", default="")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--val-days", type=int, default=28)
ap.add_argument("--derived", action="store_true", help="add physics proxy features (Reynolds-type and airflow proxies, heat-rise proxy)")
ap.add_argument("--datasets", default="", help="override the datasets: name=path.csv:target,name2=... (default: A2, M100, Frontier)")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1, help="run only jobs (config, dataset) with index %% nshards == shard: several processes share the GPU")
ap.add_argument("--grid-only", action="store_true", help="stop after the grid (no winner test, no scaling); used by parallel_grid.py")
ap.add_argument("--quick", action="store_true", help="tiny grid, for a smoke test")
ap.add_argument("--outdir", default="grid_geomean_output")
a = ap.parse_args()
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = str(a.threads)
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
if a.cores:
    import psutil; lo, _, hi = a.cores.partition("-"); psutil.Process().cpu_affinity(list(range(int(lo), int(hi or lo) + 1)))
torch.set_num_threads(a.threads)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = a.outdir if os.path.isabs(a.outdir) else os.path.join(HERE, a.outdir); os.makedirs(OUT, exist_ok=True)
H = 96
DATASETS = {"A2": ("a2_outlet_15min.csv", "T_outlet"), "M100": ("m100_racks_15min.csv", "T_inlet"), "Frontier": ("frontier_15min.csv", "T_return")}
if a.datasets: DATASETS = {kv.split("=")[0]: tuple(kv.split("=", 1)[1].rsplit(":", 1)) for kv in a.datasets.split(",")}
DEV = "cuda" if (a.gpu and torch.cuda.is_available()) else "cpu"
STAGE = ["start"]; T0 = time.time()


def log(*s): print(time.strftime("[%H:%M:%S]"), *s, flush=True)


# ------------------------------------------------------------ GPU observability: 1 Hz nvidia-smi sampler (whole card, includes other jobs) -----
def sampler(stop, rows):
    while not stop.is_set():
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5).stdout.strip().split(",")
            u, m, t, p, tc = [float(x) for x in o]
            rows.append(dict(t=time.time() - T0, stage=STAGE[0], util_pct=u, mem_used_MiB=m, mem_total_MiB=t, power_W=p, temp_C=tc,
                             proc_reserved_MiB=torch.cuda.memory_reserved() / 2 ** 20 if DEV == "cuda" else 0.0))
        except Exception:
            pass
        stop.wait(1.0)


# ------------------------------------------------------------ data: same windows as the project (24 h ahead at midnight, 15-min steps) ---------
def add_derived(df, target):
    """Physics proxies built ONLY from driver columns (never the target). Constants of fixed geometry are dropped, so these are proportional to the true numbers.
    Frontier: Re ~ Flow / mu(T_supply) (water viscosity, Vogel fit), heat-rise proxy dT ~ P / Flow.  Marconi100: airflow ~ fan_rpm x n_nodes (fan affinity law), dT ~ P_node x n_nodes / airflow.
    There is no flow or geometry data, so no swirl number can be formed (not attempted)."""
    d = df.copy()
    if "Flow" in d and "T_supply" in d:
        mu = 2.414e-5 * 10 ** (247.8 / (d["T_supply"] + 273.15 - 140.0)); d["Re_proxy"] = d["Flow"] / mu; d["dT_proxy"] = d["P_compute"] / d["Flow"].clip(lower=1)
    if "fan_mean" in d and "n_nodes" in d:
        d["airflow_proxy"] = d["fan_mean"] * d["n_nodes"]; d["dT_proxy"] = d["P_node_mean"] * d["n_nodes"] / d["airflow_proxy"].clip(lower=1)
    return d


class GridData:
    """features: level-relative target history (hourly means over 7 d), last 8 steps, last value, previous-24 h driver profile (hourly), time of day / week.
    target = next 96 steps minus the last value. Train windows every 30 min before validation; validation = last `val_days` days before the test block; test = last 20 %."""
    def __init__(s, path, target, L=672, test_frac=0.2, val_days=28):
        df = pd.read_csv(os.path.join(HERE, path)); tc = df.columns[0]
        df[tc] = pd.to_datetime(df[tc], errors="coerce", utc=True).dt.tz_convert(None); df = df.dropna(subset=[tc]).set_index(tc).sort_index().asfreq("15min")
        if a.derived: df = add_derived(df, target)
        drv = [c for c in df.columns if c != target and np.nanstd(df[c].to_numpy(float)) > 0]; s.drivers = drv; s.L = L
        y = df[target].to_numpy(np.float64); C = df[drv].to_numpy(np.float64); n = len(y); idx = df.index
        yf = pd.Series(y).ffill(limit=8).to_numpy(); s.nan_frac = float(np.isnan(y).mean())
        t_test = idx[int(n * (1 - test_frac))].normalize() + pd.Timedelta(days=1); t_val = t_test - pd.Timedelta(days=val_days)
        pos = lambda t: int(idx.searchsorted(t)); p_test, p_val = pos(t_test), pos(t_val)
        mu, sd = np.nanmean(y[:p_val]), np.nanstd(y[:p_val]); s.sd = float(sd)
        cm, cs = np.nanmean(C[:p_val], 0), np.nanstd(C[:p_val], 0) + 1e-8
        s.y = (y - mu) / sd; s.yf = (yf - mu) / sd; s.C = np.nan_to_num((C - cm) / cs); s.idx = idx
        nh = np.concatenate([[0], np.cumsum(np.isnan(yf))]); nt = np.concatenate([[0], np.cumsum(np.isnan(y))]); S = np.arange(L, n - H)
        S = S[((nh[S] - nh[S - L]) == 0) & ((nt[S + H] - nt[S]) == 0)]; mid = np.array([idx[i].hour == 0 and idx[i].minute == 0 for i in S])
        s.tr = S[(S + H <= p_val) & (S % 2 == 0)]; s.va = S[(S >= p_val) & (S + H <= p_test) & mid]; s.te = S[(S >= p_test) & mid]; s.T = {}

    def feats(s, S):
        L = s.L; last = s.yf[S - 1]; hist = s.yf[S[:, None] + np.arange(-L, 0)] - last[:, None]
        f = [hist.reshape(len(S), L // 4, 4).mean(2), hist[:, -8:], last[:, None]]
        D = s.C.shape[1]; f.append(s.C[S[:, None] + np.arange(-96, 0)].reshape(len(S), 24, 4, D).mean(2).reshape(len(S), -1))
        t = s.idx[S]; hh = (t.hour + t.minute / 60).to_numpy() / 24; dw = t.dayofweek.to_numpy() / 7
        f.append(np.stack([np.sin(2 * np.pi * hh), np.cos(2 * np.pi * hh), np.sin(2 * np.pi * dw), np.cos(2 * np.pi * dw)], 1))
        return np.nan_to_num(np.concatenate(f, 1)).astype(np.float32), (s.y[S[:, None] + np.arange(H)] - last[:, None]).astype(np.float32)

    def get(s, dev):
        if dev not in s.T:
            s.T[dev] = {k: tuple(torch.tensor(v, device=dev) for v in s.feats(getattr(s, k))) for k in ("tr", "va", "te")}
        return s.T[dev]


# ------------------------------------------------------------ models ---------------------------------------------------------------------------
class Res(nn.Module):
    def __init__(s, i, h, o, p):
        super().__init__(); s.f = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.Dropout(p)); s.skip = nn.Linear(i, o); s.ln = nn.LayerNorm(o)
    def forward(s, x): return s.ln(s.f(x) + s.skip(x))


class GNet(nn.Module):
    def __init__(s, d, fam, width, depth, drop):
        super().__init__()
        if fam == "ANN":
            ls = []; i = d
            for _ in range(depth): ls += [nn.Linear(i, width), nn.ReLU(), nn.Dropout(drop)]; i = width
            s.n = nn.Sequential(*ls, nn.Linear(i, H)); s.skip = None
        else:
            s.n = nn.Sequential(Res(d, width, width, drop), *[Res(width, width, width, drop) for _ in range(depth - 1)], nn.Linear(width, H)); s.skip = nn.Linear(d, H)
    def forward(s, x): return s.n(x) + (s.skip(x) if s.skip is not None else 0)


def win_rmse(pred, Y): return float(torch.sqrt(((pred - Y) ** 2).mean(1)).mean())    # mean over days of the 24 h RMSE (scaled units)


def train(gd, cfg, dev, epochs, seed=0, one_epoch=False, test=False, bs=512):
    T = gd.get(dev); Xtr, Ytr = T["tr"]; Xva, Yva = T["va"]; torch.manual_seed(seed)
    m = GNet(Xtr.shape[1], cfg["fam"], cfg["width"], cfg["depth"], cfg["drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), cfg["lr"], weight_decay=1e-4); n = len(Xtr)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.perf_counter(); best = (1e9, 0, None)
    for ep in range(1 if one_epoch else epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; opt.zero_grad(set_to_none=True); loss = ((m(Xtr[b]) - Ytr[b]) ** 2).mean(); loss.backward(); opt.step()
        if one_epoch: break
        m.eval()
        with torch.no_grad():
            v = win_rmse(m(Xva), Yva)
            if v < best[0]:
                best = (v, ep, win_rmse(m(T["te"][0]), T["te"][1]) if test else None)      # test is only evaluated when explicitly asked (winner only)
    if dev == "cuda": torch.cuda.synchronize()
    el = time.perf_counter() - t0; peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")
    if one_epoch: return el, peak
    return el, best[0] * gd.sd, best[1], (best[2] * gd.sd if best[2] is not None else None), peak


def persistence(gd, split):
    X, Y = gd.get("cpu")[split]; return win_rmse(torch.zeros_like(Y), Y) * gd.sd          # forecast = last value -> delta 0


# ------------------------------------------------------------ main -----------------------------------------------------------------------------
def main():
    log(f"device {DEV}" + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)" if DEV == "cuda" else ""))
    data = {k: GridData(p, t, val_days=a.val_days) for k, (p, t) in DATASETS.items()}
    pers = {}
    for k, g in data.items():
        pers[k] = persistence(g, "va"); log(f"{k}: target {DATASETS[k][1]}, drivers {g.drivers}, train {len(g.tr):,} / val {len(g.va)} / test {len(g.te)} windows, missing {g.nan_frac:.1%}, persistence val RMSE {pers[k]:.3f}")
    if a.quick: GRID = [dict(fam=f, width=w, depth=2, drop=0.1, lr=1e-3) for f in ("ANN", "ResMLP") for w in (256, 512)]
    else: GRID = [dict(fam=f, width=w, depth=d, drop=dr, lr=lr) for f in ("ANN", "ResMLP") for w in (256, 512, 1024) for d in (2, 3) for dr in (0.1, 0.2) for lr in (1e-3, 3e-3)]
    E = 4 if a.quick else a.epochs
    stop = threading.Event(); samples = []
    if DEV == "cuda": threading.Thread(target=sampler, args=(stop, samples), daemon=True).start()

    STAGE[0] = "warmup"
    if DEV == "cuda": train(next(iter(data.values())), GRID[0], "cuda", 1)
    rows = []; csv = os.path.join(OUT, "grid_results.csv"); STAGE[0] = "grid"
    jid = -1
    for i, cfg in enumerate(GRID):
        for k, g in data.items():
            jid += 1
            if jid % a.nshards != a.shard: continue
            cpu_ep = train(g, cfg, "cpu", 1, one_epoch=True)[0] if not a.grid_only else float("nan")
            if DEV == "cuda": el, v, ep, _, peak = train(g, cfg, "cuda", E)
            else: el, v, ep, _, peak = train(g, cfg, "cpu", E)
            rows.append(dict(cfg, dataset=k, val_rmse=v, val_rel=v / pers[k], best_epoch=ep, train_s=el, cpu_epoch_s=cpu_ep, cpu_est_s=cpu_ep * E, peak_gpu_GB=peak))
        pd.DataFrame(rows).to_csv(csv, index=False)
        if a.nshards > 1: continue
        r = [x for x in rows if x["fam"] == cfg["fam"] and x["width"] == cfg["width"] and x["depth"] == cfg["depth"] and x["drop"] == cfg["drop"] and x["lr"] == cfg["lr"]]
        log(f"grid {i + 1}/{len(GRID)} {cfg} geomean(rel) {np.exp(np.mean(np.log([x['val_rel'] for x in r]))):.4f}  " + ", ".join(f"{x['dataset']} {x['val_rmse']:.3f}" for x in r) + f"  time {sum(x['train_s'] for x in r):.1f}s")
    res = pd.DataFrame(rows); res.to_csv(csv, index=False)
    if a.grid_only:
        stop.set(); log(f"shard {a.shard}/{a.nshards}: {len(res)} jobs, {res.train_s.sum():.1f}s training"); return

    keys = ["fam", "width", "depth", "drop", "lr"]
    rank = res.groupby(keys).agg(geomean_rel=("val_rel", lambda x: float(np.exp(np.log(x).mean()))), worst_rel=("val_rel", "max"), train_s=("train_s", "sum"),
                                 cpu_est_s=("cpu_est_s", "sum"), peak_GB=("peak_gpu_GB", "max")).reset_index().sort_values("geomean_rel").reset_index(drop=True)
    rank.to_csv(os.path.join(OUT, "grid_ranking.csv"), index=False); win = rank.iloc[0]; wcfg = {k: (win[k].item() if hasattr(win[k], "item") else win[k]) for k in keys}
    log("WINNER by geometric mean (validation):", wcfg, f"geomean {win.geomean_rel:.4f}")

    STAGE[0] = "winner_test"; tr = []                                                  # test days are scored here, once, for the winner and for persistence
    for k, g in data.items():
        vals = [train(g, wcfg, DEV, E, seed=s, test=True)[3] for s in range(3)]; pt = persistence(g, "te")
        tr.append(dict(dataset=k, test_rmse_mean=float(np.mean(vals)), test_rmse_sd=float(np.std(vals)), persistence_test=pt, test_rel=float(np.mean(vals)) / pt))
    tr = pd.DataFrame(tr); tr.loc[len(tr)] = dict(dataset="GEOMEAN", test_rel=float(np.exp(np.log(tr.test_rel).mean()))); tr.to_csv(os.path.join(OUT, "winner_test.csv"), index=False); print(tr.round(4).to_string())

    # ---- how the GPU memory is used: widen the model and the batch, compare against the CPU (one epoch on the largest dataset) ------------------
    STAGE[0] = "memory_scaling"; ms = []; g = max(data.values(), key=lambda d: len(d.tr))                    # largest dataset
    for width, depth, bs in [(512, 3, 512), (1024, 3, 1024), (2048, 3, 2048), (4096, 3, 4096), (6144, 3, 4096), (8192, 3, 4096)]:
        cfg = dict(fam="ANN", width=width, depth=depth, drop=0.1, lr=1e-3); npar = sum(p.numel() for p in GNet(g.get("cpu")["tr"][0].shape[1], "ANN", width, depth, 0.1).parameters())
        try:
            tg, peak = train(g, cfg, DEV, 1, one_epoch=True, bs=bs) if DEV == "cuda" else (float("nan"), float("nan"))
        except RuntimeError as e:
            tg, peak = float("nan"), float("nan"); log("out of memory at", cfg, str(e)[:80]); torch.cuda.empty_cache()
        tc = train(g, cfg, "cpu", 1, one_epoch=True, bs=bs)[0] if width <= 4096 else float("nan")
        ms.append(dict(width=width, depth=depth, batch=bs, params_M=npar / 1e6, cpu_epoch_s=tc, gpu_epoch_s=tg, speedup=tc / tg if tg == tg and tc == tc else float("nan"), peak_gpu_GB=peak)); log("scaling", ms[-1])
    ms = pd.DataFrame(ms); ms.to_csv(os.path.join(OUT, "memory_scaling.csv"), index=False)
    stop.set(); STAGE[0] = "done"
    if samples: pd.DataFrame(samples).to_csv(os.path.join(OUT, "gpu_samples.csv"), index=False)
    plots(res, rank, tr, ms, pd.DataFrame(samples), wcfg)
    tot_g, tot_c = res.train_s.sum(), res.cpu_est_s.sum()
    log(f"grid total: {tot_g / 60:.1f} min on {DEV} vs ~{tot_c / 60:.1f} min CPU estimate (one measured CPU epoch x {E}); peak GPU memory by this process {res.peak_gpu_GB.max():.2f} GB; total run {time.time() - T0:.0f}s")


def plots(res, rank, tr, ms, S, wcfg):
    keys = ["fam", "width", "depth", "drop", "lr"]; fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    # (a) geometric-mean score of every config (sorted), winner marked, per-dataset score as dots
    a0 = ax[0, 0]; piv = res.pivot_table(index=keys, columns="dataset", values="val_rel"); piv = piv.loc[[tuple(r) for r in rank[keys].itertuples(index=False)]]
    for k in piv.columns: a0.plot(range(len(piv)), piv[k].values, ".", ms=3, alpha=.5, label=k)
    a0.plot(range(len(rank)), rank.geomean_rel.values, "k-", lw=1.5, label="geometric mean"); a0.axhline(1, color="r", ls="--", lw=.8); a0.scatter([0], [rank.geomean_rel.iloc[0]], c="gold", edgecolor="k", zorder=5, s=70, label="winner")
    a0.set_xlabel("configuration (ranked by geometric mean)"); a0.set_ylabel("validation RMSE / persistence RMSE"); a0.set_title("Grid ranked by geometric-mean relative error"); a0.legend(fontsize=7); a0.grid(alpha=.3)
    # (b) geomean by width x family
    a1 = ax[0, 1]; g = rank.groupby(["fam", "width"]).geomean_rel.agg(["min", "median"]).reset_index(); w = np.arange(len(g))
    a1.bar(w - .2, g["min"], .4, label="best of that group"); a1.bar(w + .2, g["median"], .4, label="median"); a1.set_xticks(w); a1.set_xticklabels([f"{f}\n{x}" for f, x in zip(g.fam, g.width)], fontsize=8)
    a1.set_ylim(max(0, g["min"].min() - .1), g["median"].max() + .05); a1.set_title("Family x width"); a1.set_ylabel("geometric-mean relative RMSE"); a1.legend(fontsize=7); a1.grid(alpha=.3, axis="y")
    # (c) time: CPU estimate vs measured
    a2 = ax[1, 0]; a2.scatter(rank.cpu_est_s, rank.train_s, c=np.log2(rank.width), cmap="viridis", s=18); lim = [min(rank.cpu_est_s.min(), rank.train_s.min()) * .8, max(rank.cpu_est_s.max(), rank.train_s.max()) * 1.2]
    a2.plot(lim, lim, "k--", lw=.8); a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("CPU time for the 3 datasets (s, estimated)"); a2.set_ylabel(f"{DEV.upper()} time (s, measured)")
    a2.set_title(f"Per-configuration time (below the line = {DEV.upper()} faster); colour = width"); a2.grid(alpha=.3, which="both")
    # (d) GPU memory/util timeline or memory scaling
    a3 = ax[1, 1]
    if len(S):
        a3.plot(S.t / 60, S.mem_used_MiB / 1024, color="tab:blue", label="card memory used (all jobs), GB"); a3.plot(S.t / 60, S.proc_reserved_MiB / 1024, color="tab:green", label="this process (reserved), GB")
        a3.axhline(S.mem_total_MiB.iloc[0] / 1024, color="r", ls="--", lw=.8, label="card capacity"); a3.set_xlabel("minutes"); a3.set_ylabel("GB"); b = a3.twinx(); b.plot(S.t / 60, S.util_pct, color="tab:orange", lw=.6, alpha=.7); b.set_ylabel("GPU utilisation %", color="tab:orange"); b.set_ylim(0, 105)
        a3.legend(fontsize=7, loc="center left"); a3.set_title("GPU memory and utilisation while the study runs"); a3.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "grid_overview.png"), dpi=130); plt.close(fig)
    if ms["gpu_epoch_s"].notna().any():
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); x = np.arange(len(ms)); lab = [f"w{w}\nb{b}\n{p:.0f}M" for w, b, p in zip(ms.width, ms.batch, ms.params_M)]
        ax[0].bar(x - .2, ms.cpu_epoch_s, .4, label="CPU"); ax[0].bar(x + .2, ms.gpu_epoch_s, .4, label="GPU"); ax[0].set_yscale("log"); ax[0].set_xticks(x); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylabel("seconds per epoch"); ax[0].set_title("Bigger models: CPU vs GPU"); ax[0].legend(); ax[0].grid(alpha=.3, axis="y")
        for i, s in enumerate(ms.speedup): ax[0].text(i, max(ms.cpu_epoch_s.iloc[i] if ms.cpu_epoch_s.iloc[i] == ms.cpu_epoch_s.iloc[i] else 0, ms.gpu_epoch_s.iloc[i]) * 1.15, f"{s:.0f}x" if s == s else "CPU skipped", ha="center", fontsize=8)
        ax[1].bar(x, ms.peak_gpu_GB, color="tab:green"); ax[1].set_xticks(x); ax[1].set_xticklabels(lab, fontsize=8); ax[1].set_ylabel("peak GPU memory (GB)"); ax[1].set_title("Memory the model needs (grows with width^2, batch)"); ax[1].grid(alpha=.3, axis="y")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "memory_scaling.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
