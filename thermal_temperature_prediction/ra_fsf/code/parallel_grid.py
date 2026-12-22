# Author: Ayush Shukla
# Last updated: 2026-12-22 18:42 IST
"""Multiple datasets x multiple parameter settings AT THE SAME TIME on one GPU.
Runs the same grid (grid_geomean.py, all configurations x all datasets) as K simultaneous processes sharing the GPU, for several K,
and measures: wall-clock time to finish, card memory (nvidia-smi, 1 Hz), utilisation, and memory per concurrent job.
Checks that every K gives the same results (same winner, same scores within GPU nondeterminism).

  python parallel_grid.py                         K = 1,2,4,6 on the A2 / M100 / Frontier data
  python parallel_grid.py --ks 1,2,4,8 --datasets Site1=...:T_return,...     (e.g. the synthetic data from selftest_gpu.py)
Output: parallel_output/parallel_scaling.csv, parallel_samples.csv, parallel_scaling.png"""
import os, sys, time, argparse, subprocess, threading
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--ks", default="1,2,4,6"); ap.add_argument("--datasets", default=""); ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--quick", action="store_true"); ap.add_argument("--outdir", default="parallel_output")
a = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, a.outdir); os.makedirs(OUT, exist_ok=True)
KEYS = ["fam", "width", "depth", "drop", "lr"]


def log(*s): print(time.strftime("[%H:%M:%S]"), *s, flush=True)


def smi():
    o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    return [float(x) for x in o.strip().split(",")]


samples = []; T0 = time.time(); stage = ["idle"]; stop = threading.Event()
def sampler():
    while not stop.is_set():
        try: u, m, t = smi(); samples.append(dict(t=time.time() - T0, K=stage[0], util=u, mem_MiB=m, total_MiB=t))
        except Exception: pass
        stop.wait(1.0)
threading.Thread(target=sampler, daemon=True).start(); time.sleep(3)
base_mem = float(np.median([s["mem_MiB"] for s in samples])) / 1024; total = samples[-1]["total_MiB"] / 1024
log(f"card {total:.1f} GB, already used by other jobs {base_mem:.1f} GB")

rows, winners = [], {}
for K in [int(x) for x in a.ks.split(",")]:
    d = os.path.join(OUT, f"K{K}"); stage[0] = K; t0 = time.time(); procs = []
    for i in range(K):
        cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "grid_geomean.py"), "--gpu", "--grid-only", "--nshards", str(K), "--shard", str(i), "--epochs", str(a.epochs),
               "--threads", str(max(1, a.threads // K)), "--outdir", os.path.join(d, f"shard{i}")] + (["--datasets", a.datasets] if a.datasets else []) + (["--quick"] if a.quick else [])
        procs.append(subprocess.Popen(cmd, cwd=HERE, stdout=open(os.path.join(OUT, f"K{K}_shard{i}.log"), "w"), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]; wall = time.time() - t0
    if any(codes): log(f"K={K}: a process failed, see logs"); continue
    res = pd.concat([pd.read_csv(os.path.join(d, f"shard{i}", "grid_results.csv")) for i in range(K)])
    pers = res.val_rmse / res.val_rel
    rank = res.groupby(KEYS).val_rel.apply(lambda x: float(np.exp(np.log(x).mean()))).sort_values(); winners[K] = (rank.index[0], rank.iloc[0], rank)
    S = pd.DataFrame([s for s in samples if s["K"] == K]); peak = S.mem_MiB.max() / 1024 if len(S) else float("nan")
    rows.append(dict(K=K, jobs=len(res), wall_s=wall, jobs_per_min=len(res) / wall * 60, peak_card_GB=peak, our_peak_GB=peak - base_mem, GB_per_job=(peak - base_mem) / K,
                     mean_util=S.util.mean() if len(S) else float("nan"), best_score=rank.iloc[0]))
    log(f"K={K}: {len(res)} jobs in {wall:.0f}s ({rows[-1]['jobs_per_min']:.1f} jobs/min), our memory {peak - base_mem:.1f} GB ({(peak - base_mem) / K:.2f} GB per job), util {rows[-1]['mean_util']:.0f}%, best {rank.iloc[0]:.4f}")
stop.set(); time.sleep(1.2)
R = pd.DataFrame(rows); R["speedup_vs_K1"] = R.wall_s.iloc[0] / R.wall_s; R.to_csv(os.path.join(OUT, "parallel_scaling.csv"), index=False); pd.DataFrame(samples).to_csv(os.path.join(OUT, "parallel_samples.csv"), index=False)
print(R.round(3).to_string())

# ---- consistency: every K must reach the same conclusion
k1 = min(winners); r1 = winners[k1][2]
for K, (w, sc, rk) in winners.items():
    j = pd.concat([r1, rk], axis=1, keys=["a", "b"]).dropna(); top5 = len(set(r1.index[:5]) & set(rk.index[:5]))
    log(f"consistency K={K} vs K={k1}: max score difference {np.abs(j.a - j.b).max():.4f}, rank correlation {j.a.rank().corr(j.b.rank()):.3f}, top-5 overlap {top5}/5")

# ---- plot
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(R.K, R.wall_s / 60, "o-", color="#1b3d6d", lw=2); ax[0].set_xlabel("simultaneous jobs on the GPU (K)"); ax[0].set_ylabel("minutes to finish the whole grid"); ax[0].set_title("Time to finish"); ax[0].grid(alpha=.3)
ax[1].bar(R.K.astype(str), R.our_peak_GB, color="#1b3d6d"); ax[1].axhline(total - base_mem, color="#c0392b", ls="--", label=f"free on this card ({total - base_mem:.1f} GB)"); ax[1].set_xlabel("K"); ax[1].set_ylabel("GPU memory used by our jobs (GB)"); ax[1].set_title("Memory grows with every job"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")
S = pd.DataFrame(samples); ax[2].plot(S.t / 60, S.mem_MiB / 1024, color="#1b3d6d", label="card memory"); ax[2].axhline(total, color="#c0392b", ls="--", lw=.8); b = ax[2].twinx(); b.plot(S.t / 60, S.util, color="#e67e22", lw=.6); b.set_ylabel("utilisation %", color="#e67e22"); b.set_ylim(0, 105)
for K in R.K:
    ss = S[S.K == K]
    if len(ss): ax[2].axvspan(ss.t.min() / 60, ss.t.max() / 60, alpha=.08); ax[2].text(ss.t.min() / 60, total * .97, f"K={K}", fontsize=8, va="top")
ax[2].set_xlabel("minutes"); ax[2].set_ylabel("GB"); ax[2].set_title("nvidia-smi during the runs"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "parallel_scaling.png"), dpi=130)
log("saved", OUT)
