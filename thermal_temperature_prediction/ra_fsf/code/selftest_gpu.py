# Author: Ayush Shukla
# Last updated: 2026-12-22 18:42 IST
"""Self-contained test and benchmark: generates synthetic cooling-loop data with KNOWN physics, checks it, then runs the real grid pipeline on it.
No project data needed, so it runs on any machine (e.g. an H100 node) and every check has a known right answer.

  python selftest_gpu.py                 CPU only, small
  python selftest_gpu.py --gpu           + GPU
  python selftest_gpu.py --gpu --sites 6 --days 730 --full     bigger data, full 48-config grid (stresses memory and time)

Synthetic site model (per 15-min step):
  P      = IT power: base + daily and weekly cycles + slow drift + random job bursts + noise
  Flow   = coolant flow: two operating modes (like Frontier) plus a load-following part
  T_sup  = supply temperature: seasonal cycle + noise
  T_ret  = first-order lag towards T_sup + K * P / Flow   (energy balance, thermal mass)  + noise
So the energy-balance slope of log(T_ret - T_sup) on log(P / Flow) is 1 by construction, and T_ret is predictable from the cycles.
Writes selftest_output/: synthetic CSVs, checks.csv, and the grid outputs (grid_results.csv, memory_scaling.csv, gpu_samples.csv, PNGs)."""
import os, sys, time, argparse, subprocess
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--sites", type=int, default=3); ap.add_argument("--days", type=int, default=365)
ap.add_argument("--full", action="store_true", help="full 48-configuration grid (default: quick 4-configuration grid)")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--outdir", default="selftest_output"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, a.outdir); os.makedirs(OUT, exist_ok=True)
CHECKS = []


def log(*s): print(time.strftime("[%H:%M:%S]"), *s, flush=True)


def check(name, ok, detail=""):
    CHECKS.append(dict(check=name, passed=bool(ok), detail=detail)); log(("PASS  " if ok else "FAIL  ") + name, detail)


# ------------------------------------------------------------------ 1. generate
def make_site(i, days, rng):
    n = days * 96; t = pd.date_range("2025-01-01", periods=n, freq="15min"); h = np.arange(n) / 4.0
    P = 10 + 2 * i + 2.5 * np.sin(2 * np.pi * (h - 14) / 24) + 1.2 * np.sin(2 * np.pi * h / 168) + 1.5 * np.sin(2 * np.pi * h / (24 * 90))
    burst = np.zeros(n); starts = rng.choice(n, size=days // 3, replace=False)
    for s in starts: burst[s:s + rng.integers(8, 64)] += rng.uniform(2, 6)
    e = np.zeros(n)
    for k in range(1, n): e[k] = .95 * e[k - 1] + rng.normal(0, .25)
    P = np.clip(P + burst + e, 1, None)
    mode = (np.sin(2 * np.pi * h / (24 * 120) + i) > 0).astype(float)                   # two flow modes, switching every ~2 months
    Flow = 3000 + 2200 * mode + 60 * (P - P.mean()) + rng.normal(0, 40, n)
    Tsup = 20 + 6 * np.sin(2 * np.pi * (h / 24 - 100) / 365) + rng.normal(0, .3, n)
    K = 3500.0; target = Tsup + K * P / Flow; Tret = np.empty(n); Tret[0] = target[0]; alpha = 1 - np.exp(-1 / 6)   # 1.5 h time constant
    for k in range(1, n): Tret[k] = Tret[k - 1] + alpha * (target[k] - Tret[k - 1])
    Tret += rng.normal(0, .15, n)
    df = pd.DataFrame({"timestamp": t, "P_compute": P, "T_supply": Tsup, "Flow": Flow, "T_return": Tret})
    for s in rng.choice(n - 50, size=max(1, days // 30), replace=False): df.iloc[s:s + rng.integers(4, 40), 1:] = np.nan   # sensor gaps
    return df


rng = np.random.default_rng(a.seed); paths = {}
log(f"generating {a.sites} synthetic sites x {a.days} days at 15 min")
for i in range(a.sites):
    df = make_site(i, a.days, rng); p = os.path.join(OUT, f"synthetic_site{i + 1}.csv"); df.to_csv(p, index=False, float_format="%.4f"); paths[f"Site{i + 1}"] = p

# ------------------------------------------------------------------ 2. data checks (known answers)
for nm, p in paths.items():
    d = pd.read_csv(p, parse_dates=["timestamp"]).set_index("timestamp")
    check(f"{nm}: shape and columns", len(d) == a.days * 96 and list(d.columns) == ["P_compute", "T_supply", "Flow", "T_return"], f"{len(d):,} rows")
    miss = d.T_return.isna().mean(); check(f"{nm}: missing data present but small", 0 < miss < .05, f"{miss:.2%} missing")
    hh = d.resample("1h").mean().dropna(); dT = hh.T_return - hh.T_supply; m = dT > .5
    sl = np.polyfit(np.log(hh.P_compute / hh.Flow)[m], np.log(dT[m]), 1)[0]
    check(f"{nm}: energy balance recovered (slope 1 by construction)", .85 < sl < 1.15, f"slope {sl:.3f}")

# ------------------------------------------------------------------ 3. maths checks (ridge, chunked Gram, CPU vs GPU)
import torch
X = rng.standard_normal((20000, 60)); Wt = rng.standard_normal((60, 96)); Y = X @ Wt + .1 * rng.standard_normal((20000, 96)); al = 10.0
Wr = np.linalg.solve(X.T @ X + al * np.eye(60), X.T @ Y); check("ridge recovers known coefficients", np.abs(Wr - Wt).max() < .02, f"max error {np.abs(Wr - Wt).max():.4f}")
G = sum(X[i:i + 999].T @ X[i:i + 999] for i in range(0, len(X), 999)); b = sum(X[i:i + 999].T @ Y[i:i + 999] for i in range(0, len(X), 999))
check("chunked (streamed) Gram = full fit", np.allclose(np.linalg.solve(G + al * np.eye(60), b), Wr, atol=1e-8))
use_gpu = a.gpu and torch.cuda.is_available()
if a.gpu and not use_gpu: check("GPU requested and available", False, "torch.cuda.is_available() is False")
if use_gpu:
    for dt, tol in ((torch.float64, 1e-8), (torch.float32, 5e-3)):
        Xg, Yg = torch.tensor(X, dtype=dt, device="cuda"), torch.tensor(Y, dtype=dt, device="cuda")
        Wg = torch.linalg.solve(Xg.T @ Xg + al * torch.eye(60, dtype=dt, device="cuda"), Xg.T @ Yg).cpu().numpy()
        check(f"GPU ridge = CPU ridge ({str(dt)[6:]})", np.abs(Wg - Wr).max() < tol * max(1, np.abs(Wr).max()), f"max diff {np.abs(Wg - Wr).max():.1e}")
    pr = torch.cuda.get_device_properties(0); log(f"GPU: {pr.name}, {pr.total_memory / 2**30:.1f} GB, compute capability {pr.major}.{pr.minor}")

# ------------------------------------------------------------------ 4. run the real grid pipeline on the synthetic data
gdir = os.path.join(OUT, "grid"); spec = ",".join(f"{k}={v}:T_return" for k, v in paths.items())
cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "grid_geomean.py"), "--datasets", spec, "--outdir", gdir, "--threads", str(a.threads)] + (["--gpu"] if use_gpu else []) + ([] if a.full else ["--quick"])
log("running grid:", " ".join(os.path.basename(c) if c.endswith(".py") else c for c in cmd[1:])); t0 = time.time()
r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True); open(os.path.join(OUT, "grid_log.txt"), "w").write(r.stdout + r.stderr)
check("grid pipeline ran", r.returncode == 0, f"{time.time() - t0:.0f}s, log in grid_log.txt" + ("" if r.returncode == 0 else ": " + r.stderr.strip().splitlines()[-1][:120]))
if r.returncode == 0:
    rank = pd.read_csv(os.path.join(gdir, "grid_ranking.csv")); res = pd.read_csv(os.path.join(gdir, "grid_results.csv")); ms = pd.read_csv(os.path.join(gdir, "memory_scaling.csv"))
    check("best model beats persistence (geometric mean < 1)", rank.geomean_rel.iloc[0] < 1, f"score {rank.geomean_rel.iloc[0]:.3f}")
    check("every site has a result for every configuration", res.groupby(["fam", "width", "depth", "drop", "lr"]).dataset.nunique().eq(len(paths)).all())
    if use_gpu:
        check("GPU memory was observed", os.path.exists(os.path.join(gdir, "gpu_samples.csv")) and res.peak_gpu_GB.max() > 0, f"peak {res.peak_gpu_GB.max():.2f} GB (grid), {ms.peak_gpu_GB.max():.2f} GB (largest model)")
        log(f"grid time: {res.train_s.sum():.0f}s GPU vs ~{res.cpu_est_s.sum():.0f}s CPU estimate ({res.cpu_est_s.sum() / res.train_s.sum():.1f}x); best per-epoch speed-up {ms.speedup.max():.0f}x")

pd.DataFrame(CHECKS).to_csv(os.path.join(OUT, "checks.csv"), index=False)
n_ok = sum(c["passed"] for c in CHECKS); log(f"{n_ok} / {len(CHECKS)} checks passed; results in {OUT}")
sys.exit(0 if n_ok == len(CHECKS) else 1)
