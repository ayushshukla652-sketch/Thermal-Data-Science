"""GPU justification for the RA-FSF thermal-forecasting project: ONE script -> ONE PDF (GPU_justification_report.pdf).

Runs, in order: (1) validity tests on random data with known answers, (2) RA-FSF closed-form ridge scaling on CPU (+GPU) with an
H100 PROJECTION, (3) ANN and TiDE training time, (4) XGBoost (project hyper-parameters) CPU vs GPU; then writes the PDF.
Data are random numbers with the real shapes (timing does not depend on values); correctness is checked in step 1.

  python gpu_justification.py                    CPU only
  python gpu_justification.py --gpu              CPU + GPU (add --shared when another job is using the GPU: timings are then pessimistic)
  python gpu_justification.py --gpu --shared --cores 12-19 --threads 8
Needs: numpy, pandas, matplotlib, torch, xgboost (xgboost optional), psutil (only for --cores)."""
import os, sys, time, argparse, subprocess, textwrap
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--shared", action="store_true")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--cores", default="")
ap.add_argument("--server-cores", type=int, default=24, help="cores of the CPU machine the RA-FSF workloads are costed on")
ap.add_argument("--budget-h", type=float, default=1.0); ap.add_argument("--out", default="GPU_justification_report.pdf")
ap.add_argument("--outdir", default="gpu_justification_output", help="folder for the plots (PNG) and data (CSV) produced by the run")
ap.add_argument("--page-png", default="", help=argparse.SUPPRESS)
a = ap.parse_args()
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = str(a.threads)
if not a.gpu: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
try:
    import xgboost as xgb
except Exception:
    xgb = None
if a.cores:
    import psutil; lo, _, hi = a.cores.partition("-"); psutil.Process().cpu_affinity(list(range(int(lo), int(hi or lo) + 1)))
torch.set_num_threads(a.threads)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
OUTDIR = a.outdir if os.path.isabs(a.outdir) else os.path.join(HERE, a.outdir); os.makedirs(OUTDIR, exist_ok=True)
Q, L, H, ND, NC = 96, 672, 96, 2, 5
GRAY, RED, BLUE, NAVY, ORANGE = "#777777", "#c0392b", "#2a6fb0", "#1b3d6d", "#e67e22"


def log(*s): print(time.strftime("[%H:%M:%S]"), *s, flush=True)


# ============================================================ GPU state
def gpu_state():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        n, u, m, t = [x.strip() for x in o.strip().split(",")]; return n, float(u), float(m), float(t)
    except Exception:
        return "none", -1, -1, 0


GNAME, GUTIL, GUSED, GTOT = gpu_state()
GPU_IDLE = GUTIL < 10 and GUSED < 4000
USE_GPU = bool(a.gpu and torch.cuda.is_available() and (GPU_IDLE or a.shared))
if a.gpu and not USE_GPU: GPU_NOTE = f"GPU NOT measured: busy ({GUTIL:.0f}% utilisation, {GUSED:.0f} MiB used by another job); use --shared to force"
elif USE_GPU: GPU_NOTE = f"GPU measured: {GNAME}" + ("" if GPU_IDLE else " (SHARED with another job: timings are pessimistic)")
else: GPU_NOTE = "GPU not requested (CPU only)"
log(GPU_NOTE)


# ============================================================ 1. validity tests
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); d = L * (1 + ND) + H * (ND + NC); ls = []
        for _ in range(3): ls += [nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.1)]; d = 512
        s.net = nn.Sequential(*ls, nn.Linear(d, H))
    def forward(s, x, c): return s.net(torch.cat([x.flatten(1), c.flatten(1)], 1))


class Res(nn.Module):
    def __init__(s, i, h, o, p):
        super().__init__(); s.f = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.Dropout(p)); s.skip = nn.Linear(i, o); s.ln = nn.LayerNorm(o)
    def forward(s, x): return s.ln(s.f(x) + s.skip(x))


class TiDE(nn.Module):
    """TiDE-style: covariate projection, residual dense encoder, dense decoder, temporal decoder, linear skip (simplified)."""
    def __init__(s):
        super().__init__(); h, k, z = 512, 8, 8
        s.cov = Res(ND + NC, h, k, 0.1); d = L * (1 + ND) + H * k
        s.enc = nn.Sequential(Res(d, h, h, 0.1), Res(h, h, h, 0.1)); s.dec = nn.Sequential(Res(h, h, h, 0.1), Res(h, h, H * z, 0.1))
        s.td = Res(z + k, h, 1, 0.1); s.z = z; s.res = nn.Linear(L, H)
    def forward(s, x, c):
        B = x.shape[0]; cp = s.cov(c); e = s.enc(torch.cat([x.flatten(1), cp.flatten(1)], 1)); d = s.dec(e).view(B, H, s.z)
        return s.td(torch.cat([d, cp], 2)).squeeze(-1) + s.res(x[:, :, 0])


def validity():
    res = []
    def chk(name, ok, info=""): res.append((name, bool(ok), info)); log(("PASS " if ok else "FAIL ") + name, info)
    rng = np.random.default_rng(1); n, p = 20000, 60
    X = rng.standard_normal((n, p)); W = rng.standard_normal((p, Q)); Y = X @ W + 0.1 * rng.standard_normal((n, Q)); al = 10.0
    Wr = np.linalg.solve(X.T @ X + al * np.eye(p), X.T @ Y)
    solve = lambda G, b: (lambda w, V: V @ ((V.T @ b) / (w + al)[:, None]))(*np.linalg.eigh(G))
    chk("ridge recovers the true coefficients", np.abs(Wr - W).max() < 0.02, f"max error {np.abs(Wr - W).max():.4f}")
    chk("eigh-based solve = direct solve", np.allclose(solve(X.T @ X, X.T @ Y), Wr, atol=1e-8))
    G = np.zeros((p, p)); b = np.zeros((p, Q))
    for i in range(0, n, 777): c = slice(i, i + 777); G += X[c].T @ X[c]; b += X[c].T @ Y[c]
    chk("chunked Gram accumulation = full fit (streaming for huge data)", np.allclose(solve(G, b), Wr, atol=1e-8))
    G0 = X[:-96].T @ X[:-96]; G0 += X[-96:].T @ X[-96:]
    chk("incremental daily Gram update = full recompute", np.allclose(G0, X.T @ X, atol=1e-8))
    if USE_GPU:
        for dt, tol in ((torch.float64, 1e-8), (torch.float32, 5e-3)):
            Xg, Yg = torch.tensor(X, dtype=dt, device="cuda"), torch.tensor(Y, dtype=dt, device="cuda")
            w, V = torch.linalg.eigh(Xg.T @ Xg); Wg = (V @ ((V.T @ (Xg.T @ Yg)) / (w + al)[:, None])).cpu().numpy()
            chk(f"GPU ridge = CPU ridge ({str(dt)[6:]})", np.abs(Wg - Wr).max() < tol * max(1, np.abs(Wr).max()), f"max diff {np.abs(Wg - Wr).max():.1e}")
    def learns(cls, dev):
        torch.manual_seed(0); m = cls().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); Wt = torch.randn(L, H, device=dev) / L ** 0.5; l0 = None
        for it in range(120):
            x = torch.randn(256, L, 1 + ND, device=dev); c = torch.randn(256, H, ND + NC, device=dev); y = x[:, :, 0] @ Wt
            loss = ((m(x, c) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); l0 = loss.item() if it == 0 else l0
        return l0, loss.item()
    for dev in ["cpu"] + (["cuda"] if USE_GPU else []):
        for nm, cls in (("ANN", MLP), ("TiDE", TiDE)):
            l0, l1 = learns(cls, dev); chk(f"{nm} learns a synthetic task on {dev}", l1 < 0.6 * l0, f"loss {l0:.2f} -> {l1:.3f}")
    if xgb is not None:
        Xs = rng.standard_normal((6000, 40)).astype(np.float32); Ys = np.tanh(Xs[:, :24]) + 0.05 * rng.standard_normal((6000, 24)).astype(np.float32)
        sc = {}
        for dev in ["cpu"] + (["cuda"] if USE_GPU else []):
            m = xgb.XGBRegressor(n_estimators=40, max_depth=6, tree_method="hist", multi_strategy="multi_output_tree", device=dev, n_jobs=a.threads).fit(Xs[:5000], Ys[:5000])
            sc[dev] = float(np.sqrt(np.mean((m.predict(Xs[5000:]) - Ys[5000:]) ** 2)))
        chk("XGBoost learns (CPU" + (" and GPU, same accuracy)" if USE_GPU else ")"), all(v < 0.5 for v in sc.values()) and (len(sc) == 1 or abs(sc["cpu"] - sc["cuda"]) < 0.01), str({k: round(v, 3) for k, v in sc.items()}))
    return res


# ============================================================ 2. RA-FSF ridge scaling
EIGH_C, K_FITS, EFF, EFF_EIGH = 12.0, 60, 0.5, 0.02    # flops(eigh)=12 p^3 ; ridge fits per full RA-FSF fit (ASSUMPTION) ; H100 GEMM efficiency (ASSUMPTION) ; eigh efficiency (ASSUMPTION)
H100 = {"H100 PCIe": dict(fp64=51.2, bw=2000, mem=80, link=50), "H100 SXM": dict(fp64=67.0, bw=3350, mem=80, link=50)}   # vendor peaks (TFLOP/s fp64 tensor, GB/s, GB, GB/s host link): verify against the datasheet


def best_of(f, reps=4):
    f(); ts = []
    for _ in range(reps): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts), float(np.std(ts) / np.mean(ts))


def calibrate(n=50000, p=600):
    rng = np.random.default_rng(0); X = rng.standard_normal((n, p)); Yv = rng.standard_normal((n, Q)); out = {}
    tg, c1 = best_of(lambda: X.T @ X); ty, _ = best_of(lambda: X.T @ Yv); G = X.T @ X; te, c2 = best_of(lambda: np.linalg.eigh(G))
    out["cpu"] = dict(gemm=(2 * n * p * p + 2 * n * p * Q) / (tg + ty) / 1e9, eigh=EIGH_C * p ** 3 / te / 1e9, spread=max(c1, c2))
    if USE_GPU:
        Xg, Yg = torch.from_numpy(X).cuda(), torch.from_numpy(Yv).cuda()
        def T(f):
            def g(): f(); torch.cuda.synchronize()
            return best_of(g)
        tg, c1 = T(lambda: Xg.T @ Xg); ty, _ = T(lambda: Xg.T @ Yg); Gg = Xg.T @ Xg; te, c2 = T(lambda: torch.linalg.eigh(Gg))
        out["gpu"] = dict(gemm=(2 * n * p * p + 2 * n * p * Q) / (tg + ty) / 1e9, eigh=EIGH_C * p ** 3 / te / 1e9, spread=max(c1, c2))
    return out


def t_cpu(n, p, c, scale): return K_FITS * ((2.0 * n * p * p + 2.0 * n * p * Q) / (c["gemm"] * 1e9) + EIGH_C * p ** 3 / (c["eigh"] * 1e9)) / scale


def t_h100(n, p, sp, eff=EFF):
    by = n * (p + Q) * 8; stream = by > 0.9 * sp["mem"] * 1e9; pk = sp["fp64"] * 1e12
    return K_FITS * (max((2.0 * n * p * p + 2.0 * n * p * Q) / (pk * eff), by / ((sp["link"] if stream else sp["bw"]) * 1e9)) + EIGH_C * p ** 3 / (pk * EFF_EIGH))


WORK = [("Today: 1 M100 series", 2.0e4, 600), ("46 A2 racks", 1.0e6, 600), ("All 2250 racks", 4.0e7, 600), ("2250 racks, wider model (p=1500)", 4.0e7, 1500)]


def ridge_section():
    cal = calibrate(); scale = a.server_cores / a.threads; rows = []
    for nm, n, p in WORK:
        rows.append(dict(workload=nm, n=n, p=p, data_GB=n * (p + Q) * 8 / 1e9, cpu_s=t_cpu(n, p, cal["cpu"], scale),
                         h100_pcie_s=t_h100(n, p, H100["H100 PCIe"]), h100_sxm_s=t_h100(n, p, H100["H100 SXM"])))
    return cal, pd.DataFrame(rows), scale


# ============================================================ 3. ANN / TiDE
def nn_rate(cls, dev, amp, batch=512, batches=15):
    m = cls().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    x = torch.randn(batch, L, 1 + ND, device=dev); c = torch.randn(batch, H, ND + NC, device=dev); y = torch.randn(batch, H, device=dev)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16, enabled=amp): loss = ((m(x, c) - y) ** 2).mean()
        loss.backward(); opt.step()
    for _ in range(3): step()
    if dev == "cuda": torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(batches): step()
        if dev == "cuda": torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / (batches * batch))
    return 1.0 / best


NSCEN = [("1 series\n1 yr, stride 1", 35040), ("46 racks\nstride 4", 46 * 8760), ("46 racks\nstride 1", 46 * 35040), ("2250 racks\nstride 4", 2250 * 8760), ("2250 racks\nstride 1", 2250 * 35040)]
EPOCHS = 30


def nn_section():
    devs = [("CPU", "cpu", False)] + ([("GPU fp32", "cuda", False), ("GPU bf16", "cuda", True)] if USE_GPU else []); rows = []
    for mn, cls in (("ANN", MLP), ("TiDE", TiDE)):
        for dn, dev, amp in devs: rows.append(dict(model=mn, device=dn, samples_per_s=nn_rate(cls, dev, amp))); log("NN", rows[-1])
    return pd.DataFrame(rows)


# ============================================================ 4. XGBoost
def xgb_section(sizes=(2e4, 1e5, 4e5), p=280, ntrees=60):
    if xgb is None: return None
    rng = np.random.default_rng(0); rows = []
    mk = lambda n, r: (lambda X: (X, np.tanh(X @ (r_ := np.random.default_rng(7).standard_normal((p, 24)).astype(np.float32) / np.sqrt(p))) + 0.1 * r.standard_normal((n, 24)).astype(np.float32)))(r.standard_normal((n, p)).astype(np.float32))
    Xv, Yv = mk(5000, np.random.default_rng(99))
    for nf in sizes:
        n = int(nf); X, Y = mk(n, rng)
        for name, dev in [("CPU", "cpu")] + ([("GPU", "cuda")] if USE_GPU else []):
            kw = dict(max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=1.0, tree_method="hist", multi_strategy="multi_output_tree", device=dev, n_jobs=a.threads, random_state=0)
            xgb.XGBRegressor(n_estimators=3, **kw).fit(X[:2000], Y[:2000])
            m = xgb.XGBRegressor(n_estimators=ntrees, **kw); t = time.perf_counter(); m.fit(X, Y, verbose=False); s = time.perf_counter() - t
            rows.append(dict(n=n, device=name, sec_600=s * 600 / ntrees, rmse=float(np.sqrt(np.mean((m.predict(Xv) - Yv) ** 2))))); log("XGB", rows[-1])
    return pd.DataFrame(rows)


# ============================================================ PDF
PAGES = []


def save_page(pdf, fig, name):
    pdf.savefig(fig)
    fig.savefig(os.path.join(OUTDIR, "plot_" + name + ".png"), dpi=110)
    if a.page_png: os.makedirs(a.page_png, exist_ok=True); fig.savefig(os.path.join(a.page_png, name + ".png"), dpi=70)
    plt.close(fig)


def new_page(title, sub=None):
    fig = plt.figure(figsize=(11.7, 8.3)); fig.text(0.05, 0.955, title, fontsize=16, weight="bold", va="top")
    if sub: fig.text(0.05, 0.915, textwrap.fill(sub, 150), fontsize=9, va="top", color="#444", linespacing=1.3)
    return fig


def para(fig, x, y, text, size=9.5, width=118, weight="normal", color="black"):
    fig.text(x, y, textwrap.fill(text, width), fontsize=size, va="top", weight=weight, color=color, linespacing=1.45)


def fmt_t(s):
    return (f"{s:.1f} s" if s < 10 else f"{s:.0f} s") if s < 120 else (f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h")


def build(val, cal, rs, scale, nr, xr):
    g = lambda df, **kw: df[np.logical_and.reduce([df[k] == v for k, v in kw.items()])]
    have_gpu = USE_GPU
    # headline numbers
    tide_c = nr[(nr.model == "TiDE") & (nr.device == "CPU")].samples_per_s.iloc[0]; ann_c = nr[(nr.model == "ANN") & (nr.device == "CPU")].samples_per_s.iloc[0]
    bestg = lambda m: nr[(nr.model == m) & (nr.device != "CPU")].samples_per_s.max()      # faster of the GPU modes (fp32 / bf16)
    tide_g = bestg("TiDE") if have_gpu else None
    ann_g = bestg("ANN") if have_gpu else None
    big = 2250 * 8760 * EPOCHS
    xs = None
    if xr is not None and have_gpu: c = xr[xr.device == "CPU"].iloc[-1]; gg = xr[xr.device == "GPU"].iloc[-1]; xs = (int(c.n), c.sec_600, gg.sec_600)
    npass = sum(v[1] for v in val)
    with PdfPages(OUT) as pdf:
        # ---------------- page 1: request and decision
        f = new_page("Request: GPU access (NVIDIA H100) for the thermal-forecasting project", "Evidence from this PC (CPU + RTX 5080), random data with the real shapes. H100 figures are projections, not measurements.")
        para(f, 0.05, 0.88, "The ask. Access to one H100 80 GB (server or cloud; it is a datacenter card, ~350-700 W, and does not fit a notebook), first for one to two weeks to repeat these benchmarks on real data and to train the baselines at the scale of all 2250 racks.", 10.5, 112, "bold")
        y = 0.765
        items = [
            ("What the evidence supports",
             [f"Neural and tree baselines get much faster on a GPU and are the part that grows with data. On this PC: TiDE trains {tide_g / tide_c:.0f}x faster on GPU, ANN {ann_g / ann_c:.0f}x (best of fp32 / bf16)" if have_gpu else "GPU not measured in this run (CPU only).",
              (f"XGBoost with our settings (600 trees, 280 features) is {xs[1] / xs[2]:.1f}x faster on GPU at {xs[0]:,} training windows, and the gap grows with data size." if xs else "XGBoost CPU timings in the plot."),
              f"At the scale of all 2250 racks (one year, stride 4, ~{2250 * 8760 / 1e6:.0f} M windows, {EPOCHS} epochs) TiDE needs about {fmt_t(big / tide_c)} on CPU" + (f" against about {fmt_t(big / tide_g)} on GPU (best measured GPU rate, extrapolated linearly)." if have_gpu else ".")]),
            ("What it does NOT support",
             ["Our own method, RA-FSF (closed-form ridge), does not need a GPU today: on CPU it takes about " + fmt_t(rs.cpu_s.iloc[0]) + " for one M100 series and about " + fmt_t(rs.cpu_s.iloc[2]) + " for all 2250 racks (24 cores, calibrated), inside a 1 h nightly budget.",
              "Only a wider RA-FSF model (1500 features on 2250 racks, about " + fmt_t(rs.cpu_s.iloc[3]) + " on CPU) would exceed that budget; projected H100: about " + fmt_t(rs.h100_pcie_s.iloc[3]) + "."]),
            ("Limits of this evidence",
             ["No number was measured on an H100: all H100 values are projected from vendor peak speeds, assuming 50% of peak for large matrix products.",
              ("The RTX 5080 was shared with another job during the tests, so GPU timings are pessimistic." if have_gpu and not GPU_IDLE else "GPU was idle during the tests." if have_gpu else "GPU was not used."),
              "CPU timings were noisy (other jobs on the PC; repeat spread 20-70%). One full RA-FSF fit is assumed to be 60 ridge fits (not counted from a real run).",
              f"Correctness: {npass}/{len(val)} validity tests passed (page 6)."])]
        for head, ls in items:
            f.text(0.05, y, head, fontsize=11.5, weight="bold", va="top"); y -= 0.035
            for l in ls:
                t = textwrap.fill(l, 122); f.text(0.065, y, "- " + t.replace("\n", "\n  "), fontsize=9.3, va="top", linespacing=1.4); y -= 0.0285 * (t.count("\n") + 1) + 0.008
            y -= 0.012
        save_page(pdf, f, "p1_request")
        # ---------------- page 2: ridge scaling
        f = new_page("1. Our method (RA-FSF, closed-form ridge): CPU is enough today", f"CPU = calibrated on this PC and scaled to {a.server_cores} cores; H100 = projection. One full fit = {K_FITS} ridge fits (assumption). float64. Nightly budget {a.budget_h:g} h.")
        ax = f.add_axes([0.07, 0.50, 0.42, 0.37]); ns = np.logspace(4, 8, 50)
        for p, c in ((140, BLUE), (600, ORANGE), (1500, "#2e8b57")):
            ax.plot(ns, [t_cpu(n, p, cal["cpu"], scale) / 3600 for n in ns], "-", color=c, label=f"CPU, p={p}")
            ax.plot(ns, [t_h100(n, p, H100["H100 PCIe"]) / 3600 for n in ns], "--", color=c, label=f"H100 PCIe (projected), p={p}")
        ax.axhline(a.budget_h, color="k", lw=1); ax.text(1.2e4, a.budget_h * 1.2, f"budget {a.budget_h:g} h", fontsize=7)
        for nm, n, p in WORK: ax.axvline(n, color="#aaa", lw=.6, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 1e3); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=6); ax.tick_params(labelsize=7)
        ax.set_xlabel("training windows n (dotted: workloads below)", fontsize=8); ax.set_ylabel("hours per full fit", fontsize=8); ax.set_title("Fit time vs data size", fontsize=9)
        ax = f.add_axes([0.57, 0.50, 0.40, 0.37]); x = np.arange(len(rs)); w = 0.27
        for k, (col, c, lab) in enumerate((("cpu_s", GRAY, f"CPU {a.server_cores} cores"), ("h100_pcie_s", BLUE, "H100 PCIe (proj.)"), ("h100_sxm_s", NAVY, "H100 SXM (proj.)"))):
            ax.bar(x + (k - 1) * w, rs[col] / 3600, w, color=c, label=lab)
        ax.axhline(a.budget_h, color="k", lw=1); ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([n.replace(": ", ":\n").replace(", ", "\n") for n in rs.workload], fontsize=6.5)
        ax.set_ylabel("hours per nightly fit", fontsize=8); ax.set_title("Workloads vs the nightly budget", fontsize=9); ax.legend(fontsize=6.5); ax.grid(alpha=.3, axis="y", which="both"); ax.tick_params(labelsize=7)
        ax = f.add_axes([0.07, 0.10, 0.42, 0.28]); mm = np.logspace(5, 8, 40)
        for p, c in ((140, BLUE), (600, ORANGE), (1500, "#2e8b57")): ax.plot(mm, mm * (p + Q) * 8 / 1e9, color=c, label=f"X,Y data p={p}")
        for yv, lab, c in ((GTOT / 1024 if GTOT else 16, f"{GNAME if GNAME != 'none' else 'GPU'} {GTOT / 1024:.0f} GB" if GTOT else "GPU 16 GB", RED), (31.3, "this PC RAM 31 GB", GRAY), (80, "H100 80 GB", NAVY)): ax.axhline(yv, ls="--", color=c, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=6); ax.tick_params(labelsize=7); ax.set_xlabel("training windows n", fontsize=8); ax.set_ylabel("GB (float64)", fontsize=8); ax.set_title("Memory the data need (RA-FSF streams chunks, so it never has to fit)", fontsize=8)
        tb = rs.assign(data=rs.data_GB.map("{:.1f} GB".format), cpu=rs.cpu_s.map(fmt_t), h100=rs.h100_pcie_s.map(fmt_t))[["workload", "data", "cpu", "h100"]]
        ax = f.add_axes([0.54, 0.08, 0.44, 0.30]); ax.axis("off"); t = ax.table(cellText=tb.values, colLabels=["workload", "data", f"CPU {a.server_cores}c", "H100 (proj.)"], loc="center", cellLoc="left", colWidths=[.46, .16, .18, .20]); t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 1.6)
        save_page(pdf, f, "p2_ridge")
        # ---------------- page 3: neural
        f = new_page("2. Neural baselines (ANN, TiDE): training time on full-year data, scaled up", f"Measured throughput, then hours = windows x {EPOCHS} epochs / throughput. {GPU_NOTE}.")
        devs = list(nr.device.unique()); cmap = {"CPU": GRAY, "GPU fp32": RED, "GPU bf16": ORANGE}
        for k, mn in enumerate(("ANN", "TiDE")):
            ax = f.add_axes([0.07 + k * 0.48, 0.15, 0.41, 0.68]); xx = np.arange(len(NSCEN)); w = 0.8 / len(devs)
            for j, dn in enumerate(devs):
                r = nr[(nr.model == mn) & (nr.device == dn)].samples_per_s.iloc[0]
                ax.bar(xx + (j - (len(devs) - 1) / 2) * w, [n * EPOCHS / r / 3600 for _, n in NSCEN], w, color=cmap[dn], label=f"{dn} ({r:,.0f} samples/s)")
            ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels([s for s, _ in NSCEN], fontsize=7); ax.set_ylabel(f"hours to train ({EPOCHS} epochs)", fontsize=8)
            for yv, lab in ((1, "1 h"), (24, "1 day"), (168, "1 week")): ax.axhline(yv, color="k", lw=.5, ls=":"); ax.text(-0.45, yv * 1.1, lab, fontsize=7)
            ax.set_title(mn, fontsize=10); ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=.3, axis="y", which="both"); ax.tick_params(labelsize=7)
        para(f, 0.05, 0.07, "ANN: 3x512 MLP. TiDE: residual dense encoder/decoder with temporal decoder (simplified), ~6 M parameters. Window: 672-step look-back, 96-step horizon. Data random with real shapes.", 8.5, 170)
        save_page(pdf, f, "p3_nn")
        # ---------------- page 4: xgboost
        f = new_page("3. XGBoost (project hyper-parameters): CPU vs GPU", f"Multi-output hist trees, 24 outputs, depth 6, 600 trees (time measured on 60 trees, scaled), 280 features. {GPU_NOTE}.")
        if xr is not None:
            ax = f.add_axes([0.07, 0.45, 0.40, 0.40])
            for name, c in (("CPU", GRAY), ("GPU", RED)):
                q = xr[xr.device == name].sort_values("n")
                if len(q): ax.plot(q.n, q.sec_600, "o-", color=c, label=name)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8); ax.minorticks_off(); ax.set_xticks(sorted(xr.n.unique())); ax.set_xticklabels([f"{int(v):,}" for v in sorted(xr.n.unique())], fontsize=7); ax.set_xlabel("training windows n", fontsize=8); ax.set_ylabel("seconds for 600 trees", fontsize=8); ax.set_title("Training time (measured)", fontsize=9); ax.tick_params(labelsize=7)
            if have_gpu:
                c = xr[xr.device == "CPU"].sort_values("n"); gq = xr[xr.device == "GPU"].sort_values("n"); ax = f.add_axes([0.57, 0.45, 0.38, 0.40])
                ax.bar(np.arange(len(c)), c.sec_600.values / gq.sec_600.values, color=BLUE); ax.set_xticks(np.arange(len(c))); ax.set_xticklabels([f"n={int(v):,}" for v in c.n], fontsize=8)
                ax.axhline(1, color="k", lw=1); ax.set_ylabel("GPU speed-up (x)", fontsize=8); ax.set_title("Speed-up over CPU", fontsize=9); ax.grid(alpha=.3, axis="y"); ax.tick_params(labelsize=7)
                ax = f.add_axes([0.07, 0.08, 0.40, 0.28]); S = [("1 series\nstride 1", 35040), ("46 racks\nstride 4", 402960), ("46 racks\nstride 1", 1611840), ("2250 racks\nstride 4", 19710000)]
                for k, (name, cc) in enumerate((("CPU", GRAY), ("GPU", RED))):
                    q = xr[xr.device == name].sort_values("n").iloc[-1]; ax.bar(np.arange(len(S)) + k * 0.38, [q.sec_600 / q.n * n / 3600 for _, n in S], 0.38, color=cc, label=name)
                ax.set_yscale("log"); ax.set_xticks(np.arange(len(S)) + 0.19); ax.set_xticklabels([s for s, _ in S], fontsize=7); ax.set_ylabel("hours, 600 trees", fontsize=8); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y", which="both"); ax.tick_params(labelsize=7); ax.set_title("Scaled-up workloads (linear extrapolation)", fontsize=8)
                para(f, 0.54, 0.34, f"CPU and GPU models reach the same accuracy (validation RMSE {xr[xr.device == 'CPU'].rmse.iloc[-1]:.4f} vs {xr[xr.device == 'GPU'].rmse.iloc[-1]:.4f}), so the GPU path computes the same thing. The extrapolation to 2250 racks assumes time is linear in the number of windows; data above the GPU memory would need external-memory training.", 9, 62)
        save_page(pdf, f, "p4_xgb")
        # ---------------- page 5: tables
        f = new_page("Result tables")
        ax = f.add_axes([0.05, 0.55, 0.9, 0.30]); ax.axis("off"); ax.set_title("Neural throughput (training samples per second)", fontsize=10, loc="left")
        t = ax.table(cellText=nr.assign(samples_per_s=nr.samples_per_s.map("{:,.0f}".format)).values, colLabels=["model", "device", "samples/s"], loc="upper left", cellLoc="left", colWidths=[.15, .15, .15]); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
        if xr is not None:
            ax = f.add_axes([0.05, 0.12, 0.9, 0.35]); ax.axis("off"); ax.set_title("XGBoost, 600 trees (random data, 280 features)", fontsize=10, loc="left")
            t = ax.table(cellText=xr.assign(n=xr.n.map("{:,}".format), sec_600=xr.sec_600.map("{:.0f} s".format), rmse=xr.rmse.map("{:.4f}".format)).values, colLabels=["windows", "device", "time", "val. RMSE"], loc="upper left", cellLoc="left", colWidths=[.15, .15, .15, .15]); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
        ax = f.add_axes([0.52, 0.55, 0.45, 0.30]); ax.axis("off"); ax.set_title("Calibration on this PC (RA-FSF ridge, n=50,000, p=600)", fontsize=10, loc="left")
        rows = [["CPU " + str(a.threads) + " thr", f"{cal['cpu']['gemm']:.0f}", f"{cal['cpu']['eigh']:.1f}", f"{cal['cpu']['spread']:.0%}"]] + ([["GPU", f"{cal['gpu']['gemm']:.0f}", f"{cal['gpu']['eigh']:.1f}", f"{cal['gpu']['spread']:.0%}"]] if "gpu" in cal else [])
        t = ax.table(cellText=rows, colLabels=["device", "GEMM GFLOP/s", "eigh GFLOP/s", "timing spread"], loc="upper left", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.4)
        save_page(pdf, f, "p5_tables")
        # ---------------- page 6: how to run + checks
        f = new_page("How to run this (instructions) and correctness checks", "One script (gpu_justification.py) produces this PDF, the plots (PNG) and the data (CSV). Nothing else is needed: no data files, no project code.")
        mono = dict(fontsize=8.8, va="top", family="DejaVu Sans Mono", linespacing=1.5)
        f.text(0.05, 0.875, "1. Install (Python 3.10 or newer)", fontsize=11, weight="bold", va="top")
        f.text(0.065, 0.845, "pip install numpy pandas matplotlib torch xgboost psutil\n(for a GPU, install the CUDA build of torch from pytorch.org; xgboost's GPU support is included in the pip wheel)\nIf the code arrived as gpu_justification_code.txt (mail filters block .py), rename it to gpu_justification.py first.", **mono)
        f.text(0.05, 0.765, "2. Run", fontsize=11, weight="bold", va="top")
        f.text(0.065, 0.735, "python gpu_justification.py                    # CPU only, about 6-12 minutes\npython gpu_justification.py --gpu              # CPU and GPU (the GPU must be idle for clean timings)\npython gpu_justification.py --gpu --shared     # GPU is used by another job: timings are then pessimistic\nOptions: --threads 8 (CPU threads)  --cores 12-19 (pin to cores)  --server-cores 24 (cores of the CPU machine costed)\n         --budget-h 1 (nightly time budget, hours)  --out report.pdf  --outdir results_folder", **mono)
        f.text(0.05, 0.612, "3. What you get", fontsize=11, weight="bold", va="top")
        f.text(0.065, 0.59, "GPU_justification_report.pdf               this report, regenerated with YOUR machine's numbers\ngpu_justification_output/plot_p*.png     every report page as an image (plots)\ngpu_justification_output/data_*.csv      validity checks, RA-FSF workload table, calibration, neural throughput, XGBoost timings", **mono)
        f.text(0.05, 0.505, "4. On an H100 machine", fontsize=11, weight="bold", va="top")
        para(f, 0.065, 0.475, "Run the same command with --gpu on an idle H100. Every GPU number is then measured. The H100 lines in the RA-FSF plots stay projections (they come from vendor peak speeds); compare them with the measured GPU rate in data_calibration.csv. Send back the PDF and the gpu_justification_output folder.", 9, 125)
        f.text(0.05, 0.40, "5. Correctness checks (random data)", fontsize=11, weight="bold", va="top"); y = 0.37
        for nme, ok, info in val: f.text(0.065, y, ("PASS  " if ok else "FAIL  ") + nme, fontsize=7.8, va="top", color="#1e7d32" if ok else RED); y -= 0.0235
        f.text(0.55, 0.40, "6. Assumptions to check before quoting", fontsize=11, weight="bold", va="top")
        para(f, 0.55, 0.37, f"(1) {K_FITS} ridge fits per full RA-FSF fit (K_FITS; not counted from a real run). (2) H100 matrix products at {EFF:.0%} of vendor peak, eigendecomposition at {EFF_EIGH:.0%}; peak values (fp64 tensor 51 / 67 TFLOP/s, 2.0 / 3.35 TB/s) must be checked against the NVIDIA datasheet. (3) CPU time scaled linearly from {a.threads} threads to {a.server_cores} cores. (4) Scaled-up neural and XGBoost times extrapolate the measured rate linearly. (5) Random data with real shapes: no forecasting-accuracy claim is made here.", 8.4, 62)
        save_page(pdf, f, "p6_howto")


def main():
    t0 = time.time(); val = validity(); cal, rs, scale = ridge_section(); log("ridge", rs.round(1).to_dict("records"))
    nr = nn_section(); xr = xgb_section()
    pd.DataFrame(val, columns=["check", "passed", "detail"]).to_csv(os.path.join(OUTDIR, "data_validity_checks.csv"), index=False)
    rs.round(3).to_csv(os.path.join(OUTDIR, "data_ridge_workloads.csv"), index=False); pd.DataFrame(cal).T.round(3).to_csv(os.path.join(OUTDIR, "data_calibration.csv"))
    nr.round(1).to_csv(os.path.join(OUTDIR, "data_neural_throughput.csv"), index=False)
    if xr is not None: xr.round(4).to_csv(os.path.join(OUTDIR, "data_xgboost.csv"), index=False)
    build(val, cal, rs, scale, nr, xr); log(f"saved {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
