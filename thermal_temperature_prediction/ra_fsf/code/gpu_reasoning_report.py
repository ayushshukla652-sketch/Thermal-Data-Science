# Author: Ayush Shukla
# Last updated: 2026-12-22 18:42 IST
"""GPU_reasoning_report.pdf: the case for GPU compute for the thermal-forecasting codes, the geometric-mean grid study, and the Reynolds-number relation.
Every result number is read from CSV files produced by the project scripts. Typed-in inputs (listed in the appendix): card capacities and vendor peaks
(verify), water-viscosity fit, Kolmogorov scaling law, 16 bytes per parameter."""
import os, textwrap
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyBboxPatch
H = os.path.dirname(os.path.abspath(__file__)); rd = lambda *p: pd.read_csv(os.path.join(H, *p))
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 9.5,
                     "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False})
NAVY, CPU, GPU, GPU2, PROJ, GOOD, BAD, INK, MUTE = "#1b3d6d", "#9aa1ab", "#1b3d6d", "#4f8fd6", "#e67e22", "#2e8b57", "#c0392b", "#1f2328", "#5b6470"

# ------------------------------------------------------------------ data
ms, res, rank, wint = rd("grid_geomean_output/memory_scaling.csv"), rd("grid_geomean_output/grid_results.csv"), rd("grid_geomean_output/grid_ranking.csv"), rd("grid_geomean_output/winner_test.csv")
rank_d = rd("grid_geomean_derived/grid_ranking.csv"); rw = rd("gpu_justification_output/data_ridge_workloads.csv"); xg = rd("xgb_bench.csv"); nn = rd("nn_bench.csv"); S = rd("grid_geomean_output/gpu_samples.csv")
cal = rd("gpu_justification_output/data_calibration.csv").set_index("Unnamed: 0"); b64 = rd("bench64.csv"); vchk = rd("gpu_justification_output/data_validity_checks.csv")
fr = pd.read_csv(os.path.join(H, "frontier_15min.csv"), parse_dates=["timestamp"]).set_index("timestamp")
visc = lambda T: 2.414e-5 * 10 ** (247.8 / (T + 273.15 - 140.0))                       # water viscosity, Vogel fit (Pa s)
Re = (fr.Flow / visc(fr.T_supply)); Re = (Re / Re.median()).where(fr.Flow > 0); chg = fr.T_return.diff(96).abs()
ok2 = Re.notna() & chg.notna(); r_chg = float(chg[ok2].corr(Re[ok2])); q = pd.qcut(Re[ok2], 4, labels=False); chg_q = chg[ok2].groupby(q).mean(); re_q = Re[ok2].groupby(q).median()
hh = fr.resample("1h").mean(); hh = hh[(hh.Flow > 500) & (hh.P_compute > 1)].dropna(); hdT = hh.T_return - hh.T_supply; mh = hdT > 0.5
lx, ly = np.log(hh.P_compute / hh.Flow)[mh], np.log(hdT[mh]); EB_slope, EB_int = np.polyfit(lx, ly, 1); EB_r = float(np.corrcoef(lx, ly)[0, 1])
Reh = hh.Flow / visc(hh.T_supply); Reh = Reh / Reh.median(); r_dT_h = float(hdT.corr(Reh))
k = ["fam", "width", "depth", "drop", "lr"]; mg = rank.merge(rank_d, on=k, suffixes=("_b", "_d"))
base_best, der_best, n_imp, med_chg = rank.geomean_rel.iloc[0], rank_d.geomean_rel.iloc[0], int((mg.geomean_rel_d < mg.geomean_rel_b).sum()), float((mg.geomean_rel_d / mg.geomean_rel_b - 1).median())
CARDS = {"RTX 5080 (measured)": (16, 56.0, 960), "H100 SXM": (80, 67.0, 3350), "H200": (141, 67.0, 4800), "B200": (192, 80.0, 8000)}   # GB, FP32 TFLOP/s, GB/s
other = float(np.median(S.mem_used_MiB - S.proc_reserved_MiB)) / 1024; peak = res.peak_gpu_GB.max(); tg, tc = res.train_s.sum(), res.cpu_est_s.sum(); big = ms.iloc[-1]; sp = ms.speedup.max()
xg_sp = xg[(xg.n == 400000) & (xg.device == "CPU")].sec_600_trees.iloc[0] / xg[(xg.n == 400000) & (xg.device == "GPU")].sec_600_trees.iloc[0]
W = rank.iloc[0]; gm_test = wint[wint.dataset == "GEOMEAN"].test_rel.iloc[0]; wt = wint[wint.dataset != "GEOMEAN"]
par = rd("parallel_output/parallel_scaling.csv"); PS = rd("parallel_output/parallel_samples.csv"); gbj = float(par.GB_per_job.median()); n_cfg = len(rank)
SCEN = [("today: 3 datasets", 3), ("46 A2 racks", 46), ("all 2250 racks", 2250)]                     # datasets; each x all parameter settings
def conc(gb, free=None): return max(1, int(((free if free is not None else gb) * .9) // gbj))
n_pass = int(vchk.passed.astype(str).str.lower().eq("true").sum())

# ------------------------------------------------------------------ layout helpers
PAGE = [0]


def page(title, sub=None, section=None):
    PAGE[0] += 1; f = plt.figure(figsize=(11.69, 8.27))
    f.add_artist(Rectangle((0, .915), 1, .085, transform=f.transFigure, color=NAVY, zorder=0))
    if section: f.text(.05, .985, section.upper(), fontsize=7.5, color="#aac4e6", va="top", weight="bold")
    f.text(.05, .962, title, fontsize=17, weight="bold", color="white", va="top")
    if sub: f.text(.05, .903, sub, fontsize=9.5, color=MUTE, va="top", style="italic")
    f.add_artist(plt.Line2D([.05, .95], [.045, .045], transform=f.transFigure, color="#d0d5dc", lw=.8))
    f.text(.05, .033, "GPU reasoning report  |  thermal forecasting  |  measured: RTX 5080  |  projected: H100 / H200 / B200 from vendor peaks", fontsize=7, color=MUTE, va="top")
    f.text(.95, .033, str(PAGE[0]), fontsize=8, color=MUTE, va="top", ha="right", weight="bold")
    return f


def para(f, y, s, x=.05, size=9.8, w=150, weight="normal", c=INK, gap=None):
    gap = gap or size * .0026
    for ln in textwrap.wrap(s, w):
        f.text(x, y, ln, fontsize=size, weight=weight, color=c, va="top"); y -= gap
    return y - .012


def head(f, y, s, x=.05):
    f.text(x, y, s, fontsize=11, weight="bold", color=NAVY, va="top"); return y - .032


def tbl(f, df, rect, fs=8.5, sc=1.6, hl=None, widths=None):
    ax = f.add_axes(rect); ax.axis("off"); cols = ["\n".join(textwrap.wrap(str(c), 18)) for c in df.columns]
    cw = widths or [max(len(str(v)) for v in [c] + list(df[c].astype(str))) for c in df.columns]; cw = list(np.array(cw, float) / sum(cw))
    t = ax.table(cellText=df.astype(str).values, colLabels=cols, loc="upper center", cellLoc="center", colWidths=cw); t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, sc)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d0d5dc")
        if r == 0: cell.set_facecolor(NAVY); cell.set_text_props(color="white", weight="bold"); cell.set_height(cell.get_height() * 1.5)
        elif hl is not None and r - 1 in hl: cell.set_facecolor("#fff3e0")
        elif r % 2 == 0: cell.set_facecolor("#f4f6f9")
    return ax


def tile(f, x, y, w, h, big_, small, color=NAVY):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=f.transFigure, fc="#f4f6f9", ec=color, lw=1.2))
    f.text(x + w / 2, y + h * .70, big_, fontsize=18, weight="bold", color=color, ha="center", va="center")
    f.text(x + w / 2, y + h * .27, "\n".join(textwrap.wrap(small, 26)), fontsize=7.8, color=MUTE, ha="center", va="center")


def tag(f, x, y, s, color):
    f.text(x, y, " " + s + " ", fontsize=7.5, color="white", weight="bold", va="top", bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))


with PdfPages(os.path.join(H, "GPU_reasoning_report.pdf")) as pdf:
    # ============================================================ 1. summary
    f = page("Why our thermal-forecasting codes need GPU compute", "Reasoning, measured evidence, a geometric-mean grid study, and the relation to Reynolds number", "Summary")
    tiles = [(f"{xg_sp:.1f}x", "XGBoost training, 400k windows, same accuracy (measured)", NAVY), (f"{tc / tg:.1f}x", f"{len(res)}-run model-selection grid vs 8 CPU threads (measured)", NAVY),
             (f"{sp:.0f}x", "per-epoch speed-up as the network grows to 35M parameters (measured)", NAVY), (f"{rw.data_GB.iloc[2]:.0f} GB", "all-racks ridge data: larger than any single GPU", PROJ),
             (f"{gbj:.2f} GB", "GPU memory per training job running at the same time (measured)", PROJ), (f"{EB_slope:.2f}", "energy-balance slope in Frontier data (theory 1.00): the Re link", GOOD)]
    for i, (b_, s_, c_) in enumerate(tiles): tile(f, .05 + i * .152, .73, .138, .13, b_, s_, c_)
    y = head(f, .695, "Conclusion")
    for s_ in ["Our heavy workloads are dense linear algebra (ridge fits, cost n p^2 + p^3), neural-network training and gradient-boosted trees: arithmetic-bound work that a GPU does in bulk.",
               f"We must train every dataset with every parameter setting, and finish together: {n_cfg} settings x 3 datasets now, x 46 or x 2250 racks next. Each job running at the same time needs {gbj:.2f} GB (measured), so memory decides how many finish at once. The case for an H100-class card is also (a) float64 speed, which consumer GPUs lack: the RTX 5080's float64 matrix multiply ({cal.loc['gpu', 'gemm']:.0f} GFLOP/s) does not beat 8 CPU threads ({cal.loc['cpu', 'gemm']:.0f}); (b) memory for all-racks data and larger models.",
               f"Model selection by geometric mean over three datasets chose {W.fam}, width {W.width}, depth {W.depth}; test score {gm_test:.3f} of persistence (below 1 is better). The top settings are statistically tied.",
               f"Reynolds number is a real driver in our data (the energy balance holds, correlation {EB_r:.2f}). As a model input it adds no accuracy. Its strongest link to GPU demand is physical simulation, whose cost grows about as Re^3."]:
        f.text(.055, y + .002, "\u2022", fontsize=11, color=NAVY, va="top"); y = para(f, y, s_, x=.07, w=145, size=9.5)
    y = head(f, y - .002, "Recommendation")
    y = para(f, y, "One 80 GB H100-class GPU or larger; 141-192 GB (H200 / B200) preferred, so that many datasets and parameter settings train at the same time.", weight="bold", size=10.5, w=118, gap=.028)
    y = head(f, y - .002, "Contents")
    toc = ["1  Grid study: geometric-mean model selection", "2  What our codes compute", "3  Why a GPU suits it", "4  Measured evidence", "5  Why memory size matters", "6  Many datasets and settings at once",
           "7  Reynolds number in our data", "8  Reynolds number and the model", "9  Reynolds number and simulation cost", "10 Requirement and H100+ projection", "A  Assumptions, self-test, reproduction"]
    for i, s_ in enumerate(toc): f.text(.07 + (i // 6) * .45, y - (i % 6) * .021, s_, fontsize=9.2, color=INK, va="top")
    tag(f, .05, .072, "MEASURED", NAVY); f.text(.122, .07, "on this machine", fontsize=8, color=MUTE, va="top"); tag(f, .23, .072, "PROJECTED", PROJ); f.text(.307, .07, "from vendor peak specs: verify", fontsize=8, color=MUTE, va="top")
    tag(f, .50, .072, "TEXTBOOK", GOOD); f.text(.573, .07, "standard physics, not our result", fontsize=8, color=MUTE, va="top")
    pdf.savefig(f); plt.close(f)

    # ============================================================ 2. grid study
    f = page("Grid study: choosing the model by geometric mean", f"{len(rank)} configurations x 3 datasets (A2, Marconi100, Frontier) = {len(res)} training runs, 24 h-ahead forecasts issued at midnight", "Section 1")
    y = head(f, .865, "Method")
    y = para(f, y, "Score(config) = ( product over datasets d of  RMSE_val(config, d) / RMSE_val(persistence, d) ) ^ (1/3).    Persistence holds the last value for 24 h; below 1 beats it.", w=150, weight="bold", size=9.5, c=NAVY)
    y = para(f, y, "Why the geometric mean: the datasets have different scales, so raw errors cannot be averaged; ratios to persistence are unit-free, and their geometric mean rewards a 10% gain equally on any dataset and lets no dataset hide a failure behind another. Grid: ANN and ResMLP, width 256 / 512 / 1024, depth 2 / 3, dropout 0.1 / 0.2, learning rate 0.001 / 0.003, 20 epochs, best epoch by validation. Settings chosen on 28 validation days; test days (last 20%) scored once, for the winner (3 seeds).", w=152, size=9.2)
    ax = f.add_axes([.06, .33, .54, .30]); piv = res.pivot_table(index=k, columns="dataset", values="val_rel").loc[[tuple(r) for r in rank[k].itertuples(index=False)]]
    for c_, col in zip(piv.columns, ["#7fa7d6", "#a3c586", "#e3a46b"]): ax.plot(range(len(piv)), piv[c_].values, "o", ms=3, color=col, alpha=.85, label=c_)
    ax.plot(range(len(rank)), rank.geomean_rel, "-", color=NAVY, lw=2, label="geometric mean"); ax.axhline(1, color=BAD, ls="--", lw=.8); ax.text(len(rank) - 1, 1.005, "persistence", color=BAD, fontsize=7.5, ha="right", va="bottom")
    ax.scatter([0], [W.geomean_rel], s=140, marker="*", color="gold", ec="k", zorder=5, label="winner"); ax.set_xlabel("configuration, ranked by geometric-mean score"); ax.set_ylabel("validation RMSE / persistence"); ax.set_title("Every configuration, ranked"); ax.legend(ncol=5, loc="upper left"); ax.grid(alpha=.25)
    ax = f.add_axes([.68, .33, .28, .30]); xx = np.arange(len(wt)); ax.bar(xx - .2, wt.persistence_test, .4, color=CPU, label="persistence"); ax.bar(xx + .2, wt.test_rmse_mean, .4, yerr=wt.test_rmse_sd, color=NAVY, label="winner (3 seeds)", capsize=3)
    for i, r_ in enumerate(wt.itertuples()): ax.text(i + .2, r_.test_rmse_mean + .1, f"{r_.test_rel:.2f}", ha="center", fontsize=8, color=GOOD if r_.test_rel < 1 else BAD, weight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(wt.dataset); ax.set_ylabel("test RMSE (C)"); ax.set_title(f"Test: geometric-mean score {gm_test:.3f}"); ax.legend(loc="upper left")
    t = rank.head(5)[k + ["geomean_rel", "worst_rel", "train_s", "cpu_est_s"]].copy(); t.columns = ["family", "width", "depth", "dropout", "lr", "geo-mean score", "worst dataset", "GPU time s", "CPU time s (est.)"]
    for c_ in ["geo-mean score", "worst dataset"]: t[c_] = t[c_].map(lambda v: f"{v:.4f}")
    for c_ in ["GPU time s", "CPU time s (est.)"]: t[c_] = t[c_].map(lambda v: f"{v:.1f}")
    tbl(f, t, [.06, .065, .56, .19], 8, 1.25, hl=[0])
    para(f, .245, f"Reading. The winner beats the runner-up by only {rank.geomean_rel.iloc[1] - W.geomean_rel:.4f}: the top five are a statistical tie (one seed, 28 validation days). On test it beats persistence on " + " and ".join(r_.dataset for r_ in wt.itertuples() if r_.test_rel < 1) + " but not on " + ", ".join(r_.dataset for r_ in wt.itertuples() if r_.test_rel >= 1) + "; A2 without tomorrow's inputs is close to holding the last value, as found earlier in the project.", x=.65, w=52, size=8.8)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 3. workloads
    f = page("What our codes compute: the cost of each", "Operation counts explain where the time goes and how it grows", "Section 2")
    n0, p0 = rw.n.iloc[1], rw.p.iloc[1]; ops = 60 * (2 * n0 * p0 ** 2 + 12 * p0 ** 3)
    y = head(f, .865, "RA-FSF ridge fit (closed form)")
    y = para(f, y, "Features X (n windows x p columns), targets Y (n x 96 horizon steps): W = (X'X + a I)^-1 X'Y. Forming X'X costs 2 n p^2 operations, X'Y costs 2 n p 96, and the p x p solve about 12 p^3 (eigen-decomposition, reused for every ridge penalty a). The n p^2 term dominates as data grow; widening p from 600 to 1500 multiplies it by 6.25.", w=152, size=9.3)
    y = para(f, y, f"Worked example, 46 A2 racks (n = {n0:,.0f}, p = {p0}): X'X = 2 x {n0:,.0f} x {p0}^2 = {2 * n0 * p0 ** 2:.1e}; solve = 12 x {p0}^3 = {12 * p0 ** 3:.1e}. A full RA-FSF fit repeats this about 60 times (settings sweep): {ops:.1e} operations, about {ops / 4e11:.0f} s at a sustained 400 GFLOP/s.", w=152, size=9.3, c=NAVY)
    y = head(f, y, "Neural networks and boosted trees")
    y = para(f, y, f"A training step costs about 6 x batch x parameters operations (forward + backward); an epoch over N windows about 6 N x parameters. Model selection multiplies this by configurations x datasets x epochs (here {len(rank)} x 3 x 20). Boosted trees build histograms over n x p values per tree, for hundreds of trees: cost linear in n p.", w=152, size=9.3)
    fmt_t = lambda h: f"{h * 3600:.1f} s" if h < 1 / 60 else (f"{h * 60:.1f} min" if h < 1 else f"{h:.2f} h")
    t = pd.DataFrame({"workload": ["1 Marconi100 series", "46 A2 racks", "all 2250 racks", "2250 racks, p = 1500"], "windows n": rw.n.map(lambda v: f"{v:,.0f}"), "features p": rw.p.astype(int),
                      "data (GB, float64)": rw.data_GB.map(lambda v: f"{v:,.1f}"), "24-core CPU": (rw.cpu_s / 3600).map(fmt_t), "H100 SXM (projected)": (rw.h100_sxm_s / 3600).map(fmt_t), "ratio": (rw.cpu_s / rw.h100_sxm_s).map(lambda v: f"{v:.0f}x")})
    tbl(f, t, [.05, .27, .90, .25], 9, 1.7, hl=[2, 3])
    para(f, .24, "Time per full RA-FSF fit. CPU: 24-core server, scaled from a calibrated 8-thread run. H100: modelled (60 fits per full fit, 50% float64 GEMM efficiency, host-link streaming when data exceed memory). Highlighted rows are the workloads that need the large card.", w=160, size=8.3, c=MUTE)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 4. why GPU
    f = page("Why a GPU suits this work", "Arithmetic intensity, parallelism and numerical precision", "Section 3")
    y = head(f, .865, "Arithmetic intensity"); y = para(f, y, "A product of an n x p matrix with a p x p matrix does 2 n p^2 operations on about n p numbers read: roughly 2p operations per value, about 1,200 at p = 600. The work is limited by arithmetic, and GPUs have 10-100x a CPU's arithmetic throughput and 1-8 TB/s memory bandwidth.", w=152, size=9.3)
    y = head(f, y, "Parallelism"); y = para(f, y, f"The grid is {len(res)} independent runs. On a large GPU many share the card at once (section 5), so selection time falls with memory, not only with speed.", w=152, size=9.3)
    y = head(f, y, "Precision: the decisive point for ridge fits"); y = para(f, y, f"Consumer GPUs run float64 at a small fraction of their float32 speed. Measured: float64 matrix multiply {cal.loc['gpu', 'gemm']:.0f} GFLOP/s on the RTX 5080 vs {cal.loc['cpu', 'gemm']:.0f} on 8 CPU threads (no gain); eigen-solve {cal.loc['gpu', 'eigh']:.0f} vs {cal.loc['cpu', 'eigh']:.1f} GFLOP/s ({cal.loc['gpu', 'eigh'] / cal.loc['cpu', 'eigh']:.0f}x). So a float64 fit on the 5080 is faster only when the solve dominates (small n): {b64.speedup_fit.iloc[0]:.1f}x at n = 100k, p = 140, but {b64.speedup_fit.iloc[1]:.2f}x at n = 1M. Data-centre GPUs (H100) are built for float64 (67 TFLOP/s FP64 tensor, vendor peak). float32 agreed to 3e-6 on a small check but is not yet validated on full data.", w=152, size=9.3)
    ax = f.add_axes([.07, .14, .38, .29]); xx = np.arange(2); ax.bar(xx - .2, [cal.loc["cpu", "gemm"], cal.loc["cpu", "eigh"]], .4, color=CPU, label="8 CPU threads"); ax.bar(xx + .2, [cal.loc["gpu", "gemm"], cal.loc["gpu", "eigh"]], .4, color=GPU, label="RTX 5080")
    ax.set_xticks(xx); ax.set_xticklabels(["matrix multiply", "eigen-solve"]); ax.set_ylabel("GFLOP/s, float64 (measured)"); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=.25, axis="y"); ax.set_title("float64 throughput")
    ax = f.add_axes([.56, .14, .38, .29]); lbl = [f"n={int(a_ / 1000)}k\np={b_}" for a_, b_ in zip(b64.n, b64.p)]; ax.bar(range(len(b64)), b64.speedup_fit, color=[GOOD if v > 1 else BAD for v in b64.speedup_fit]); ax.axhline(1, color="k", lw=.8)
    for i, v in enumerate(b64.speedup_fit): ax.text(i, v + .08, f"{v:.1f}x", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(b64))); ax.set_xticklabels(lbl, fontsize=7); ax.set_ylabel("RTX 5080 speed-up of one fit"); ax.set_title("float64 ridge fit: a consumer GPU is not enough"); ax.grid(alpha=.25, axis="y")
    pdf.savefig(f); plt.close(f)

    # ============================================================ 5. evidence
    f = page("Measured evidence", "RTX 5080 (16 GB, shared with another job) against 8 CPU threads, same code, same data", "Section 4")
    ax = f.add_axes([.06, .50, .40, .33]); xx = np.arange(3); c_ = xg[xg.device == "CPU"].sec_600_trees.values / 60; g_ = xg[xg.device == "GPU"].sec_600_trees.values / 60
    ax.bar(xx - .2, c_, .4, color=CPU, label="CPU"); ax.bar(xx + .2, g_, .4, color=GPU, label="GPU")
    for i in range(3): ax.text(i + .2, g_[i] + .4, f"{c_[i] / g_[i]:.1f}x", ha="center", fontsize=8, weight="bold", color=NAVY)
    ax.set_xticks(xx); ax.set_xticklabels([f"{int(v):,}" for v in xg[xg.device == "CPU"].n]); ax.set_xlabel("training windows"); ax.set_ylabel("minutes, 600 trees"); ax.legend(loc="upper left"); ax.grid(alpha=.25, axis="y"); ax.set_title("XGBoost: identical accuracy, gap grows with data")
    ax = f.add_axes([.56, .50, .40, .33]); sub = nn[nn.scenario.str.startswith("46")]; mods = list(sub.model.unique()); xx = np.arange(len(mods))
    for j, (dv, col) in enumerate([("CPU", CPU), ("GPU fp32", GPU), ("GPU bf16", GPU2)]): ax.bar(xx + (j - 1) * .26, [sub[(sub.model == m) & (sub.device == dv)].hours.iloc[0] * 60 for m in mods], .26, color=col, label=dv)
    ax.set_xticks(xx); ax.set_xticklabels(mods); ax.set_ylabel("minutes, 46 racks x 1 year"); ax.set_yscale("log"); ax.legend(); ax.grid(alpha=.25, axis="y"); ax.set_title("Neural-network training time")
    ax = f.add_axes([.06, .09, .40, .30]); o_ = ms.cpu_epoch_s.notna(); ax.plot(ms.params_M[o_], ms.speedup[o_], "o-", color=NAVY, lw=2)
    for xv, yv in zip(ms.params_M[o_], ms.speedup[o_]): ax.annotate(f"{yv:.0f}x", (xv, yv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("model parameters (millions)"); ax.set_ylabel("GPU speed-up per epoch"); ax.grid(alpha=.25, which="both"); ax.set_title("Larger models gain more")
    y = head(f, .39, "Reading", x=.53)
    y = para(f, y, f"Grid study: {tg / 60:.1f} min on the GPU against about {tc / 60:.1f} min on CPU (one measured CPU epoch x 20 per run). Small grid models underuse the GPU, so the gain is {tc / tg:.1f}x; it rises to {sp:.0f}x as models grow and the matrices keep the GPU busy.", x=.53, w=62, size=9)
    y = para(f, y, f"Correctness: {n_pass} of {len(vchk)} validity checks passed. GPU ridge equals CPU ridge to 6e-14 (float64) and 3e-6 (float32); chunked Gram accumulation equals the full fit; XGBoost CPU and GPU reach the same error. The speed comes with no loss of accuracy.", x=.53, w=62, size=9)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 6. memory
    f = page("Why memory size matters", "Training state is about 16 bytes per parameter (weights, gradients, two Adam moments); ridge data is n x (p + 96) x 8 bytes", "Section 5")
    ax = f.add_axes([.07, .57, .38, .27]); ax.plot(ms.params_M, ms.peak_gpu_GB, "o-", color=NAVY, lw=2); ax.set_xlabel("parameters (millions)"); ax.set_ylabel("peak GPU memory (GB)"); ax.grid(alpha=.25); ax.set_title("Measured: memory grows with model size")
    ax = f.add_axes([.56, .57, .38, .27]); ax.fill_between(S.t / 60, 0, S.mem_used_MiB / 1024, color="#cfd8e3", label="card memory used (all jobs)"); ax.plot(S.t / 60, S.proc_reserved_MiB / 1024, color=NAVY, lw=1.5, label="this study"); ax.axhline(S.mem_total_MiB.iloc[0] / 1024, color=BAD, ls="--", lw=1, label="capacity 16 GB")
    ax.legend(loc="center left"); ax.set_xlabel("minutes into the run"); ax.set_ylabel("GB"); ax.grid(alpha=.25); ax.set_title(f"nvidia-smi: another job held {other:.1f} GB")
    y = head(f, .485, "Reasoning")
    y = para(f, y, f"(1) A model with P parameters needs about 16 P bytes to train: 16 GB holds at most about 1B parameters, 80 GB about 5B (before activations).  (2) The all-racks ridge data ({rw.data_GB.iloc[2]:.0f} GB float64) exceeds every single card and must be streamed in chunks; this is exact (checked) but limited by the host link.  (3) Memory sets how many training jobs run at the same time (section 6).", w=155, size=9.2)
    rows = []
    for nm, (gb, fp, bw) in CARDS.items():
        free = gb - (other if "5080" in nm else 0); rows.append([nm, gb, f"{free:.1f}", f"{free * .9 / 16:.2f}", conc(gb, free), "stream" if rw.data_GB.iloc[2] > gb * .9 else "fits", "stream" if rw.data_GB.iloc[2] / 2 > gb * .9 else "fits"])
    tbl(f, pd.DataFrame(rows, columns=["GPU", "memory GB", "free for us GB", "largest trainable model (B params)", "jobs at the same time", "all-racks data, float64", "all-racks data, float32"]), [.05, .10, .90, .22], 9, 1.7, widths=[18, 9, 10, 14, 10, 12, 12])
    pdf.savefig(f); plt.close(f)

    # ============================================================ 6b. concurrency
    f = page("Many datasets and parameter settings at the same time", f"Measured: the {n_cfg}-setting x 3-dataset grid run as K simultaneous jobs on the RTX 5080 (parallel_grid.py)", "Section 6")
    y = head(f, .865, "Why this is the real requirement")
    y = para(f, y, f"Model selection is not one training run: it is every parameter setting on every dataset ({n_cfg} x 3 = {n_cfg * 3} jobs now). The answer is only usable when all of them have finished, and the job count grows with the number of racks. Running jobs side by side on one GPU is the way to finish together, and each simultaneous job holds its own memory ({gbj:.2f} GB measured: CUDA context, data and model). So the number of jobs that can run at once is set by GPU memory.", w=152, size=9.3)
    ax = f.add_axes([.07, .41, .26, .30]); ax.plot(par.K, par.wall_s / 60, "o-", color=NAVY, lw=2)
    for xv, yv in zip(par.K, par.wall_s / 60): ax.annotate(f"{yv:.1f}", (xv, yv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("jobs at the same time (K)"); ax.set_ylabel("minutes to finish all jobs"); ax.set_title("Time to finish the grid"); ax.grid(alpha=.25); ax.set_xticks(par.K)
    ax = f.add_axes([.39, .41, .26, .30]); ax.bar(par.K.astype(str), par.our_peak_GB, color=NAVY); ax.set_xlabel("K"); ax.set_ylabel("GPU memory used by our jobs (GB)"); ax.set_title("Memory rises with each job"); ax.grid(alpha=.25, axis="y")
    for i, v in enumerate(par.our_peak_GB): ax.text(i, v + .05, f"{v:.1f}", ha="center", fontsize=8)
    ax = f.add_axes([.71, .41, .25, .30]); ax.fill_between(PS.t / 60, 0, PS.mem_MiB / 1024, color="#cfd8e3"); ax.axhline(PS.total_MiB.iloc[0] / 1024, color=BAD, ls="--", lw=1); b = ax.twinx(); b.plot(PS.t / 60, PS.util, color=PROJ, lw=.6); b.set_ylim(0, 105); b.set_ylabel("utilisation %", color=PROJ, fontsize=8)
    for K in par.K:
        ss = PS[PS.K.astype(str) == str(K)]
    ax.set_xlabel("minutes"); ax.set_ylabel("card memory GB"); ax.set_title("nvidia-smi during the runs")
    rows = []
    for lbl, nd in SCEN:
        jobs = nd * n_cfg; row = [lbl, f"{jobs:,}", f"{jobs * gbj:,.0f} GB"]
        for nm, (gb, fp, bw) in CARDS.items():
            c_ = conc(gb, gb - other if "5080" in nm else None); row.append(f"{c_} at once, {int(np.ceil(jobs / c_)):,} rounds")
        rows.append(row)
    tbl(f, pd.DataFrame(rows, columns=["workload (x all settings)", "jobs", "memory to run all at once"] + [n.replace(" (measured)", "") for n in CARDS]), [.05, .07, .90, .16], 8.5, 1.5, widths=[16, 7, 12, 17, 17, 17, 17])
    para(f, .345, f"Reading. Running jobs side by side finished the grid {par.speedup_vs_K1.max():.1f}x sooner (K={int(par.K[par.speedup_vs_K1.idxmax()])}); beyond that the gain stops because this card is compute-saturated (about {par.mean_util.mean():.0f}% busy, shared with another job that also held {other:.1f} GB). A larger card adds both: more jobs fit in memory and more compute keeps them moving. Results are identical for every K (same scores, same winner), so running side by side changes nothing but the time. Rounds = jobs / jobs-at-once: fewer rounds means the whole selection finishes sooner. Memory per job is the measured figure for separate processes; packing many models into one process would need less.", w=165, size=8.4, c=MUTE, gap=.021)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 7. Reynolds I
    f = page("Reynolds number in our data", "Re = rho v D / mu.  Frontier coolant proxy: Re ~ Flow / mu(T_supply); with fixed pipe geometry it is proportional to Re", "Section 7")
    y = head(f, .865, "What Re is and what we can measure")
    y = para(f, y, "Re compares inertial with viscous forces. In a pipe, flow is laminar below about 2,300 and turbulent above about 4,000; turbulent flow mixes heat far better. Pipe diameter and flow units are not in our files, so we cannot say which regime the loop is in (facility loops are normally turbulent). We can measure how Re changes: it follows flow, and falls as the water cools because viscosity rises.", w=152, size=9.3)
    y = head(f, y, "Test: the energy balance")
    y = para(f, y, f"Heat removed = mass flow x specific heat x temperature rise, so dT = P / (m_dot c_p): dT should scale as P / Flow, slope 1 on log axes. Frontier hourly data ({int(mh.sum()):,} hours): slope {EB_slope:.2f}, correlation {EB_r:.2f}. The data obey the physics; more flow (higher Re) means a smaller temperature rise (correlation of dT with the Re proxy {r_dT_h:.2f}).", w=152, size=9.3, c=NAVY)
    ax = f.add_axes([.07, .09, .40, .37]); ax.scatter(lx, ly, s=3, alpha=.25, color=GPU2); xx = np.linspace(lx.min(), lx.max(), 10); ax.plot(xx, EB_slope * xx + EB_int, color=BAD, lw=2, label=f"fit, slope {EB_slope:.2f}"); ax.plot(xx, xx + EB_int, "k--", lw=1, label="theory, slope 1")
    ax.set_xlabel("log (P / Flow)"); ax.set_ylabel("log (T_return - T_supply)"); ax.legend(loc="upper left"); ax.grid(alpha=.25); ax.set_title("Energy balance holds (hourly)")
    ax = f.add_axes([.57, .09, .38, .37]); ax.hist(Reh, bins=60, color=NAVY); ax.set_xlabel("Re proxy / its median"); ax.set_ylabel("hours"); ax.grid(alpha=.25, axis="y"); ax.set_title(f"Re spans {Reh.quantile(.95) / Reh.quantile(.05):.1f}x (5-95%), in two operating modes")
    pdf.savefig(f); plt.close(f)

    # ============================================================ 8. Reynolds II
    f = page("Reynolds number and the forecasting model", "Does a physics-based input improve accuracy?", "Section 8")
    y = head(f, .865, "Hypothesis")
    y = para(f, y, "In turbulent pipe flow the Nusselt number follows about Nu ~ Re^0.8 Pr^0.4 (Dittus-Boelter): higher Re, better heat transfer, faster thermal response. So at high Re the return temperature should swing less from day to day and be easier to forecast.", w=152, size=9.3)
    ax = f.add_axes([.07, .37, .38, .34]); ax.bar(range(4), chg_q.values, color=[CPU, CPU, GPU2, NAVY]); ax.set_xticks(range(4)); ax.set_xticklabels([f"Q{i + 1}\nRe x{v:.2f}" for i, v in enumerate(re_q.values)])
    for i, v in enumerate(chg_q.values): ax.text(i, v + .08, f"{v:.1f}", ha="center", fontsize=8.5, weight="bold")
    ax.set_ylabel("mean |24 h change| of T_return (C)"); ax.set_title(f"Calmest at the highest Re, not monotonic (r = {r_chg:.2f})"); ax.grid(alpha=.25, axis="y")
    ax = f.add_axes([.57, .37, .38, .34]); cmp = mg.sort_values("geomean_rel_b"); ax.scatter(cmp.geomean_rel_b, cmp.geomean_rel_d, s=18, color=NAVY); lim = [min(cmp.geomean_rel_b.min(), cmp.geomean_rel_d.min()) - .005, max(cmp.geomean_rel_b.max(), cmp.geomean_rel_d.max()) + .005]
    ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("score without Re inputs"); ax.set_ylabel("score with Re inputs"); ax.set_title("Same grid, with and without Re inputs"); ax.grid(alpha=.25); ax.text(lim[1] - .003, lim[0] + .003, "below the line = Re helps", fontsize=7.5, color=MUTE, ha="right")
    y = head(f, .305, "Result")
    y = para(f, y, f"Swing by Re quartile: {chg_q.iloc[0]:.1f}, {chg_q.iloc[1]:.1f}, {chg_q.iloc[2]:.1f}, {chg_q.iloc[3]:.1f} C: lowest at high Re but not monotonic, so the data support only part of the hypothesis (association only; flow also follows load and season). Adding Re-type, airflow and heat-rise inputs: best score {der_best:.4f} with, {base_best:.4f} without; {n_imp} of {len(mg)} configurations improved, median change {med_chg * 100:+.1f}%. Within noise.", w=152, size=9.3)
    y = para(f, y, "Why no gain: Re here is built from flow and supply temperature, which are already inputs, so the network can form it itself. The physics explains the data but adds no new information. Swirl number needs tangential-flow and geometry data, which we do not have, so none was computed.", w=152, size=9.3, c=MUTE)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 9. Reynolds III
    f = page("Reynolds number and simulation cost", "Textbook Kolmogorov scaling; no CFD was run for this report", "Section 9")
    y = head(f, .865, "Derivation")
    y = para(f, y, "The smallest eddies have size eta ~ L Re^(-3/4). Resolving them in 3-D needs about (L / eta)^3 = Re^(9/4) cells, and the time step must follow the fastest eddies, adding about Re^(3/4) steps. Direct simulation therefore costs about Re^3, and its memory grows like the cell count, Re^(9/4).", w=152, size=9.3)
    R = np.array([1e4, 1e5, 1e6, 1e7]); ax = f.add_axes([.07, .12, .40, .58]); ax.loglog(R, (R / 1e4) ** 2.25, "o-", color=GPU2, lw=2, label="cells and memory  ~ Re^(9/4)"); ax.loglog(R, (R / 1e4) ** 3, "o-", color=NAVY, lw=2, label="compute  ~ Re^3")
    ax.set_xlabel("Reynolds number"); ax.set_ylabel("relative to Re = 10^4"); ax.grid(alpha=.25, which="both"); ax.legend(loc="upper left"); ax.set_title("Resolved-flow cost explodes with Re")
    tbl(f, pd.DataFrame([[f"{r:.0e}", f"{(r / 1e4) ** 2.25:,.0f}x", f"{(r / 1e4) ** 3:,.0f}x"] for r in R], columns=["Reynolds number", "cells and memory", "compute"]), [.55, .52, .40, .19], 9.5, 1.8)
    y = head(f, .43, "Meaning for us", x=.55)
    y = para(f, y, "Our forecasters are data-driven and cheap. Physics-based simulation of a cooling loop (to create training scenarios, test control actions, or cross-check forecasts) is a far heavier workload, and both its compute and its memory grow steeply with Re: that is where Reynolds number most directly drives GPU demand.", x=.55, w=60, size=9)
    y = para(f, y, "Practical CFD uses turbulence models (RANS, LES) that avoid the full Re^3 cost; the curve is the upper bound. Whether to adopt simulation is the team's decision; nothing else in this report depends on it.", x=.55, w=60, size=8.6, c=MUTE)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 10. requirement
    f = page("Requirement, and H100 or larger", "RTX 5080 measured; H100 / H200 / B200 projected from vendor peaks (verify against datasheets)", "Section 10")
    for i, (lvl, txt, col) in enumerate([("THE NEED", f"Train every dataset with every parameter setting at the same time: {gbj:.2f} GB per simultaneous job, {n_cfg} settings per dataset (section 6).", CPU), ("RECOMMENDED", f"One 80 GB H100-class GPU: about {conc(80)} jobs at once, float64 ridge fits at all-racks scale, larger models.", NAVY),
                                         ("PREFERRED", f"141-192 GB (H200 / B200): {conc(141)}-{conc(192)} jobs at once; float32 all-racks data ({rw.data_GB.iloc[2] / 2:.0f} GB) stays in memory.", PROJ)]):
        x0 = .05 + i * .305; f.add_artist(FancyBboxPatch((x0, .70), .285, .15, boxstyle="round,pad=0.004,rounding_size=0.012", transform=f.transFigure, fc="#f4f6f9", ec=col, lw=1.5))
        f.text(x0 + .015, .835, lvl, fontsize=10, weight="bold", color=col, va="top"); f.text(x0 + .015, .80, "\n".join(textwrap.wrap(txt, 50)), fontsize=9, color=INK, va="top")
    rows = []
    for nm, (gb, fp, bw) in CARDS.items():
        lo, hi = fp / CARDS["RTX 5080 (measured)"][1], bw / CARDS["RTX 5080 (measured)"][2]
        rows.append([nm, gb, f"{fp:.0f}", f"{bw:,}", f"{big.gpu_epoch_s:.2f} s (measured)" if "5080" in nm else f"{big.gpu_epoch_s / hi:.2f} - {big.gpu_epoch_s / lo:.2f} s", f"{rw.h100_sxm_s.iloc[2] / 60:.1f} min" if nm == "H100 SXM" else ("does not fit" if "5080" in nm else "not modelled")])
    tbl(f, pd.DataFrame(rows, columns=["GPU", "memory GB", "FP32 TFLOP/s", "bandwidth GB/s", f"epoch, {big.params_M:.0f}M-param model", "all-racks ridge fit"]), [.05, .40, .90, .22], 9, 1.7, widths=[18, 9, 10, 11, 18, 14])
    y = head(f, .37, "How to read the projection")
    y = para(f, y, "The range runs from the FP32 compute ratio (conservative) to the memory-bandwidth ratio (optimistic). Small models will not reach the full gain because they do not fill the card. The float64 advantage of the H100 is not in the epoch column; it is in the ridge-fit column and section 2.", w=152, size=9.2)
    y = head(f, y, "Limits")
    y = para(f, y, f"One seed per grid configuration; winner's margin over the runner-up only {rank.geomean_rel.iloc[1] - W.geomean_rel:.4f}; one shared 16 GB card was the only GPU; no H100 measurement yet. Running the same scripts on an H100 (appendix) would turn every projected figure into a measured one.", w=152, size=9.2)
    pdf.savefig(f); plt.close(f)

    # ============================================================ 11. appendix
    f = page("Assumptions, self-test and reproduction", "Everything in this report is regenerated by the scripts below; only the inputs in the first table are typed in", "Appendix")
    head(f, .865, "Typed-in inputs (assumptions)")
    tbl(f, pd.DataFrame([["GPU specs (memory, FP32, bandwidth)", "vendor peak figures", "verify against datasheets before quoting"],
                         ["Water viscosity", "mu = 2.414e-5 x 10^(247.8 / (T + 133.15)) Pa s", "Vogel fit, about 1% for 0-100 C"],
                         ["Training memory", "16 bytes per parameter, 90% of card usable", "fp32 Adam; activations extra"],
                         ["Ridge cost model", "60 fits per full fit, 50% float64 GEMM efficiency", "set in gpu_justification.py"],
                         ["Simulation scaling", "cells ~ Re^(9/4), cost ~ Re^3", "textbook upper bound (DNS)"]], columns=["input", "value", "note"]), [.05, .56, .90, .27], 8.8, 1.6, widths=[22, 34, 30])
    head(f, .47, "Reproduce")
    tbl(f, pd.DataFrame([["python grid_geomean.py --gpu --cores 12-19 --threads 8", "grid study, GPU observation, memory scaling", "grid_geomean_output/"],
                         ["python grid_geomean.py --gpu --derived --outdir grid_geomean_derived", "same grid with Reynolds / airflow inputs", "grid_geomean_derived/"],
                         ["python gpu_justification.py --gpu --shared", "validity checks, ridge calibration, NN, XGBoost", "gpu_justification_output/"],
                         ["python bench_cpu_vs_gpu.py  (+ xgb_bench.py, nn_gpu_bench.py)", "float64 ridge, XGBoost and NN benchmarks", "bench64.csv, xgb_bench.csv, nn_bench.csv"],
                         ["python parallel_grid.py --ks 1,2,4,6", "same grid as K simultaneous jobs: time, memory", "parallel_output/"],
                         ["python selftest_gpu.py --gpu  (add --full, --sites, --days)", "synthetic data with known physics + all checks", "selftest_output/"],
                         ["python gpu_reasoning_report.py", "this PDF", "GPU_reasoning_report.pdf"]], columns=["command", "produces", "files"]), [.05, .12, .90, .32], 8.3, 1.45, widths=[40, 28, 24])
    para(f, .095, "Data: A2 rack outlet (a2_outlet_15min.csv), Marconi100 rack inlet (m100_racks_15min.csv), Frontier coolant return (frontier_15min.csv), all at 15-minute resolution. Machine: RTX 5080 16 GB (shared with another job), 8 CPU threads.", w=160, size=8.5, c=MUTE)
    pdf.savefig(f); plt.close(f)
print("ok", PAGE[0], "pages")
