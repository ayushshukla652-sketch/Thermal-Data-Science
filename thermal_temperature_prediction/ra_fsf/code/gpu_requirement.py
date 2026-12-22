# Author: Ayush Shukla
# Last updated: 2026-12-22 18:42 IST
"""One-page PDF: the GPU requirement only. Numbers come from grid_geomean_output/*.csv and gpu_justification_output/data_ridge_workloads.csv.
Card specs (capacity exact; speeds are vendor peaks, verify) are the only typed-in values; H100+ times are PROJECTIONS."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); g = lambda *p: pd.read_csv(os.path.join(H, *p))
ms, res, rw = g("grid_geomean_output", "memory_scaling.csv"), g("grid_geomean_output", "grid_results.csv"), g("gpu_justification_output", "data_ridge_workloads.csv")
CARDS = {"RTX 5080 (have)": 16, "H100 80 GB": 80, "H200 141 GB": 141, "B200 192 GB": 192}
f = plt.figure(figsize=(11.69, 8.27)); T = lambda y, s, z=10.5, w="normal", c="black": f.text(.05, y, s, fontsize=z, weight=w, color=c, va="top")
T(.95, "GPU requirement", 18, "bold"); T(.91, "Thermal forecasting: ANN/ResMLP grid (geometric-mean selection) and closed-form ridge fit (RA-FSF)", 9.5, c="#555")
big = ms.iloc[-1]; peak = res.peak_gpu_GB.max()
T(.86, "Requirement", 12, "bold")
T(.83, "Need: train every dataset with every parameter setting at the same time; memory decides how many run together (see GPU_reasoning_report.pdf, section 6).", 10)
T(.80, "Needed for the all-racks workload:  one 80 GB H100-class card or larger; 141-192 GB (H200 / B200) preferred.", 10, "bold")
T(.77, "Why:  the full 2250-rack ridge fit is %.0f GB of float64 data (%.0f GB at p=1500). It does not fit any single card, so it must stream." % (rw.data_GB.iloc[2], rw.data_GB.iloc[3]), 10)
T(.745, "On 80 GB the stream is limited by the host link; 141-192 GB lets float32 data (half the size) stay resident. FP32 accuracy was checked only on small tests.", 10)
rows = []
for nm, gb in CARDS.items():
    free = gb - (8.7 if "5080" in nm else 0)      # 8.7 GB: another job's use measured during the grid run
    rows.append([nm, gb, "%.1f" % free, "%.1f" % (free * .9 / 16 * 1e9 / 1e9), "%d" % int(free * .9 // max(peak, .05)), "yes" if rw.data_GB.iloc[2] <= gb * .9 else "no (stream)", "yes" if rw.data_GB.iloc[2] / 2 <= gb * .9 else "no (stream)"])
ax = f.add_axes([.04, .40, .92, .28]); ax.axis("off"); t = ax.table(cellText=rows, colLabels=["GPU", "memory GB", "free for us GB", "max params (B)", "grid configs\nin parallel", "all-racks\nfp64 fits", "all-racks\nfp32 fits"], loc="upper center", cellLoc="center")
t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.9)
for (r, c), cell in t.get_celld().items():
    if r == 0: cell.set_facecolor("#1b3d6d"); cell.set_text_props(color="white", weight="bold")
ax = f.add_axes([.08, .07, .40, .24]); x = np.arange(len(rw)); ax.bar(x - .2, rw.cpu_s / 3600, .4, label="24-core CPU"); ax.bar(x + .2, rw.h100_sxm_s / 3600, .4, label="H100 SXM (projected)")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(["1 series", "46 racks", "2250 racks", "2250, p=1500"], fontsize=8); ax.set_ylabel("hours per ridge fit"); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.3, axis="y"); ax.set_title("Ridge fit workloads", fontsize=9)
f.text(.53, .33, "Basis and limits", fontsize=10, weight="bold", va="top")
for i, s in enumerate(["Measured on the RTX 5080: grid time, peak memory, CPU-vs-GPU epoch times (grid_geomean_output).", "Projected, not measured: every H100 / H200 / B200 time. Capacity figures are exact; compute and bandwidth are vendor peaks to verify.",
                       "Memory rule of thumb: 16 bytes per parameter (weights, gradients, two Adam moments), 90% of the card usable.", "Today's grid is small: the RTX 5080 already runs it 4x faster than 8 CPU threads, so the H100 case rests on the 2250-rack scale."]):
    f.text(.53, .30 - i * .045, "- " + s, fontsize=8.5, va="top", wrap=True)
f.savefig(os.path.join(H, "GPU_requirement.pdf")); print("ok")
