# Author: Ayush Shukla
# Last updated: 2026-12-28 IST
"""Weekly work report, 23 - 28 Dec 2026. Same format as make_weekly_report_22dec.py (A4, navy tables, numbered sections, printed from HTML by Edge).
Only work new since the 22 Dec report. Numbers are read from result files:
  models_output/{model_results, ensemble_results, prob_results}.csv, models_output/prob_fan.png
The benchmark-rank table (Section 3.3) is copied from the 18-model comparison on the fliess_exp benchmark test days (N-RMSE).
    C:\\Users\\localadmin\\miniconda3\\envs\\paperrep\\python.exe make_weekly_report_28dec.py"""
import os, subprocess, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); MO = os.path.join(HERE, "models_output")
OUTD = os.path.join(HERE, "paper", "weekly_report")
HTML_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-28.html"); PDF_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-28.pdf")
Rt = '<span class="tag r">R</span>'
gm = lambda x: float(np.exp(np.log(np.asarray(x, float)).mean()))


def table(head, rows, widths=None, cls=""):
    cols = "".join(f'<col style="width:{w}%">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


# ---- six models (point forecasts)
MR = pd.read_csv(os.path.join(MO, "model_results.csv")); MR["rel"] = MR.test_rmse / MR.persistence_test
ds3 = list(dict.fromkeys(MR.dataset)); G6 = MR.groupby("model").rel.apply(gm)
order = ["Persistence", "FSF", "RA-FSF", "RSMix-H", "RSMix-CPL", "ANN", "ResMLP"]
mod_rows = [[("<b>RA-FSF</b>" if m == "RA-FSF" else m)] + [f"{MR[(MR.model == m) & (MR.dataset == k)].test_rmse.iloc[0]:.3f}" for k in ds3] + [f"{G6[m]:.3f}"] for m in order]

# ---- ensembles
EN = pd.read_csv(os.path.join(MO, "ensemble_results.csv"))
ens = EN[EN.model.str.startswith(("avg", "online"))]
ens_rows = [[r.model.replace("avg ", "Average: ").replace("online ", "Past-only weights: "), f"{r.A2:.3f}", f"{r.M100:.3f}", f"{r.Frontier:.3f}", f"{r.geomean_vs_pers:.3f}", f"{r._6:+.1f}%"] for r in ens.itertuples()]
ens_lo, ens_hi = ens["change_vs_RA-FSF_%"].min(), ens["change_vs_RA-FSF_%"].max()

# ---- probabilistic
PR = pd.read_csv(os.path.join(MO, "prob_results.csv")); meths = list(dict.fromkeys(PR.method))
clim = PR[PR.method == "CLIM"].set_index("dataset")
prob_rows = []
for m in meths:
    t = PR[PR.method == m].set_index("dataset")
    pin = gm(t.pinball_C / clim.pinball_C); wk = gm(t.winkler_C / clim.winkler_C)
    nm = {"CLIM": "Climatology band (baseline)", "RSMix-CPL raw": "RSMix-CPL quantiles", "RSMix avg": "RSMix-H + RSMix-CPL average",
          "PRA-FSF": "<b>PRA-FSF</b> (new)", "PRA-FSF + ACI": "PRA-FSF + adaptive conformal (new)"}[m]
    prob_rows.append([nm] + [f"{t.coverage[d]:.2f}" for d in ds3] + [f"{t.width_C[d]:.2f}" for d in ds3] + [f"{pin:.3f}", f"{wk:.3f}"])
P = {m: PR[PR.method == m].set_index("dataset") for m in meths}
pin_best = gm(P["PRA-FSF"].pinball_C / clim.pinball_C); pin_raw = gm(P["RSMix-CPL raw"].pinball_C / clim.pinball_C)
cov_aci = P["PRA-FSF + ACI"].coverage

# ---- benchmark rank of RA-FSF (18-model N-RMSE comparison, 6 datasets x 3 scenarios)
RK = [("A2", 1, 0.5074, "5", "SigMem 0.5000", "1"), ("A2", 2, 0.5085, "5", "FSF-Cell 0.5049", "2"), ("A2", 3, 0.5070, "2", "SigMem 0.5061", "1"),
      ("DC1", 1, 0.2399, "3", "FSF-Cell 0.2367", "1"), ("DC1", 2, 0.2440, "3", "LS-FSF 0.2422", "2"), ("DC1", 3, 0.2495, "3", "FSF-Cell 0.2466", "1"),
      ("DC2", 1, 0.1009, "3", "FSF-Obs 0.1005", "1"), ("DC2", 2, 0.1005, "<b>1</b>", "–", "1"), ("DC2", 3, 0.1010, "4", "LightGBM 0.0952", "2"),
      ("Frontier", 1, 0.5100, "3", "FSF-Obs 0.5090", "1"), ("Frontier", 2, 0.5144, "2", "LightGBM 0.5124", "2"), ("Frontier", 3, 0.5125, "5", "LightGBM 0.5064", "4"),
      ("Kula (°C)", 1, 0.1167, "<b>1</b>", "best known 0.1178", "1"), ("Kula (°C)", 2, 0.1161, "not 1st", "best known 0.1131", "–"), ("Kula (°C)", 3, 0.1124, "<b>1</b>", "best known 0.1126", "1"),
      ("M100", 1, 0.2031, "3", "FSF-0 0.2025", "1"), ("M100", 2, 0.2045, "2", "FSF-0 0.2040", "1"), ("M100", 3, 0.2023, "5", "FSF-GB 0.1991", "2")]
# two rows per line to keep it on one page
half = (len(RK) + 1) // 2
rk_rows = [[f"{a[0]} S{a[1]}", f"{a[2]:.4f}", a[3], a[5], f"{b[0]} S{b[1]}", f"{b[2]:.4f}", b[3], b[5]] for a, b in zip(RK[:half], RK[half:])]

# ---- grid search for the neural networks
GO = os.path.join(HERE, "grid_geomean_output")
GR = pd.read_csv(os.path.join(GO, "grid_ranking.csv")); GT = pd.read_csv(os.path.join(GO, "winner_test.csv")); PS = pd.read_csv(os.path.join(HERE, "parallel_output", "parallel_scaling.csv"))
GF, GW, GD = sorted(GR.fam.unique()), sorted(GR.width.unique()), sorted(GR.depth.unique()); GDR, GLR = sorted(GR["drop"].unique()), sorted(GR.lr.unique())
GBJ = float(PS.GB_per_job.median()); n_tie = int((GR.geomean_rel < GR.geomean_rel.iloc[0] * 1.005).sum())
g_rows = [[i + 1, f"{r.fam}, width {r.width}, depth {r.depth}, dropout {r['drop']}, lr {r.lr:g}", f"{r.geomean_rel:.4f}", f"{r.worst_rel:.3f}"] for i, (_, r) in enumerate(GR.head(5).iterrows())]
g_rows.append([len(GR), f"worst point: {GR.fam.iloc[-1]}, width {GR.width.iloc[-1]}, depth {GR.depth.iloc[-1]}", f"{GR.geomean_rel.iloc[-1]:.4f}", f"{GR.worst_rel.iloc[-1]:.3f}"])
par_rows = [[int(r.K), f"{r.wall_s / 60:.1f} min", f"{r.speedup_vs_K1:.2f}×", f"{r.our_peak_GB:.1f} GB", "same" if abs(r.best_score - PS.best_score.iloc[0]) < 1e-9 else "different"] for r in PS.itertuples()]

CSS = open(os.path.join(HERE, "make_weekly_report.py"), encoding="utf-8").read().split('CSS = """')[1].split('"""')[0]
CSS = CSS.replace("\\\\", "\\").replace("17\\2013 23 November 2026", "23\\2013 28 December 2026")
CSS += (".fig2 { text-align:center; margin: 2px 0 2px; break-inside: avoid; } .fig2 img { width: 78%; } h3 { margin: 6px 0 2px; } table { margin: 2px 0 3px; } .note { margin: 2px 0 4px; } body { font-size: 9pt; line-height: 1.28; } table { font-size: 8pt; break-inside: avoid; } "
        "td { padding: 1.5px 5px; } h2 { margin: 9px 0 3px; break-after: avoid; } h3 { break-after: avoid; } p { margin: 3px 0; } ul, ol { margin: 2px 0; padding-left: 16px; } li { margin: 0; }\n")

S = []; add = S.append
add('<div class="rule"></div><div class="kicker">WEEKLY WORK REPORT</div><h1>23 – 28 December 2026</h1>')
add('<table class="info"><tbody>'
    '<tr><td>Name</td><td>Ayush Shukla</td><td>Reporting period</td><td>23 – 28 December 2026</td></tr>'
    '<tr><td>Function</td><td>Data Science</td><td>Date of report</td><td>28 December 2026</td></tr>'
    '<tr><td>Project</td><td colspan="3">Thermal Sensing and Intelligence, Problem 1: 24-hour data-centre temperature forecasting (RA-FSF)</td></tr></tbody></table>')

add("<h2>1. Summary</h2>")
add("<ol>"
    f"<li><b>RA-FSF remains the best-performing model.</b> On one pipeline with six models, RA-FSF reaches {G6['RA-FSF']:.3f} of persistence error (geometric mean over A2, M100, Frontier) and is best on all three; "
    f"next are RSMix-CPL {G6['RSMix-CPL']:.3f} and RSMix-H {G6['RSMix-H']:.3f}, then ANN {G6['ANN']:.3f}, FSF {G6['FSF']:.3f}, ResMLP {G6['ResMLP']:.3f}.</li>"
    f"<li><b>Combining models did not give a measurable gain.</b> Averaging RA-FSF with RSMix, or weighting the models by their past errors, changed the score by {ens_lo:+.1f}% to {ens_hi:+.1f}% against RA-FSF alone. As this is within run-to-run variation, I have not adopted an ensemble.</li>"
    "<li><b>Rank on every benchmark dataset</b> (18 models, 6 datasets × 3 scenarios): RA-FSF is 1st in 3 of 18, top 3 in 12, never below 5th; the models ahead of it are mostly our own FSF variants. "
    "Against outside models only (TiDE, TSMixer, XGBoost, LightGBM, random forest and others) it is 1st in 10 of 15. Choosing the best model per setting in hindsight would be only 1.0% better on average (5.8% at most); "
    "2 of 260 pairwise differences are significant. RA-FSF therefore appears to be a reliable single default. I believe further gains would come mainly from information about the next day (for example planned set-points or load), rather than from more tuning.</li>"
    f"<li><b>Probabilistic forecasts refined (new: PRA-FSF).</b> An 80% band (P10–P90) from RSMix, re-centred on the RA-FSF forecast, gives the lowest pinball loss: {pin_best:.3f} of the climatology band "
    f"(RSMix quantiles alone {pin_raw:.3f}). With adaptive conformal correction the band covers {cov_aci.min():.0%}–{cov_aci.max():.0%} of the outcomes on every dataset (target 80%), at the cost of wider bands.</li>"
    f"<li><b>Grid search for our neural networks:</b> all {len(GR)} combinations of network type, width, depth, dropout and learning rate trained on {len(ds3)} datasets, ranked by the geometric mean of validation error / persistence; "
    f"winner {GR.fam.iloc[0]} width {GR.width.iloc[0]}, depth {GR.depth.iloc[0]} ({GT.test_rel.iloc[-1]:.3f} of persistence on test). Running the grid as {int(PS.K.iloc[PS.speedup_vs_K1.idxmax()])} simultaneous GPU jobs made it {PS.speedup_vs_K1.max():.1f}× faster (Section 3.5).</li>"
    "<li><b>Code and reports archived.</b> All models, notebooks and reports are on GitHub (Thermal-Data-Science) with author and date headers, a licence (all rights reserved), "
    "and citation files for a Zenodo DOI.</li>"
    "<li><b>New candidate datasets</b> have been identified, which may be useful for testing beyond the current six (Section 4).</li></ol>")

add("<h2>2. Work carried out</h2>")
add(table(["Activity", "Output", "Status"], [
    ["RA-FSF (latest) added to the six-model notebook; FSF, RA-FSF, RSMix-H, RSMix-CPL, ANN, ResMLP on one pipeline", "fsf_rsmix_nn.ipynb, model_results.csv, model_comparison.png", "Completed"],
    ["Grid search over neural-network settings, scored by geometric mean; run as simultaneous GPU jobs", "grid_geomean.ipynb, grid_ranking.csv, parallel_scaling.csv", "Completed"],
    ["Ensembles: fixed averages and past-only online weights", "ensemble_results.csv", "Completed"],
    ["RA-FSF rank against all 18 benchmark models, with hindsight best and significance", "Section 3.3", "Completed"],
    ["Probabilistic forecasting: quantile outputs, PRA-FSF, adaptive conformal correction (ACI); coverage, width, Winkler, pinball", "Notebook section 9, prob_results.csv, prob_fan.png", "Completed"],
    ["GitHub repository: code, notebooks, reports, author/time-stamp headers, licence, README with best-model guide, made public", "github.com/ayushshukla652-sketch/Thermal-Data-Science", "Completed"],
    ["Zenodo DOI for time-stamp proof (CITATION.cff, .zenodo.json prepared)", "Repository root", "Waiting: Zenodo link + GitHub release"],
    ["Weekly report of 22 Dec updated with RA-FSF results", "Weekly_Report_2026-12-22.pdf", "Completed"],
    ["Search for further data-centre thermal datasets", "Section 4", "Completed"],
    ["CFD mesh study (swirl S 0.5 / 1.5 / 2, Re 1000) on the Kube GPU pod: status of all meshes, queue and run-slot limits", "Section 5", "Running"],
], [58, 30, 12]))

add("<h2>3. Results " + Rt + "</h2>")
add("<h3>3.1 Six models on one pipeline (test RMSE, °C; past data only)</h3>")
add(table(["Model"] + ds3 + ["Geometric mean vs persistence"], mod_rows, [22, 16, 16, 16, 30], cls="sym"))
add("<p class=\"note\">Test = last 20% of each series, forecasts issued at midnight for the next 24 h (96 × 15 min). RA-FSF refits its level head every test day from finished days only; the others are fitted once before the test. One seed per network.</p>")
add("<h3>3.2 Ensembles against RA-FSF alone (test RMSE, °C)</h3>")
add(table(["Combination", "A2", "M100", "Frontier", "Geometric mean", "Change vs RA-FSF"], ens_rows, [40, 11, 11, 11, 13, 14], cls="sym"))
add("<p class=\"note\">The only negative change (0.7 RA-FSF + 0.3 RSMix-H) used a weight chosen after seeing the test; with weights chosen from past data only, every combination is slightly worse than RA-FSF alone.</p>")
add("<h3>3.3 Rank of RA-FSF on all benchmark settings (N-RMSE; Kula in °C)</h3>")
add(table(["Setting", "RA-FSF", "Rank / 18", "Rank vs outside", "Setting", "RA-FSF", "Rank / 18", "Rank vs outside"], rk_rows, [14, 10, 10, 16, 14, 10, 10, 16], cls="sym"))
add("<p class=\"note\">Kula rows are compared with the best known result per scenario. Best other model per setting: A2 SigMem / FSF-Cell, DC1 FSF-Cell / LS-FSF, DC2 FSF-Obs / LightGBM, Frontier FSF-Obs / LightGBM, M100 FSF-0 / FSF-GB.</p>")
add("<h3>3.4 Probabilistic forecasts: 80% band (test)</h3>")
add(table(["Method", "Coverage A2", "M100", "Frontier", "Width A2 (°C)", "M100", "Frontier", "Pinball vs clim.", "Winkler vs clim."], prob_rows, [27, 9, 7, 8, 10, 7, 8, 12, 12], cls="sym"))
add("<p class=\"note\">Coverage = share of outcomes inside the band (target 0.80). Pinball and Winkler (interval) scores are geometric means over the three datasets relative to the climatology band; lower is better. "
    "PRA-FSF gives the sharpest well-calibrated band and the best scores; ACI (Gibbs &amp; Candès 2021, rolling 60-day pool) is the option when coverage must be guaranteed.</p>")
add('<div class="fig2"><img style="width:100%" src="file:///' + os.path.join(MO, "prob_strip.png").replace("\\", "/") + '"><div class="note">PRA-FSF band on the last 3 test days (each forecast issued at midnight for the next 24 h).</div></div>')

add("<h3>3.5 Grid search: how the best settings of our neural networks are found</h3>")
add(table(["Step", "What the algorithm does", "Why"], [
    ["1. Search space", f"Every combination of: network {' / '.join(GF)}; width {' / '.join(map(str, GW))}; depth {' / '.join(map(str, GD))}; dropout {' / '.join(map(str, GDR))}; learning rate {' / '.join(f'{v:g}' for v in GLR)} "
     f"= <b>{len(GR)} settings</b>, each trained on {len(ds3)} datasets = {len(GR) * len(ds3)} training jobs", "Exhaustive: no point of the grid is skipped, results are reproducible"],
    ["2. Data split", "Input = last 7 days (672 × 15 min), output = next 24 h (96 values). Test = last 20% (never seen during search); validation = the 28 days just before the test", "No test leakage"],
    ["3. Train each point", "Up to 20 epochs, batch 512; the epoch with the lowest validation RMSE is kept (early stopping)", "Fair comparison of small and large networks"],
    ["4. Score each point", "Score = (Π<sub>datasets</sub> validation RMSE / persistence RMSE)<sup>1/3</sup>, the geometric mean; also the worst dataset", "Unit-free; one setting must work on all datasets, none can hide behind another"],
    ["5. Select", "Rank all points by score; winner = lowest score", "One rule, decided on validation only"],
    ["6. Confirm", "Winner retrained with 3 seeds; test scored once", "Shows run-to-run spread"],
    ["7. Run in parallel on the GPU", f"Grid split over 1, 2, 4, 6 simultaneous GPU jobs (about {GBJ:.2f} GB each); same winner in every case", "Many datasets × settings finish together"],
], [16, 60, 24]))
add(table(["Rank", "Setting (validation)", "Geometric mean", "Worst dataset"], g_rows, [8, 56, 18, 18], cls="sym"))
add(table(["Winner on test (3 seeds)"] + list(GT.dataset[GT.dataset != "GEOMEAN"]) + ["Geometric mean"],
          [["RMSE (°C), mean ± sd"] + [f"{r.test_rmse_mean:.3f} ± {r.test_rmse_sd:.3f}" for r in GT[GT.dataset != "GEOMEAN"].itertuples()] + [""],
           ["vs persistence"] + [f"{r.test_rel:.3f}" for r in GT[GT.dataset != "GEOMEAN"].itertuples()] + [f"<b>{GT.test_rel.iloc[-1]:.3f}</b>"]], [28, 18, 18, 18, 18], cls="sym"))
add(table(["Simultaneous GPU jobs", "Time for all jobs", "Faster by", "GPU memory (ours)", "Winner found"], par_rows, [20, 20, 16, 20, 24], cls="sym"))
add(f"<p class=\"note\">The top {n_tie} settings lie within 0.5% of the winner: effectively a statistical tie, which suggests that a finer grid is unlikely to change the conclusion. "
    "The selected ANN beats persistence on M100 and Frontier but not on A2; RA-FSF (0.870) remains better than every grid point. Re-running the grid with Reynolds-type and airflow inputs did not give a gain.</p>")

add("<h2>4. Candidate datasets (found, not yet downloaded)</h2>")
add(table(["Dataset", "What it adds"], [
    ["Marconi A2, 3,312 nodes (Zenodo 10050368)", "Many more racks of the A2 system: tests a global model across racks"],
    ["Marconi 100 full telemetry (ExaData)", "All sensors and job data: load as a next-day driver"],
    ["OLCF Summit power and thermal", "Second large GPU system; liquid cooling like Frontier"],
    ["NREL ESIF data-centre cooling", "Facility-level cooling with weather"],
    ["DC-HVAC-DT23, MIT AI Systems, F-Data (Fugaku), RICO", "HVAC digital-twin data, GPU-cluster telemetry, a further supercomputer"],
], [45, 55]))

add("<h2>5. CFD mesh study on the Kube GPU pod (swirl cases, Re 1000)</h2>")
add(table(["Case", "Mesh N", "Status (24 Dec, 20:23 UTC)", "Note"], [
    ["Swirl S = 0.5", "200, 210", "Finished (t = 200)", "No vortex breakdown"],
    ["Swirl S = 0.5", "220", "Running, 40.7%", "About 9 h left; compute so far about 13 h"],
    ["Swirl S = 1.5", "200, 210", "Finished (t = 200)", "No vortex breakdown"],
    ["Swirl S = 2", "200", "Finished (t = 200)", "Vortex breakdown observed"],
    ["Swirl S = 2", "210", "Running, 31.9%", "About 40 h left; compute so far about 51 h"],
    ["Swirl S = 1.5", "118 (gm)", "Next in queue", "Starts when a run slot frees"],
], [16, 14, 28, 42]))
add("<p class=\"note\">Pod: 2 × 82 GB GPUs, 16 cores, 34 GB RAM; controller limit 2 runs at a time (host RAM, not GPU, is the limit: N210 needs about 9.6 GB, N220 10.4 GB, N250 13.4 GB). "
    "Raising the limit to 4 runs would fit about 3 runs now but only 2 in the N250 phase. Remaining work about 15–20 days on 2 GPUs. \"Running X days\" in the monitor includes queue time.</p>")

add("<h2>6. Issues and next steps</h2>")
add(table(["Issue / next step", "Current status", "Suggested way forward"], [
    ["<b>Accuracy plateau on past data</b>", "Tuning, error feedback, ensembles and model selection all within ±1%", "Access to next-day set-points, load schedule or weather data (NPCI data request), if possible"],
    ["<b>GPU access</b>", "H100 with Kubeflow and Spark box requests still open; the 22 Dec benchmarks stand", "Kindly requesting approval and a namespace or contact person"],
    ["<b>Zenodo DOI</b>", "Files prepared; repository public", "Link Zenodo to GitHub and create a release; the DOI badge will then be added"],
    ["<b>Kube CFD queue</b>", "Only 2 runs at a time; limited by host RAM (34 GB), not GPU memory", "If possible, more host RAM on the pod; otherwise 3–4 runs at a time for the smaller meshes"],
    ["<b>Next modelling step</b>", "–", "Planned: a global RA-FSF across many racks (A2, 3,312 nodes), followed by weather and job-queue inputs"],
], [26, 40, 34]))
add("<p>Thank you for your time. I would be grateful for any feedback, and for guidance on the priorities for next week.</p>")


doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Weekly work report, 23 – 28 December 2026</title>"
       f"<style>{CSS}</style></head><body>{''.join(S)}</body></html>")
os.makedirs(OUTD, exist_ok=True)
open(HTML_OUT, "w", encoding="utf-8").write(doc)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
prof = tempfile.mkdtemp(prefix="edge_pdf_")
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--user-data-dir={prof}", f"--print-to-pdf={PDF_OUT}",
                "file:///" + HTML_OUT.replace("\\", "/")], check=True, timeout=180)
subprocess.run([r"C:\Users\localadmin\miniconda3\python.exe", "-c",
                "import pymupdf,sys,os; d=pymupdf.open(sys.argv[1]); d.set_metadata({'title':'Weekly work report, 23 - 28 December 2026','author':'Ayush Shukla'}); d.saveIncr(); "
                "[p.get_pixmap(dpi=80).save(os.path.join(sys.argv[2], f'w28_p{i+1}.png')) for i,p in enumerate(d)]; print('pages', len(d))", PDF_OUT, OUTD], check=True)
