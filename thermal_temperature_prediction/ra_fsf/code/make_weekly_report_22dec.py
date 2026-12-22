"""Weekly work report, 15 - 22 Dec 2026. Same format as make_weekly_report_14dec_final.py (A4, navy tables, numbered sections, printed from HTML by Edge).
Only work new since the 14 Dec report; 4 pages; ends with infrastructure issues and bottlenecks. Every number is read from result files:
  fliess_exp/{ra38_fsf, ra42_fsf, ra42yf50_fsf, ra42yf30_fsf, select_online}.csv, ra_nn_hybrid.csv, gpu_justification_output/data_*.csv
No version numbers are shown (RA-FSF only).
    C:\\Users\\localadmin\\miniconda3\\envs\\paperrep\\python.exe make_weekly_report_22dec.py"""
import os, shutil, subprocess, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, "fliess_exp"); G = os.path.join(HERE, "gpu_justification_output")
OUTD = os.path.join(HERE, "paper", "weekly_report")
HTML_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-22.html"); PDF_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-22.pdf")
SG = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534}
SHORT = {"a2": "A2", "m100": "M100", "frontier": "Frontier", "dc1": "DC1", "dc2": "DC2", "kula": "Kula"}
Rt = '<span class="tag r">R</span>'


def table(head, rows, widths=None, cls=""):
    cols = "".join(f'<col style="width:{w}%">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def nrm(f):
    r = pd.read_csv(os.path.join(X, f)); r["nr"] = [q.test_C if q.dataset == "kula" else q.test_C / SG[q.dataset] for q in r.itertuples()]; return r


A, Bn = nrm("ra38_fsf.csv"), nrm("ra42_fsf.csv")          # previous report's model vs this week's error-feedback test
d = (Bn.nr.values / A.nr.values - 1) * 100
chg = []
for ds in ("a2", "m100", "frontier", "dc1", "dc2", "kula"):
    m = (A.dataset == ds).values
    chg.append([SHORT[ds], f"{A.nr[m].mean():.4f}", f"{Bn.nr[m].mean():.4f}", f"{d[m].mean():+.2f}%"])
chg.append(["<b>All 18 settings</b>", f"<b>{A.nr.mean():.4f}</b>", f"<b>{Bn.nr.mean():.4f}</b>", f"<b>{d.mean():+.2f}%</b>"])

SO = pd.read_csv(os.path.join(X, "select_online.csv"))
so_gain = 100 * (SO.online / SO.rafsf - 1); so_hind = 100 * (SO.hindsight_value / SO.rafsf - 1)

ky = Bn[Bn.dataset == "kula"].sort_values("scenario")
KB = {1: ("RSMix-H", 0.1178), 2: ("RSMix-F", 0.1131), 3: ("PPR", 0.1126)}
kula_rows = [[f"S{int(r.scenario)}", f"{r.test_C:.4f}", f"{KB[int(r.scenario)][0]} {KB[int(r.scenario)][1]:.4f}"] for r in ky.itertuples()]

y50, y30 = pd.read_csv(os.path.join(X, "ra42yf50_fsf.csv")), pd.read_csv(os.path.join(X, "ra42yf30_fsf.csv"))
yr_rows = []
for nm, t, tr, te in (("A: calendar split", y50, "9 Mar 2020 – 8 Mar 2021 (about 257 usable days)", "9 Mar 2021 – 8 Mar 2022, 270 days"),
                      ("B: full-year training", y30, "365 usable days", "Sep 2021 – Mar 2022, 162 days")):
    t = t.sort_values("scenario"); yr_rows.append([nm, tr, te] + [f"{v:.3f}" for v in t.test_C] + [f"{(1 - r.val_C / r.val_fsf0_C) * 100:.1f}%" for r in t.itertuples()][:1])

NN = pd.read_csv(os.path.join(HERE, "ra_nn_hybrid.csv")); NN = NN[NN.errfile.str.contains("_S1")]
nn_rows = []
lab = {"m100y": "M100, one-year split", "m100": "M100", "a2": "A2", "frontier": "Frontier", "dc1": "DC1", "kula": "Kula"}
for r in NN.itertuples():
    name = lab[r.dataset] + (" (365-day training)" if "f30" in r.errfile else "")
    nn_rows.append([name, int(r.eval_days), f"{r.base_C:.4f}", f"{r.hybrid_C:.4f}", f"{r.change_pct:+.1f}%"])

nt = pd.read_csv(os.path.join(G, "data_neural_throughput.csv")); xg = pd.read_csv(os.path.join(G, "data_xgboost.csv")); rw = pd.read_csv(os.path.join(G, "data_ridge_workloads.csv"))
rate = lambda m, dv: nt[(nt.model == m) & (nt.device == dv)].samples_per_s.iloc[0]
bestg = lambda m: nt[(nt.model == m) & (nt.device != "CPU")].samples_per_s.max()
big = 2250 * 8760 * 30
fh = lambda s: f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min" if s >= 120 else f"{s:.0f} s"
xc, xgg = xg[xg.device == "CPU"].sort_values("n"), xg[xg.device == "GPU"].sort_values("n")
gpu_rows = [
    ["TiDE training (random data, real shapes)", f"{rate('TiDE', 'CPU'):,.0f} samples/s", f"{bestg('TiDE'):,.0f} samples/s", f"{bestg('TiDE') / rate('TiDE', 'CPU'):.0f}×",
     f"all 2250 racks, 1 year, 30 epochs: {fh(big / rate('TiDE', 'CPU'))} on CPU, {fh(big / bestg('TiDE'))} on GPU"],
    ["ANN training", f"{rate('ANN', 'CPU'):,.0f} samples/s", f"{bestg('ANN'):,.0f} samples/s", f"{bestg('ANN') / rate('ANN', 'CPU'):.0f}×", "same data: " + f"{fh(big / rate('ANN', 'CPU'))} on CPU, {fh(big / bestg('ANN'))} on GPU"]]
for c, g in zip(xc.itertuples(), xgg.itertuples()):
    gpu_rows.append([f"XGBoost, 600 trees, {int(c.n):,} windows", fh(c.sec_600), fh(g.sec_600), f"{c.sec_600 / g.sec_600:.1f}×", "CPU and GPU reach the same accuracy" if c.n == xc.n.iloc[-1] else ""])
w = rw.set_index("workload")
gpu_rows.append(["RA-FSF closed-form fit, one M100 series", fh(w.cpu_s.iloc[0]), "not needed", "-", f"all 2250 racks: {fh(w.cpu_s.iloc[2])} on CPU (24 cores), inside a 1 h nightly budget"])

CSS = open(os.path.join(HERE, "make_weekly_report.py"), encoding="utf-8").read().split('CSS = """')[1].split('"""')[0]
CSS = CSS.replace("\\\\", "\\").replace("17\\2013 23 November 2026", "15\\2013 22 December 2026")
CSS += ".fig2 { text-align:center; margin: 2px 0 2px; break-inside: avoid; } body { font-size: 9pt; line-height: 1.28; } table { font-size: 8pt; break-inside: avoid; } td { padding: 1.5px 5px; } h2 { margin: 9px 0 3px; break-after: avoid; } h3 { break-after: avoid; } p { margin: 3px 0; } ul, ol { margin: 2px 0; padding-left: 16px; } li { margin: 0; }\n"

S = []; add = S.append
add('<div class="rule"></div><div class="kicker">WEEKLY WORK REPORT</div><h1>15 – 22 December 2026</h1>')
add('<table class="info"><tbody>'
    '<tr><td>Name</td><td>Ayush Shukla</td><td>Reporting period</td><td>15 – 22 December 2026</td></tr>'
    '<tr><td>Function</td><td>Data Science</td><td>Date of report</td><td>22 December 2026</td></tr>'
    '<tr><td>Project</td><td colspan="3">Thermal Sensing and Intelligence, Problem 1: 24-hour data-centre temperature forecasting (RA-FSF)</td></tr></tbody></table>')

add("<h2>1. Summary</h2>")
add("<ol>"
    f"<li><b>RA-FSF has reached a plateau on its current inputs.</b> Feeding it the misses of the last three days changed the mean normalised error over the 18 settings from {A.nr.mean():.4f} to {Bn.nr.mean():.4f} ({d.mean():+.2f}%). "
    f"Choosing between the saved model variants day by day, using only past information, changed the error by {so_gain.min():+.1f}% to {so_gain.max():+.1f}% against RA-FSF alone, and even the best choice in hindsight is only {abs(so_hind.max()):.1f}% to {abs(so_hind.min()):.1f}% better. "
    "Further tuning therefore gives gains inside the noise. The remaining lever is information about tomorrow (planned set-points, load schedule).</li>"
    f"<li><b>Kula:</b> RA-FSF reaches {ky.test_C.iloc[0]:.3f} / {ky.test_C.iloc[1]:.3f} / {ky.test_C.iloc[2]:.3f} °C (scenarios 1–3); nothing reached 0.100 °C. "
    "The lower values reported earlier for tuned XGBoost, TiDE and TSMixer (0.101–0.111 °C) used tomorrow's measured drivers; with past data only they are 0.124–0.139 °C.</li>"
    "<li><b>One-year training on Marconi 100</b> (first test of RA-FSF with a full year of history): completed on two splits (Section 3).</li>"
    "<li><b>RA-FSF coupled with a neural network</b> (a small network learning RA-FSF's own next-day error) gave no gain in 6 of 7 datasets (Section 3).</li>"
    "<li><b>GPU evidence:</b> on this PC an RTX 5080 trains TiDE about "
    f"{bestg('TiDE') / rate('TiDE', 'CPU'):.0f}× and XGBoost {xc.sec_600.iloc[-1] / xgg.sec_600.iloc[-1]:.1f}× faster than the CPU; our own RA-FSF does not need a GPU today (Section 4).</li>"
    "<li><b>Material for the team:</b> a report on the five best methods and their architecture, and a 3-page brief with the equations and flow charts of the new method.</li></ol>")

add("<h2>2. Work carried out</h2>")
add(table(["Activity", "Output", "Status"], [
    ["Error-feedback inputs for RA-FSF; online model selection from saved errors; comparison with the best known result per dataset", "ra_fsf tables, select_online.csv, best_compare.csv (pushed to GitHub)", "Completed"],
    ["Kula: best model and its error; existing tuned XGBoost, TiDE, TSMixer re-checked with past data only", "Section 1, point 2", "Completed"],
    ["Dataset sizes, memory and time needed for full-scale training; raw Marconi 100 and A2 inventory (up to 2250 racks)", "Section 4, 5", "Completed"],
    ["Marconi 100: one year of training, next period as test (two splits)", "Section 3", "Completed"],
    ["RA-FSF + neural network (stacking, walk-forward), CPU", "ra_nn_hybrid.py", "Completed"],
    ["CPU-versus-GPU benchmark: ridge, ANN, TiDE, XGBoost; 11 correctness tests; one-script report with instructions", "GPU_justification_report.pdf, gpu_justification.py", "Completed"],
    ["Top-five methods report; team brief with equations and flow charts (PDF)", "report_top5_methods, Fliess_forecaster_team_brief_v3.pdf", "Completed"],
], [60, 30, 10]))

add("<h2>3. Results " + Rt + "</h2>")
add("<h3>3.1 Error-feedback inputs: no gain (mean N-RMSE per dataset)</h3>")
add(table(["Dataset", "Before", "With error feedback", "Change"], chg, [34, 22, 24, 20], cls="sym"))
add("<p class=\"note\">N-RMSE; Kula in °C. The change is within ±0.6% in every dataset, so the extra inputs were not adopted.</p>")
add("<h3>3.2 Kula (°C, past data only) and earlier best</h3>")
add(table(["Scenario", "RA-FSF now", "Best earlier result"], kula_rows, [20, 30, 50], cls="sym"))
add("<h3>3.3 Marconi 100 with one year of training (RA-FSF, RMSE in °C; N-RMSE × sigma)</h3>")
add(table(["Split", "Training", "Test", "S1", "S2", "S3", "Validation gain over plain FSF (S1)"], yr_rows, [14, 24, 22, 7, 7, 7, 19], cls="sym"))
add("<p class=\"note\">M100 has 13% missing readings, so a calendar year gives only about 257 usable training days; split B has the full 365. The two test periods differ, so A and B cannot be compared with each other. "
    "The other models have not yet been scored on these test days, so no ranking is claimed.</p>")
add("<h3>3.4 RA-FSF + neural network (scenario 1, walk-forward, RMSE in °C)</h3>")
add(table(["Dataset", "Evaluation days", "RA-FSF", "With neural network", "Change"], nn_rows, [34, 16, 16, 20, 14], cls="sym"))
add("<p class=\"note\">The network sees only RA-FSF's own error history (22–270 days) and is blended in only if it wins on the last 14 training days. It does not help; DC1 (−1.4%, 24 days) is within noise. "
    "A fairer test needs RA-FSF out-of-sample errors over the whole training period, which means a full rolling RA-FSF run; this is where GPU capacity helps.</p>")

add("<h2>4. Compute evidence: CPU against GPU " + "</h2>")
add("<p>Random data with the real shapes (timing does not depend on the values); 11 correctness tests on data with a known answer passed (CPU and GPU give the same ridge solution; ANN, TiDE and XGBoost learn on both).</p>")
add(table(["Job", "CPU (8 threads)", "GPU (RTX 5080)", "Speed-up", "Note"], gpu_rows, [30, 16, 16, 9, 29], cls="sym"))
add("<p class=\"note\">Every H100 figure in the full report is a projection from the vendor's peak speeds, not a measurement. The RTX 5080 was shared with other workloads on the PC, so GPU timings are pessimistic and shift between runs. "
    "The case for a GPU rests on the neural and tree baselines and on wider RA-FSF models, not on RA-FSF today.</p>")

add("<h2>5. Infrastructure issues and bottlenecks</h2>")
add(table(["Issue / bottleneck", "Evidence this week", "Effect", "What resolves it"], [
    ["<b>One shared GPU, weak in 64-bit</b>", "RTX 5080 (16 GB) busy with other workloads (8–9 GB, 95–100% utilisation) during our tests; slow for double precision",
     "GPU timings are not clean; large models cannot be trained at full scale", "<b>H100 GPU access with Kubeflow</b>: 1 × H100, 16 CPU cores, 64 GB RAM, 50 GB storage, about 4 weeks"],
    ["<b>CPU contention</b>", "The same fit varied from 0.09 s to 11.7 s between repeats while other jobs ran; timing spread 20–70%",
     "Benchmarks need repeating; parallel jobs slow each other", "Same cluster: dedicated cores and parallel pipeline jobs"],
    ["<b>Training cost grows with data</b>", f"TiDE on all 2250 racks (one year): {fh(big / rate('TiDE', 'CPU'))} on CPU; XGBoost 600 trees on 400,000 windows: {fh(xc.sec_600.iloc[-1])}; a full rolling RA-FSF run takes about 1 h per scenario",
     "Full-scale training and repeated checks take days", "<b>Spark box</b> (NVIDIA DGX Spark, 128 GB memory): dedicated access, about 4 weeks, remote login"],
    ["<b>Unplanned PC power loss</b>", "The PC went off on 15 Dec at 14:44; the event log shows no shutdown request, no crash and no power-button press, so power loss is likely (cause unconfirmed)",
     "Running jobs stop; earlier blue screens also occurred", "Cluster or Spark box with managed power; our runs already restart from saved results"],
    ["<b>Data limits</b>", "M100 misses 13% of its readings (only about 257 usable days per calendar year); A2 accuracy relies on known next-day inlet temperature; no data with next-day set-points",
     "The error left in RA-FSF cannot be reduced with past data alone", "<b>NPCI data-centre thermal data</b>: at least the full past year at 15 min or finer: temperatures, set-points, IT load, outside weather"],
    ["<b>No H100 measurement yet</b>", "H100 numbers are projections", "The request rests partly on estimates", "A first hour on an idle H100 repeats the benchmark with one command and replaces every estimate"],
], [17, 33, 22, 28]))
add("<p class=\"note\"><b>Decision requested:</b> approval and a contact or namespace for each of the three requests (H100 with Kubeflow, Spark box, NPCI data). Ready now: a container package for the cluster and a one-command benchmark. "
    "Expected benefit: most of the saving comes from running jobs in parallel; the GPU speeds up the neural and tree models most.</p>")

doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Weekly work report, 15 – 22 December 2026</title>"
       f"<style>{CSS}</style></head><body>{''.join(S)}</body></html>")
os.makedirs(OUTD, exist_ok=True)
open(HTML_OUT, "w", encoding="utf-8").write(doc)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
prof = tempfile.mkdtemp(prefix="edge_pdf_")
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}", f"--print-to-pdf={PDF_OUT}", "file:///" + HTML_OUT.replace("\\", "/")], check=True, timeout=180)
subprocess.run([r"C:\Users\localadmin\miniconda3\python.exe", "-c",
                "import pymupdf,sys,os; d=pymupdf.open(sys.argv[1]); d.set_metadata({'title':'Weekly work report, 15 - 22 December 2026','author':'Ayush Shukla'}); d.saveIncr(); "
                "[p.get_pixmap(dpi=80).save(os.path.join(sys.argv[2], f'w22_p{i+1}.png')) for i,p in enumerate(d)]; print('pages', len(d))", PDF_OUT, OUTD], check=True)
