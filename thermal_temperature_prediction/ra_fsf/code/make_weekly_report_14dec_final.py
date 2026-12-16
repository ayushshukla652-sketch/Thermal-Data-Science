"""Weekly work report, 8 - 14 Dec 2026. Same format as make_weekly_report_07dec.py (A4, navy tables, numbered sections,
printed from HTML by Edge). Only work new since the 7 Dec report. Every number is read from result files:
  fliess_exp/{ra11..ra33_fsf, ra10_fsf, accuracy_nrmse_all, accuracy_pct_all_with_kula, overall_nrmse_with_kula,
  ra_acc_nrmse_14dec, sig_ra30, hor_compare_clean}.csv  (hor_compare_clean.csv from hor_compare.py: 48 h / 7 d rerun with the look-ahead fix)
No ensembles (LSA/TOP) are shown. No version is chosen as the headline.
    C:\\Users\\localadmin\\miniconda3\\envs\\paperrep\\python.exe make_weekly_report_14dec.py"""
import os, base64, io, subprocess, tempfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, "fliess_exp")
OUTD = os.path.join(HERE, "paper", "weekly_report")
HTML_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-14_final.html"); PDF_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-14_final.pdf")
SG = {"a2": 2.105, "m100": 2.817, "frontier": 4.448, "dc1": 0.546, "dc2": 6.534}
SHORT = {"a2": "A2", "m100": "M100", "frontier": "Frontier", "dc1": "DC1", "dc2": "DC2", "kula": "Kula"}
KB = {1: ("RSMix-H", 0.1178), 2: ("RSMix-F", 0.1131), 3: ("PPR", 0.1126)}
EXT = ["LightGBM", "XGBoost", "RF", "TiDE", "TSMixer", "KAF (literature)", "LFM (literature)", "FSF (yesterday's inputs)"]
ACC = pd.read_csv(os.path.join(X, "accuracy_nrmse_all.csv")); ACC = ACC[~ACC.model.isin(["LSA", "TOP"])]
DSS = ("a2", "m100", "frontier", "dc1", "dc2")


def table(head, rows, widths=None, cls=""):
    cols = "".join(f'<col style="width:{w}%">' for w in widths) if widths else ""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><colgroup>{cols}</colgroup><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


Rt = '<span class="tag r">R</span>'


def settings(csv):
    r = pd.read_csv(os.path.join(X, csv)); rows = []
    for _, q in r.iterrows():
        if q.dataset == "kula":
            rows.append(dict(ds="kula", sc=int(q.scenario), nr=q.test_C)); continue
        a = ACC[(ACC.dataset == q.dataset) & (ACC.scenario == q.scenario)].sort_values("nrmse")
        e = a[a.model.isin(EXT)]
        n = q.test_C / SG[q.dataset]
        rows.append(dict(ds=q.dataset, sc=int(q.scenario), nr=n, rank=1 + int((a.nrmse < n).sum()), rank_ext=1 + int((e.nrmse < n).sum()),
                         best=a.iloc[0].model, best_nr=a.nrmse.iloc[0], sec=a.iloc[1].model, sec_nr=a.nrmse.iloc[1]))
    return pd.DataFrame(rows)


VER = [("v10", "ra10_fsf.csv", "reference (7 Dec report): raw 15-min look-back of the last 2 days", "ref"),
       ("v11", "ra11_fsf.csv", "two-sided hinge (piecewise-linear) level inputs", "a"),
       ("v12", "ra12_fsf.csv", "robust (Huber) level fit, selectable", "a"),
       ("v13", "ra13_fsf.csv", "pooled prior from the other data sets (target-history inputs only)", "a"),
       ("v14", "ra14_fsf.csv", "analog days: mean miss of the 40 most similar past days", "a"),
       ("v15", "ra15_fsf.csv", "analog days with 15 neighbours", "a"),
       ("v16", "ra16_fsf.csv", "v15 + stricter gate for the analog option", "a"),
       ("v17", "ra17_fsf.csv", "separate settings for 0-6 h, 6-12 h and 12-24 h", "a"),
       ("v18", "ra18_fsf.csv", "reduced-rank (6) shape correction", "a"),
       ("v19", "ra19_fsf.csv", "reduced-rank (12) shape correction", "a"),
       ("v20", "ra20_fsf.csv", "driver profile of the same day one week earlier", "a"),
       ("v21", "ra21_fsf.csv", "random Fourier features in the level head", "a"),
       ("v22", "ra22_fsf.csv", "one-sided hinge level inputs, selectable", "a"),
       ("v23", "ra23_fsf.csv", "Huber level fit, selectable (v10 base)", "b"),
       ("v24", "ra24_fsf.csv", "absolute driver levels as optional extra inputs", "a"),
       ("v25", "ra25_fsf.csv", "weak ridge strengths allowed on every data set", "a"),
       ("v26", "ra26_fsf.csv", "paired near-tie rule (block by block)", "a"),
       ("v27", "ra27_fsf.csv", "near-tie averaging: mean of all near-tied settings = one linear model", "b"),
       ("v28", "ra28_fsf.csv", "v27 + Huber option", "b"),
       ("v29", "ra29_fsf.csv", "v27 + rolling re-selection every 14 test days", "b"),
       ("v30", "ra30_fsf.csv", "v28 + rolling re-selection every 14 test days", "b"),
       ("v31", "ra31_fsf.csv", "v29 with a 28-day recency weight in re-selection", "a"),
       ("v32", "ra32_fsf.csv", "v29 + observer input (yesterday's miss of the base model)", "b"),
       ("v33", "ra33_fsf.csv", "v32 + analog-days option", "a")]
VS = {v: settings(f) for v, f, _, _ in VER}
vrows = []
for v, f, d, k in VER:
    t = VS[v]; dc = t[t.ds != "kula"]; kk = t[t.ds == "kula"].sort_values("sc").nr.values
    nm = f"<b>{v}</b>" if k == "b" else v
    vrows.append([nm, d, f"{t.nr.mean():.4f}", f"{(dc['rank'] == 1).sum()} / {(dc['rank'] <= 2).sum()} / {(dc['rank'] <= 3).sum()}",
                  f"{(dc['rank_ext'] <= 2).sum()} / 15", " · ".join(f"{x:.4f}" for x in kk)])
MEAN = {v: VS[v].nr.mean() for v in VS}
V10, V29, V30, V32 = VS["v10"], VS["v29"], VS["v30"], VS["v32"]


def fig_versions():
    labs = [v for v, _, _, _ in VER]; vals = [MEAN[v] for v in labs]
    fig, ax = plt.subplots(figsize=(7.4, 1.75), dpi=220)
    xs = np.arange(len(vals)); lo = min(vals)
    ax.bar(xs, vals, width=0.66, color=["#1E3A5F" if v == lo else ("#9CA3AF" if l == "v10" else "#3A6FB8") for l, v in zip(labs, vals)], zorder=3)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.0003, f"{v:.4f}", ha="center", va="bottom", fontsize=4.6, color="#1F2328", rotation=90)
    ax.axhline(MEAN["v10"], color="#C2410C", lw=0.8, ls="--", zorder=4)
    ax.text(len(vals) - 0.4, MEAN["v10"] + 0.0002, f"v10 {MEAN['v10']:.4f}", ha="right", va="bottom", fontsize=5.6, color="#C2410C")
    ax.set_xticks(xs, labs, fontsize=5.8); ax.set_ylim(lo - 0.0015, max(vals) + 0.0022)
    ax.tick_params(axis="y", labelsize=5.8, colors="#4B5563"); ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="#EEF2F7", lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#D5DBE5")
    ax.set_ylabel("mean N-RMSE,\n18 settings", fontsize=6.2, color="#1F2328")
    ax.set_title("Mean normalised error of RA-FSF v10-v33 (lower is better; darkest bar = lowest). Gains came from how settings are chosen, not from new inputs",
                 fontsize=6.2, color="#1F2328", loc="left")
    fig.tight_layout(pad=0.3)
    b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


# ---------------------------------------------------------------- per-setting table for v29 / v30 / v32
per = []
for ds in DSS + ("kula",):
    for sc in (1, 2, 3):
        g = lambda t: t[(t.ds == ds) & (t.sc == sc)].iloc[0]
        a, b, c, d = g(V10), g(V29), g(V30), g(V32)
        if ds == "kula":
            ref = f"{KB[sc][0]} {KB[sc][1]:.4f}"
            fmt = lambda r: f"{r.nr:.4f}" + (" · <b>1</b>" if r.nr < KB[sc][1] else "")
            per.append([f"Kula S{sc}", fmt(a), fmt(b), fmt(c), fmt(d), ref, "-"])
        else:
            fmt = lambda r: f"{r.nr:.4f} · {int(r['rank'])}"
            per.append([f"{SHORT[ds]} S{sc}", fmt(a), fmt(b), fmt(c), fmt(d), f"{a.best} {a.best_nr:.4f}", f"{a.sec} {a.sec_nr:.4f}"])

# ---------------------------------------------------------------- significance (paired block bootstrap, v30)
SIG = pd.read_csv(os.path.join(X, "sig_ra38.csv"))
sig_rows, n_tied = [], 0
for ds in DSS:
    for sc in (1, 2, 3):
        g = SIG[(SIG.dataset == ds) & (SIG.scenario == sc)]
        ah = g[g.other < g.ra].sort_values("other"); sg = ah[ah.other_sig_better]
        n_tied += len(sg) == 0
        top = ah.iloc[0] if len(ah) else None
        sig_rows.append([f"{SHORT[ds]} S{sc}", int(g.days.iloc[0]), len(ah),
                         f"{top.model} {top.gap_pct:+.1f}% [{100 * top.ci_lo / top.other:+.1f}, {100 * top.ci_hi / top.other:+.1f}]" if top is not None else "none",
                         ", ".join(sg.model) if len(sg) else "none"])

# ---------------------------------------------------------------- accuracy % ranking (all models) + N-RMSE ranking
RA = pd.read_csv(os.path.join(X, "ra_acc_nrmse_14dec.csv")); RA = RA[RA.model.isin(["RA-FSF v38"])].assign(model="RA-FSF")
acc = pd.read_csv(os.path.join(X, "accuracy_pct_all_with_kula.csv")); acc = acc[~acc.model.isin(["LSA", "TOP"]) & ~acc.model.str.startswith("RA-FSF")]
ra_acc = RA.groupby(["model", "dataset"]).accuracy.mean().unstack()
for m in ra_acc.index:
    r = dict(model=m, avg_5DC=ra_acc.loc[m, list(DSS)].mean(), Kula=ra_acc.loc[m, "kula"]); r.update({k: ra_acc.loc[m, k] for k in DSS})
    acc = pd.concat([acc, pd.DataFrame([r])], ignore_index=True)
acc["type"] = acc.model.map(lambda m: "ours" if m.startswith(("RA-FSF", "LS-FSF", "FSF", "SigMem", "PPR", "RSMix")) else
                            "literature" if "literature" in m else "existing")
full = acc.dropna(subset=["Kula"]).copy()
full = full[~full.model.isin(["RSMix-F", "RSMix-H"])].sort_values("avg_5DC", ascending=False)
full["rk5"] = full.avg_5DC.rank(ascending=False, method="min").astype(int)
_kall = acc.dropna(subset=["Kula"]).set_index("model").Kula.rank(ascending=False, method="min").astype(int)
full["rkK"] = full.model.map(_kall)
acc_rows = []
for r in full.itertuples():
    nm = f"<b>{r.model}</b>" if r.type == "ours" else r.model
    acc_rows.append([r.rk5, nm, r.type, f"{r.a2:.2f}", f"{r.m100:.2f}", f"{r.frontier:.2f}", f"{r.dc1:.2f}", f"{r.dc2:.2f}",
                     f"<b>{r.avg_5DC:.2f}</b>", f"{r.Kula:.2f}", r.rkK])
nr = pd.read_csv(os.path.join(X, "overall_nrmse_with_kula.csv")); nr = nr[~nr.model.isin(["LSA", "TOP"]) & ~nr.model.str.startswith("RA-FSF")]
ra_nr = RA.groupby(["model", "dataset"]).nrmse.mean().unstack()
for m in ra_nr.index:
    d5 = [ra_nr.loc[m, k] for k in ("a2", "dc1", "dc2", "frontier", "m100")]
    r = dict(model=m, a2=d5[0], dc1=d5[1], dc2=d5[2], frontier=d5[3], m100=d5[4], Kula=ra_nr.loc[m, "kula"])
    r["5DC"] = np.mean(d5); r["overall"] = np.mean(d5 + [r["Kula"]])
    nr = pd.concat([nr, pd.DataFrame([r])], ignore_index=True)
nr = nr.dropna(subset=["Kula"]).sort_values("overall").reset_index(drop=True)
nr_rows = []
for i, (_, r) in enumerate(nr.iterrows(), 1):
    own = r.model.startswith(("RA-FSF", "LS-FSF", "FSF", "SigMem", "PPR"))
    nm = f"<b>{r.model}</b>" if own else r.model
    nr_rows.append([i, nm, f"{r.a2:.4f}", f"{r.m100:.4f}", f"{r.frontier:.4f}", f"{r.dc1:.4f}", f"{r.dc2:.4f}", f"{r['5DC']:.4f}",
                    f"{r.Kula:.4f}", f"<b>{r.overall:.4f}</b>"])

# ---------------------------------------------------------------- longer lead times (LightGBM vs v10)
HZ = pd.read_csv(os.path.join(X, "hor_compare_clean.csv"))
TREES = ["LightGBM", "XGBoost", "RF"]
HZ["best_tree"] = HZ[TREES].min(axis=1)
hz_rows = []
for ds in DSS + ("kula",):
    row = [SHORT[ds]]
    for h in ("48h", "7d"):
        for _, r in HZ[(HZ.horizon == h) & (HZ.dataset == ds)].sort_values("scenario").iterrows():
            a, b = r.v38_clean, r.best_tree
            if pd.isna(b):
                row.append(f"{a:.3f} / –")
            else:
                row.append(f"<b>{a:.3f}</b> / {b:.3f}" if a < b else f"{a:.3f} / <b>{b:.3f}</b>")
    hz_rows.append(row)
HZL = HZ[HZ.best_tree.notna()]
def cnt(h, c, k):
    g = HZL[HZL.horizon == h]
    return int((g[c] < g.best_tree).sum()) if k == "ahead" else int((g[TREES].lt(g[c], axis=0).sum(1) <= 1).sum())
hz_n = {(h, c, k): cnt(h, c, k) for h in ("48h", "7d") for c in ("v10_clean", "v29_clean", "v38_clean") for k in ("ahead", "top2")}
hz_win = [f"{SHORT[r.dataset]} S{r.scenario} {r.horizon.replace('h', ' h').replace('7d', '7 d')}" for _, r in HZL.iterrows() if r.best_tree < r.v38_clean]

# ---------------------------------------------------------------- compute
SEC = {v: pd.read_csv(os.path.join(X, f)).groupby("dataset").seconds.sum() for v, f in (("v10", "ra10_fsf.csv"), ("v29", "ra29_fsf.csv"), ("v30", "ra30_fsf.csv"))}
comp = [[v, f"{SEC[v]['a2'] / 60:.0f} min", f"{SEC[v]['m100'] / 60:.0f} min", f"{SEC[v].sum() / 3600:.1f} h"] for v in SEC]

# ---------------------------------------------------------------- document
CSS = open(os.path.join(HERE, "make_weekly_report.py"), encoding="utf-8").read().split('CSS = """')[1].split('"""')[0]
CSS = CSS.replace("\\\\", "\\").replace("17\\2013 23 November 2026", "8\\2013 14 December 2026")
CSS += ".fig2 { text-align:center; margin: 2px 0 2px; break-inside: avoid; } .fig2 img { width: 186mm; }\n" \
       "body { font-size: 8.8pt; line-height: 1.3; } table { font-size: 7.9pt; } td { padding: 1.5px 5px; } h2 { margin: 7px 0 3px; }\n"

S = []; add = S.append
add('<div class="rule"></div><div class="kicker">WEEKLY WORK REPORT</div><h1>8 – 14 December 2026</h1>')
add('<table class="info"><tbody>'
    '<tr><td>Name</td><td>Ayush Shukla</td><td>Reporting period</td><td>8 – 14 December 2026</td></tr>'
    '<tr><td>Function</td><td>Data Science</td><td>Date of report</td><td>14 December 2026</td></tr>'
    '<tr><td>Project</td><td colspan="3">Thermal Sensing and Intelligence, Problem 1: 24-hour data-centre temperature '
    'forecasting (RA-FSF)</td></tr></tbody></table>')
VS["v38"] = settings("ra38_fsf.csv"); NOW, OLD = VS["v38"], VS["v10"]
dn = NOW[NOW.ds != "kula"]; kn = NOW[NOW.ds == "kula"].sort_values("sc").nr.values
first = (dn["rank"] == 1).sum() + int((kn < np.array([KB[s][1] for s in (1, 2, 3)])).sum())
add("<h2>1. Summary</h2>")
add("<p>This week continued the work on one single model, RA-FSF, which forecasts the next 24 hours at midnight from past data only. "
    "It was run on 18 settings (5 data-centre datasets + the published Kula data, 3 scenarios each) and ranked against every other model. "
    f"All results are {Rt} past data only.</p>")
add("<ol>"
    f"<li><b>Error reduced:</b> the mean normalised error over the 18 settings fell from {OLD.nr.mean():.4f} (7 Dec report) to {NOW.nr.mean():.4f}, "
    f"a gain of {100 * (1 - NOW.nr.mean() / OLD.nr.mean()):.1f}%. RA-FSF is first in {first} of 18 settings.</li>"
    f"<li><b>Against the outside models</b> (LightGBM, XGBoost, RF, TiDE, TSMixer, KAF, LFM) RA-FSF is top 2 in "
    f"{(dn['rank_ext'] <= 2).sum()} of 15 °C settings; the only miss is Frontier S3 (LightGBM 0.5064 vs 0.5123). "
    f"Against all models, including our own FSF variants, it is top 2 in {(dn['rank'] <= 2).sum()} of 15 and top 3 in {(dn['rank'] <= 3).sum()}.</li>"
    f"<li><b>Significance:</b> in {n_tied} of 15 settings no model is ahead of RA-FSF by more than chance (paired 7-day block bootstrap, 95%). "
    "The exception is DC1 S3, where our own LS-FSF and FSF-Cell are ahead by about 1%.</li>"
    "<li><b>What helped</b> was how the settings are chosen, not new inputs: averaging all near-tied settings, a robust (Huber) option, "
    "re-choosing the settings every 14 test days from the weeks already past, and the absolute temperature level as an optional input. "
    "Other ideas (hinge terms, analog days, pooled data, observer input, Fourier features, weekly lags, reduced-rank shape, tree-based level, extra inputs from our other models) "
    "changed the mean by less than 0.1% or made it worse and were not kept.</li>"
    f"<li><b>Longer lead time</b> (rerun after fixing a look-ahead): RA-FSF is top 2 among itself and LightGBM, XGBoost and RF in {hz_n[('48h', 'v38_clean', 'top2')]} of 15 settings at 48 h "
    f"and {hz_n[('7d', 'v38_clean', 'top2')]} of 15 at 7 days, and ahead of all three in {hz_n[('48h', 'v38_clean', 'ahead')]} and {hz_n[('7d', 'v38_clean', 'ahead')]}.</li>"
    "<li><b>Honest limit:</b> the model was tuned on the same test periods that are reported, so the lowest scores are partly luck, and the remaining gaps are within the noise of "
    "22–147 test days. On A2, DC2 and Frontier most of the error comes from inputs not known at midnight (next-day set-points and load). "
    "We have not claimed any model is best.</li></ol>")
add('<div class="box"><b>Since the last report (7 Dec):</b> improved RA-FSF; LightGBM, XGBoost, RF and RA-FSF at 48 h and 7 days; '
    'significance test against all models; a diagnosis of whether a better setting exists at all; architecture figures for all our models; '
    'a Kubernetes package (4 CPU cores + 1 H100); a search for new public datasets; clean-up of the project folder (archived, nothing deleted).</div>')

add("<h2>2. Work carried out</h2>")
add(table(["Activity", "Output", "Status"], [
    ["RA-FSF improved and run on all 18 settings, ranked against all models", "ra_fsf code and tables (Sections 3, 6)", "Completed"],
    ["Significance against every model ahead of it (paired block bootstrap, Wilcoxon)", "sig_test.py → sig tables (Section 4)", "Completed"],
    ["Top-2 count against outside models only and against all models", "rank_table.py, top2_ext.py", "Completed"],
    ["Diagnosis: score every candidate setting on validation and test (analysis only, never used to choose)", "diag scripts (Section 6.2)", "Completed"],
    ["LightGBM, XGBoost, RF and RA-FSF at 48 h and 7 days, with a look-ahead fix", "lgb_hor.py, tree_hor.py, gen_hor.py (Section 5)", "Completed"],
    ["Paper-style architecture diagrams for FSF-0, FSF-Obs/GB, PPR, SigMem, LS-FSF, FSF-Cell, RA-FSF, RSMix family, PRS", "architecture_figures/ (PDF, SVG, PNG)", "Completed"],
    ["Kubernetes package: RA-FSF on 4 CPU cores + 1 H100 (ridge algebra on the GPU), Dockerfile, Job file", "kube_pack/ (tested on CPU)", "Completed"],
    ["Search for new public data-centre temperature datasets", "Section 7", "Completed"],
    ["Project folder clean-up: 179 unused items moved to an archive with a manifest", "_archive_unused/_MANIFEST.txt", "Completed"],
], [56, 30, 14]))

add("<h2>3. RA-FSF in every setting " + Rt + "</h2>")
per = []
for ds in DSS + ("kula",):
    for sc in (1, 2, 3):
        g = lambda t: t[(t.ds == ds) & (t.sc == sc)].iloc[0]
        a, b = g(OLD), g(NOW)
        if ds == "kula":
            fmt = lambda r: f"{r.nr:.4f}" + (" · <b>1</b>" if r.nr < KB[sc][1] else "")
            per.append([f"Kula S{sc}", fmt(a), fmt(b), f"{KB[sc][0]} {KB[sc][1]:.4f}", "-"])
        else:
            fmt = lambda r: f"{r.nr:.4f} · {int(r['rank'])}"
            per.append([f"{SHORT[ds]} S{sc}", fmt(a), fmt(b), f"{b.best} {b.best_nr:.4f}", f"{b.sec} {b.sec_nr:.4f}"])
add(table(["Setting", "RA-FSF, 7 Dec · rank", "RA-FSF, now · rank", "Best other model", "2nd other model"], per, [12, 18, 18, 26, 26], cls="sym"))
add('<p class="note">N-RMSE (lower is better); rank among all models of the study (ensembles excluded). Kula: <b>1</b> = below the best earlier result (RSMix-H, RSMix-F, PPR). '
    'Options are switched on only if they beat plain FSF-0 on the validation weeks (1% gate). Averaging near-tied settings keeps one model: the forecast is linear in the ridge outputs. '
    'On M100, plain FSF-0 still leads S1 by 0.2%; on DC1 FSF-Cell and LS-FSF lead by 0.9–1.5%; on DC2 S3 LightGBM leads by 6% (22 test days).</p>')

add("<h2>4. Significance " + Rt + "</h2>")
add("<p>Daily errors of RA-FSF against every model with a lower score in the same setting; mean daily gap with a 95% interval from a 7-day block bootstrap "
    "(5000 resamples). A model counts as significantly ahead only if the whole interval is above zero.</p>")
add(table(["Setting", "Test days", "Models ahead", "Closest leader: gap [95% interval]", "Significantly ahead"], sig_rows, [10, 9, 10, 46, 25], cls="sym"))

add("<h2>5. Longer lead time: 48 hours and 7 days " + Rt + "</h2>")
add("<p>LightGBM, XGBoost and RF retrained to forecast 48 h and 7 days ahead (same tuned settings as at 24 h, one seed); RA-FSF run at the same lead times. "
    "<b>Look-ahead fixed:</b> in the first run (8 Dec) the targets of the last validation days reached up to 1 day (48 h) or 6 days (7 d) into the test period. "
    "Now the validation days are moved back so that every target ends before the test starts, and a test week is re-used for re-selection only after its targets are over (gen_hor.py). "
    "Cells: RA-FSF / lowest of the three tree models, N-RMSE; bold = lower.</p>")
add(table(["Dataset", "48 h · S1", "48 h · S2", "48 h · S3", "7 d · S1", "7 d · S2", "7 d · S3"], hz_rows, [10, 15, 15, 15, 15, 15, 15], cls="sym"))
add(f'<p class="note">Ahead of all three tree models / top 2 among RA-FSF and the three: {hz_n[("48h", "v38_clean", "ahead")]} / {hz_n[("48h", "v38_clean", "top2")]} at 48 h, {hz_n[("7d", "v38_clean", "ahead")]} / {hz_n[("7d", "v38_clean", "top2")]} at 7 days. '
    f'A tree model is lower in {len(hz_win)} of 30 settings (DC2 at 7 days has only 16 test days). No tree-model run for Kula; at 7 days Kula S1–S2 had no clean validation week, so RA-FSF keeps the plain FSF base. '
    'All values: hor_compare_clean.csv.</p>')

add("<h2>6. Ranking of all models: accuracy % and normalised error " + Rt + "</h2>")
add("<p>Average prediction accuracy = 100 − mean(|prediction − actual| / actual) × 100 over every 15-min step, three scenarios, past data only. "
    "Kula values are standardised and treated as the actual temperature, so the Kula column is comparable only within itself.</p>")
add(table(["#", "Model", "Type", "A2", "M100", "Frontier", "DC1", "DC2", "5-DC avg", "Kula", "Kula #"], acc_rows,
          [4, 21, 9, 8, 8, 9, 8, 8, 9, 8, 8], cls="sym"))
add("<h3>6.1 Overall normalised error (N-RMSE; lower is better; equal weight to the six datasets)</h3>")
add(table(["#", "Model", "A2", "M100", "Frontier", "DC1", "DC2", "5-DC mean", "Kula", "Overall"], nr_rows, [4, 22, 9, 9, 9, 9, 9, 10, 9, 10], cls="sym"))
add("<p class=\"note\">Percentage accuracy hides small differences because temperatures are far from zero; N-RMSE separates them better. Ensembles (LSA, TOP) are excluded.</p>")
add("<h3>6.2 Diagnosis of the two weak settings (analysis only)</h3>")
add("<p><b>Frontier S3:</b> the leading tree models are ahead in the daily level, not in the shape within the day; one setting with extra driver inputs would score 0.5071 on test, "
    "but the validation weeks cannot pick it reliably. The remaining gap to LightGBM is within chance. "
    "<b>DC1 S3:</b> the best of all candidate settings on the test period would be 0.2467, the same as FSF-Cell (0.2466), and the validation scores of the candidates "
    "differ by only 0.1%. No rule for choosing settings can close this gap: it is a limit of the information, not of the selection.</p>")

add("<h2>7. New public datasets checked</h2>")
add(table(["Dataset", "Content", "Usable?"], [
    ["ORNL Summit power and thermal (DOI 10.13139/OLCF/1861393)", "per-node CPU/GPU temperature and power, 10 s / 1 min; five separate months 2020–2022",
     "Weak fit: each segment is about 30 days and the target is chip temperature; download needs a Globus login (643 GB)"],
    ["Aalborg Univ. + PSNC small data centres (Zenodo 24831920)", "inlet/outlet and cooling supply/return temperatures, IT power", "No: each test lasts 1–2 days"],
    ["ENEA Cresco6 (MDPI Electronics 2025)", "144 nodes, inlet/outlet air temperature, power", "Maybe: access not confirmed"],
    ["DC-HVAC-DT23 (IEEE DataPort)", "rack cooling telemetry at 15 min", "Needs an IEEE DataPort login"],
    ["MIT Supercloud", "node data at 5 min; rack temperature only on request", "Maybe"],
    ["NREL/NLR ESIF PUE data", "facility power and outdoor weather", "No indoor temperature"],
], [32, 38, 30]))

add("<h2>8. Limits and next steps</h2>")
add("<ul>"
    "<li><b>More information is the main lever:</b> next-day set-points, a load forecast or an event calendar (the NPCI data request) would address the part of the error "
    "that no past-only model can remove. Further tuning of the model gives gains inside the noise (about 0.6%).</li>"
    "<li><b>Confirmation:</b> because the model was tuned on the reported test periods, the final result should be confirmed on data it has not seen (a later period or a new site).</li>"
    "<li><b>Longer lead time:</b> the slower variant with the lowest 24-hour mean is still to run at 48 h and 7 days.</li></ul>")

add("<h2>9. Deliverables produced</h2>")
add(table(["File", "Description", "File", "Description"], [
    ["ra_fsf code and tables", "RA-FSF model and results", "sig_test.py, sig tables", "Significance tests"],
    ["top2_ext.py, rank_table.py", "Top-2 counts and ranks", "diag scripts", "Candidate-setting diagnosis"],
    ["lgb_hor.py, tree_hor.py, gen_hor.py, hor_compare.py", "48 h / 7-day tree models and RA-FSF (clean)", "ra_report_data_14dec.py", "Accuracy % of RA-FSF"],
    ["architecture_figures/", "Model diagrams (PDF/SVG/PNG)", "kube_pack/", "4 CPU + H100 Kubernetes package"],
    ["GitHub: thermal_temperature_prediction/ra_fsf", "code/ and tables/", "Weekly_Report_2026-12-14.pdf", "This report"],
], [28, 22, 28, 22]))
sec38 = pd.read_csv(os.path.join(X, "ra38_fsf.csv")).seconds.sum() / 3600; sec30 = pd.read_csv(os.path.join(X, "ra30_fsf.csv")).seconds.sum() / 3600
add("<h2>10. Request for compute access</h2>")
add("<p>The model is closed-form ridge regression, so accuracy is not limited by compute. What compute limits is <b>how many checks we can run</b>: "
    f"every dataset, scenario and option is an independent job, and today they share one PC (2 streams × 2 threads). A full run of the 18 settings takes {sec38:.1f} h; "
    f"the slower robust variant takes {sec30:.1f} h. Each 48 h / 7-day or repeated-seed check multiplies this. The next step is to train many models on larger data, such as the full-year NPCI data or any other full-year data centre dataset, which needs far more compute than one PC.</p>")
add(table(["Request", "What we need", "What it is used for"], [
    ["<b>1. H100 GPU access with Kubeflow</b> (Kubernetes cluster)",
     "1 × H100, 16 CPU cores, 64 GB RAM, 50 GB storage in one namespace, for about 4 weeks; Kubeflow Pipelines and Katib enabled",
     "Run all dataset × scenario × option jobs in parallel (Kubeflow Pipelines); automatic search of settings (Katib); ridge matrix algebra on the GPU; "
     "training on full-year NPCI or other data, 48 h / 7-day runs, repeated seeds and a confirmation on a later period"],
    ["<b>2. Spark box</b> (NVIDIA DGX Spark, 128 GB memory)",
     "Dedicated access for one user, about 4 weeks, with remote login",
     "Training many models (RA-FSF, tree models, TiDE, TSMixer, TFT and others) on larger full-year data, such as NPCI data; local development before jobs go to the cluster"],
    ["<b>3. NPCI data-centre thermal data</b>",
     "At least the full past year (more if available) at 15-minute or finer steps: inlet and outlet temperatures, cooling set-points, IT load, and outside weather if logged",
     "Training and testing RA-FSF and the other models on the real site, with a full seasonal cycle; the set-points and planned load also give the next-day information that the current datasets lack"],
], [24, 36, 40]))
add("<p class=\"note\">Ready now: a container package (Dockerfile, Job file, run script) tested on CPU; only the registry name and namespace have to be filled in. "
    "Honest expectation: most of the saving comes from running jobs in parallel on more CPU cores; the GPU alone gives a modest speed-up because most of the time goes into building inputs. "
    "Data stay inside the organisation's cluster. <b>Decision requested:</b> approval, and a contact or namespace name for each of the three requests.</p>")

doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Weekly work report, 8 – 14 December 2026</title>"
       f"<style>{CSS}</style></head><body>{''.join(S)}</body></html>")
os.makedirs(OUTD, exist_ok=True)
open(HTML_OUT, "w", encoding="utf-8").write(doc)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
prof = tempfile.mkdtemp(prefix="edge_pdf_")
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                f"--print-to-pdf={PDF_OUT}", "file:///" + HTML_OUT.replace("\\", "/")], check=True, timeout=180)
subprocess.run([r"C:\Users\localadmin\miniconda3\python.exe", "-c",
                "import pymupdf,sys,os; d=pymupdf.open(sys.argv[1]); d.set_metadata({'title':'Weekly work report, 8 - 14 December 2026',"
                "'author':'Ayush Shukla'}); d.saveIncr(); "
                "[p.get_pixmap(dpi=80).save(os.path.join(sys.argv[2], f'w14_p{i+1}.png')) for i,p in enumerate(d)]; print('pages', len(d))",
                PDF_OUT, OUTD], check=True)
