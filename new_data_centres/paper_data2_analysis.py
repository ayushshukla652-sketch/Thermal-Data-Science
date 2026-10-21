#!/usr/bin/env python3
"""
paper2_analysis.py - Paper-1-style analysis for the Ilager et al. (2023) datasets

Applies the same analysis you ran for Kula et al. (2025) (table10.py, full_metrics.py,
paper_figs.py, check_cyclicity.py, make_report_plots.py, show_best_params.py) to the
results written by dc_temperature_forecast.py for dataset1_combined / dataset2_combined.

Run from the folder that holds the results folders (C:\\Projects\\ayush.s\\extra data set 1):
    python paper2_analysis.py
    python paper2_analysis.py --val-days 14          # use settings tuned on 14-day validation
    python paper2_analysis.py --out results_quick    # other results prefix

Reads   <out>      (S3)   <out>_S1   <out>_S2   -> */<dataset>__<target>/
Writes  paper2_analysis/   (nothing existing is touched)

Per dataset (prefix d1_ / d2_):
  table10.csv / table10.png            Table-10 layout (Kula): MAE, MAPE, RMSE, mean and std over
                                       test days, 3 scenarios x methods; table10_degC.csv in °C
  claims.txt                           the paper's claims tested on this dataset
  fig12_style.png                      paper Figure 12 style (MAE / MAPE / N-RMSE, scenario colours
                                       #1773C8 / #FF7E25 / #A7A7A7)
  fig13_style.png                      paper Figure 13 style: daily N-RMSE per method, scenario 3
  fig14_style.png                      paper Figure 14 style: true vs predicted, TiDE and XGBoost
  best_params.csv                      winning hyperparameters next to the Kula paper's settings
Across datasets:
  scorecard.png / scorecard.csv        methods x scenarios x datasets, % vs 'same as yesterday'
  cyclicity.png / cyclicity.csv        hour-of-day and day-of-week profiles (check_cyclicity.py)
  kula_reference.csv                   Kula's Table 10 RMSE next to the new N-RMSE values

Notes
  * N-RMSE = RMSE / std of the target before validation (the Kula public data was already
    z-scored, so there RMSE = N-RMSE; here the data are in °C so we divide explicitly).
  * MAE, MAPE and RMSE in Table 10 / Figure 12 are on the standardised target, as in the Kula
    paper (RMSE = N-RMSE). Degree-Celsius versions are in *_table10_degC.csv.
  * Methods: tide, tsmixer, xgboost, randomforest, arima (AutoARIMA), lightgbm if run,
    naive = 'same time yesterday' baseline.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ORDER = ["tide", "randomforest", "tsmixer", "xgboost", "arima", "lightgbm", "naive"]
LABEL = {"tide": "TiDE", "randomforest": "Random Forrest", "tsmixer": "TSMixer",
         "xgboost": "XGBoost", "arima": "AutoARIMA", "lightgbm": "LightGBM",
         "naive": "Same as yesterday"}
SC_COL = {1: "#1773C8", 2: "#FF7E25", 3: "#A7A7A7"}           # sampled from Kula Fig. 12
LINE_COL = {"tide": "#000000", "randomforest": "#1040F0", "tsmixer": "#B420B4",
            "xgboost": "#1CA8B4", "arima": "#8c564b", "lightgbm": "#17becf",
            "naive": "#999999"}                                 # Kula Fig. 13 colours
SC_DESC = {1: "Scenario 1: window history 7 days, Basic variables",
           2: "Scenario 2: window history 7 days, Basic + Extended variables",
           3: "Scenario 3: window history 1 day, Basic + Extended variables"}
KULA_SC = {1: (7, "Basic"), 2: (7, "Basic + Ext"), 3: (1, "Basic + Ext")}   # Table 5 / Table 10
SC_SHORT = {1: "S1 (7 d, Basic)", 2: "S2 (7 d, Basic + Ext)", 3: "S3 (1 d, Basic + Ext)"}
MAPE_FLOOR = 0.10            # as in full_metrics.py: ignore |standardised y| < 0.1
ALPHA = 0.10

# Kula et al. (2025) Table 10 RMSE rows (standardised data = N-RMSE), mean over test days
KULA_TABLE10 = {
    1: {"tide": 0.153, "randomforest": 0.135, "tsmixer": 0.136, "xgboost": 0.132, "arima": 0.150},
    2: {"tide": 0.154, "randomforest": 0.138, "tsmixer": 0.142, "xgboost": 0.132, "arima": 0.154},
    3: {"tide": 0.127, "randomforest": 0.133, "tsmixer": 0.145, "xgboost": 0.127, "arima": 0.154},
}
# Kula's selected hyperparameters (Tables 6-9)
KULA_PARAMS = {
    "tide": {"lr": 0.001, "n_epochs": 80, "num_encoder_layers": 4, "decoder_output_dim": 5,
             "hidden_size": 128, "dropout": 0.0},
    "tsmixer": {"lr": 0.001, "n_epochs": 60, "num_blocks": 2, "ff_size": 64,
                "hidden_size": 256, "dropout": 0.1},
    "randomforest": {"n_estimators": 200, "max_depth": 5},
    "xgboost": {"max_depth": 4, "learning_rate": 0.01},
}


# ---------------------------------------------------------------- loading
def ds_tag(ds):
    """dataset1_combined -> d1, dataset2_combined -> d2 (so tags never swap)."""
    digits = "".join(ch for ch in ds if ch.isdigit())
    return f"d{digits}" if digits else ds
def scenario_dir(prefix, s):
    return Path(prefix) if s == 3 else Path(f"{prefix}_S{s}")


def load_preds(result, ds_dir):
    tdir = Path(result["test_dir"])
    if not tdir.exists():                                   # moved folder: use the local copy
        tdir = ds_dir / "test_cache" / tdir.name
    files = sorted(tdir.glob("block_*.csv.gz"))
    if not files:
        return None
    p = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    p["time"] = pd.to_datetime(p["time"])
    p = p[p["real"].astype(bool)]
    return p


def daily_metrics(p, y_std, y_mu):
    """Per-day metrics, then averaged over days (Kula Table 10 'Mean'/'Std').
    Kula standardised the output to zero mean and unit std, so MAE, MAPE and RMSE are
    computed on the standardised target (RMSE on that scale = N-RMSE). The same is done
    here with the mean/std of the target before validation. Degree-Celsius versions are
    kept alongside (mae_c, rmse_c, mape_c) for engineering interpretation."""
    e = p["pred"] - p["actual"]
    zt = (p["actual"] - y_mu) / y_std
    ez = e / y_std
    safe = zt.abs() >= MAPE_FLOOR
    d = pd.DataFrame({"day": p["time"].dt.floor("D"), "ae": e.abs(), "se": e ** 2,
                      "ape_c": 100 * e.abs() / p["actual"].abs(),
                      "ape_z": (100 * ez.abs() / zt.abs()).where(safe)}).groupby("day").mean()
    out = pd.DataFrame({"mae": d["ae"] / y_std, "mape": d["ape_z"], "rmse": np.sqrt(d["se"]) / y_std})
    out["n_rmse"] = out["rmse"]
    out["mae_c"], out["rmse_c"], out["mape_c"] = d["ae"], np.sqrt(d["se"]), d["ape_c"]
    return out


def collect(prefix, val_days):
    """data[dataset][(scenario, model)] = dict(daily=..., preds=..., result=...)"""
    data, meta = {}, {}
    for s in (1, 2, 3):
        d = scenario_dir(prefix, s)
        for prep_path in sorted(d.glob("*__*/prepared.pkl")):
            with open(prep_path, "rb") as f:
                prep = pickle.load(f)
            ds = prep["dataset"]
            meta.setdefault(ds, {"target": prep["target"], "y_std": prep["y_std_c"],
                                 "y_mu": float(prep["mu"]["y"]), "prep": prep})
            for rf in sorted(prep_path.parent.glob("*_val*d/result.json")):
                r = json.loads(rf.read_text())
                if r["val_days"] != val_days:
                    continue
                p = load_preds(r, prep_path.parent)
                if p is None or p.empty:
                    continue
                data.setdefault(ds, {})[(s, r["model"])] = {
                    "daily": daily_metrics(p, prep["y_std_c"], float(prep["mu"]["y"])),
                    "preds": p, "result": r}
    return data, meta


# ---------------------------------------------------------------- table 10 + claims
def table10(cells, tag, outdir):
    """Kula et al. Table 10 layout: metric (MAE, MAPE, RMSE) x scenario rows, each model
    Mean / Std over test days. Green = best result for each performance measure,
    red = significantly different from the best (two-sample t-test, alpha = 0.1, as in
    Kula Section 4.2), bold = best result in each row."""
    models = [m for m in ("tide", "randomforest", "tsmixer", "xgboost", "arima")
              if any((s, m) in cells for s in (1, 2, 3))]
    rows = []
    for metric, name in (("mae", "MAE"), ("mape", "MAPE"), ("rmse", "RMSE")):
        vals = {(s, m): cells[(s, m)]["daily"][metric].dropna() for s in (1, 2, 3) for m in models
                if (s, m) in cells}
        if not vals:
            continue
        best_key = min(vals, key=lambda k: vals[k].mean())
        for s in (1, 2, 3):
            if not any((s, m) in vals for m in models):
                continue
            hist, var = KULA_SC[s]
            row = {"Metric": name, "Scenario": s, "History": hist, "Variables": var}
            row_means = {m: vals[(s, m)].mean() for m in models if (s, m) in vals}
            row_best = min(row_means, key=row_means.get)
            for m in models:
                v = vals.get((s, m))
                if v is None:
                    row[f"{LABEL[m]} Mean"] = row[f"{LABEL[m]} Std"] = np.nan
                    row[f"{LABEL[m]} mark"] = "not run"
                    continue
                p = stats.ttest_ind(vals[best_key], v).pvalue if (s, m) != best_key else np.nan
                mark = "best (green)" if (s, m) == best_key else ("significantly different (red)" if p < ALPHA else "")
                if m == row_best:
                    mark = (mark + "; " if mark else "") + "best in row (bold)"
                row[f"{LABEL[m]} Mean"], row[f"{LABEL[m]} Std"] = v.mean(), v.std()
                row[f"{LABEL[m]} mark"] = mark
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / f"{tag}_table10.csv", index=False)

    # rendered as a figure, coloured like the paper
    if not tab.empty:
        col_lab = ["Metric", "Scenario", "History", "Variables"]
        for m in models:
            col_lab += [f"{LABEL[m].replace(' ', chr(10))}\nMean", "Std"]
        cell_txt, cell_col, bold = [], [], []
        for _, r in tab.iterrows():
            fmt = "{:.3f}" if r["Metric"] != "MAPE" else "{:.2f}"
            line = [r["Metric"], str(r["Scenario"]), str(r["History"]), r["Variables"]]
            colr = ["#ffffff"] * 4
            bl = [False] * 4
            for m in models:
                mk = r[f"{LABEL[m]} mark"]
                if mk == "not run":
                    line += ["-", "-"]
                    colr += ["#ffffff"] * 2
                    bl += [False, False]
                    continue
                c = "#b6e3b6" if "green" in mk else ("#f4b6b6" if "red" in mk else "#ffffff")
                line += [fmt.format(r[f"{LABEL[m]} Mean"]), fmt.format(r[f"{LABEL[m]} Std"])]
                colr += [c, c]
                bl += ["bold" in mk] * 2
            cell_txt.append(line)
            cell_col.append(colr)
            bold.append(bl)
        fig, ax = plt.subplots(figsize=(max(14, 3.2 + 2.1 * len(models)), 0.42 * len(cell_txt) + 2.2))
        ax.axis("off")
        t = ax.table(cellText=cell_txt, colLabels=col_lab, cellColours=cell_col, loc="center",
                     cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        t.scale(1, 1.4)
        for j in range(len(col_lab)):
            t[(0, j)].set_height(t[(0, j)].get_height() * 1.9)
        for i, bl in enumerate(bold):
            for j, b_ in enumerate(bl):
                if b_:
                    t[(i + 1, j)].set_text_props(weight="bold")
        ax.set_title(f"Table 10 ({tag.upper()}). Summary of the results.\nThe results are computed using "
                     "three different metrics and for three scenarios.", fontsize=10, weight="bold")
        fig.text(0.5, 0.02, "The best results for each error metric are marked green, in red are results "
                 "significantly different than the best-obtained results\n(two-sample t-test, alpha = 0.1), "
                 "and in bold are the best results for each row. MAE, MAPE and RMSE on the standardised "
                 "target (as in the paper); RMSE = N-RMSE.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(outdir / f"{tag}_table10.png", dpi=170)
        plt.close(fig)

    # degree-Celsius companion table (not in the paper; for engineering interpretation)
    rows_c = []
    for s in (1, 2, 3):
        for m in models:
            if (s, m) in cells:
                d = cells[(s, m)]["daily"]
                rows_c.append({"Scenario": s, "Model": LABEL[m], "MAE [degC]": d["mae_c"].mean(),
                               "RMSE [degC]": d["rmse_c"].mean(), "MAPE [%, on degC]": d["mape_c"].mean()})
    pd.DataFrame(rows_c).to_csv(outdir / f"{tag}_table10_degC.csv", index=False)
    return tab


def paired_p(a, b):
    j = a.align(b, join="inner")
    return stats.ttest_rel(j[0], j[1]).pvalue if len(j[0]) > 2 else np.nan


def claims(cells, tag, outdir):
    L = []
    nr = {k: v["daily"]["n_rmse"] for k, v in cells.items()}

    def mean(s, m):
        return nr[(s, m)].mean() if (s, m) in nr else np.nan

    L.append(f"THE KULA PAPER'S CLAIMS, TESTED ON {tag.upper()} (paired t-test on daily N-RMSE, alpha 0.1)\n")
    L.append("Claim 1: 'the extended set of variables reduces model performance except for XGBoost' (S1 vs S2)")
    for m in ORDER:
        a, b = mean(1, m), mean(2, m)
        if np.isnan(a) or np.isnan(b) or m == "naive":
            continue
        p = paired_p(nr[(1, m)], nr[(2, m)])
        v = "worse with calendar" if b > a else "better with calendar"
        L.append(f"   {LABEL[m]:16s} S1 {a:.4f} -> S2 {b:.4f}  {v}  (p = {p:.3f}{', significant' if p < ALPHA else ''})")
    L.append("\nClaim 2: 'TSMixer achieved the best results in scenario 1 and worsened in the following scenarios'")
    v = [mean(s, "tsmixer") for s in (1, 2, 3)]
    if not any(np.isnan(v)):
        L.append(f"   TSMixer S1 {v[0]:.4f} -> S2 {v[1]:.4f} -> S3 {v[2]:.4f}: "
                 f"{'worsening (matches)' if v[0] < v[1] < v[2] else 'not monotonically worsening (contradicts)'}")
    else:
        L.append("   cannot test yet")
    L.append("\nClaim 3: 'the lowest error was achieved by TiDE' (scenario 3), XGBoost not significantly different")
    s3 = {m: mean(3, m) for m in ORDER if not np.isnan(mean(3, m))}
    if s3:
        best = min(s3, key=s3.get)
        L.append(f"   best in S3: {LABEL[best]} ({s3[best]:.4f})")
        if "tide" in s3 and "xgboost" in s3:
            p = paired_p(nr[(3, "tide")], nr[(3, "xgboost")])
            L.append(f"   TiDE {s3['tide']:.4f} vs XGBoost {s3['xgboost']:.4f}: p = {p:.3f} "
                     f"({'not significantly different (matches)' if p >= ALPHA else 'significantly different'})")
    L.append("\nClaim 4: 'in all cases the worst results were obtained by AutoARIMA'")
    for s in (1, 2, 3):
        ms = {m: mean(s, m) for m in ORDER if m != "naive" and not np.isnan(mean(s, m))}
        if ms:
            w = max(ms, key=ms.get)
            L.append(f"   S{s}: worst = {LABEL[w]}  ({'matches' if w == 'arima' else 'contradicts'})")
    L.append("\nClaim 5: 'XGBoost tends to underestimate temperature as it approaches higher values'")
    for s in (1, 2, 3):
        bias = {}
        for m in ("xgboost", "tide"):
            if (s, m) in cells:
                q = cells[(s, m)]["preds"]
                hi = q["actual"] >= q["actual"].quantile(0.9)
                bias[m] = (q["pred"] - q["actual"])[hi].mean()
        if "xgboost" in bias:
            t = f", TiDE {bias['tide']:+.3f} °C" if "tide" in bias else ""
            L.append(f"   S{s}: XGBoost bias in hottest 10% = {bias['xgboost']:+.3f} °C{t}")
    L.append("\nAdded check: which methods are significantly better than 'same as yesterday'?")
    for s in (1, 2, 3):
        if (s, "naive") not in nr:
            continue
        good = [f"{LABEL[m]} ({100 * (1 - mean(s, m) / mean(s, 'naive')):.1f}% lower)"
                for m in ORDER if m != "naive" and (s, m) in nr and mean(s, m) < mean(s, "naive")
                and paired_p(nr[(s, m)], nr[(s, "naive")]) < ALPHA]
        L.append(f"   S{s}: {', '.join(good) if good else 'none'}")
    txt = "\n".join(L)
    (outdir / f"{tag}_claims.txt").write_text(txt, encoding="utf-8")
    print(txt)


# ---------------------------------------------------------------- Kula-style figures
def fig12(cells, tag, outdir):
    models = [m for m in ("tide", "randomforest", "tsmixer", "xgboost", "arima")
              if any((s, m) in cells for s in (1, 2, 3))]
    if not models:
        return
    fig = plt.figure(figsize=(13, 9))
    pos = [(0.06, 0.55, 0.42, 0.38), (0.55, 0.55, 0.42, 0.38), (0.30, 0.07, 0.42, 0.38)]
    for (metric, lab), p in zip((("mae", "(a)"), ("mape", "(b)"), ("rmse", "(c)")), pos):
        ax = fig.add_axes(p)
        w = 0.8 / 3
        for i, s in enumerate((1, 2, 3)):
            vals = [cells[(s, m)]["daily"][metric].mean() if (s, m) in cells else np.nan for m in models]
            ax.bar(np.arange(len(models)) + (i - 1) * w, vals, w, color=SC_COL[s], label=f"Scenario {s}")
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([("ARIMA" if m == "arima" else LABEL[m]) for m in models], fontsize=9)
        ax.grid(axis="y", alpha=.4)
        for sp in ax.spines.values():
            sp.set_edgecolor("#1F4E99")
        ax.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.95)
        ax.set_title(lab, fontsize=11)
    fig.text(0.5, 0.01, f"Figure 12 ({tag.upper()}). Error rates obtained by the models for different scenarios. "
             "The results represent: error estimated using three different metrics (MAE, MAPE, and RMSE) "
             "and for three evaluation scenarios. (a) MAE, (b) MAPE, and (c) RMSE.", ha="center", fontsize=9, wrap=True)
    fig.savefig(outdir / f"{tag}_fig12_style.png", dpi=150)
    plt.close(fig)


def fig13(cells, tag, outdir, scenario=3):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for m in ("tide", "randomforest", "tsmixer", "xgboost", "arima"):
        if (scenario, m) in cells:
            d = cells[(scenario, m)]["daily"]["n_rmse"]
            ax.plot(d.index, d.values, color=LINE_COL[m], lw=1.3, label=LABEL[m],
                    ls="--" if m == "naive" else "-")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(alpha=.3)
    ax.set_xlabel("Time [days]", weight="bold")
    ax.set_ylabel("N-RMSE [-]", weight="bold")
    ax.legend(ncol=4, fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45)
    ax.set_ylabel("N-RMSE [-]", weight="bold")
    ax.set_title(f"Figure 13 ({tag.upper()}). N-RMSE error rates obtained by the models within each day "
                 f"(scenario {scenario}).", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{tag}_fig13_style.png", dpi=150)
    plt.close(fig)


def fig14(cells, tag, outdir, scenario=3):
    """Paper: 'relation between true values and predictions of the two best models'.
    Uses the two models with the lowest N-RMSE in this scenario."""
    cand = {m: cells[(scenario, m)]["daily"]["n_rmse"].mean()
            for m in ("tide", "randomforest", "tsmixer", "xgboost", "arima") if (scenario, m) in cells}
    ms = sorted(cand, key=cand.get)[:2]
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(6.5 * len(ms), 6), squeeze=False)
    allq = pd.concat([cells[(scenario, m)]["preds"] for m in ms])
    lo, hi = allq[["actual", "pred"]].quantile(0.001).min(), allq[["actual", "pred"]].quantile(0.999).max()
    for ax, m, letter in zip(axes[0], ms, "ab"):
        q = cells[(scenario, m)]["preds"]
        q = q.sample(min(30000, len(q)), random_state=0)
        ax.scatter(q["actual"], q["pred"], s=3, color="black", alpha=0.35)
        ax.plot([lo, hi], [lo, hi], color="red", lw=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("True [°C]", weight="bold")
        ax.set_ylabel(f"{LABEL[m]} [°C]", weight="bold")
        ax.set_title(f"({letter}) {LABEL[m]}")
        ax.grid(alpha=.3)
    fig.suptitle(f"Figure 14 ({tag.upper()}). Relation between true values and predictions of the two best models, "
                 f"namely {' and '.join(LABEL[m] for m in ms)} (scenario {scenario}).\nThe black dots represent true "
                 "(X-axis) and predicted values (Y-axis), and the red line represents the diagonal.", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{tag}_fig14_style.png", dpi=150)
    plt.close(fig)


def best_params(cells, tag, outdir):
    rows = []
    for (s, m), c in sorted(cells.items()):
        if m in ("naive", "arima"):
            continue
        for k, v in c["result"]["params"].items():
            rows.append({"scenario": s, "model": LABEL[m], "parameter": k, "ours": v,
                         "kula_paper": KULA_PARAMS.get(m, {}).get(k, ""),
                         "validation_n_rmse": c["result"].get("validation_n_rmse"),
                         "test_n_rmse": c["daily"]["n_rmse"].mean()})
    if rows:
        pd.DataFrame(rows).to_csv(outdir / f"{tag}_best_params.csv", index=False)


# ---------------------------------------------------------------- across datasets
def scorecard(data, outdir, val_days):
    tags = {ds: ds_tag(ds) for ds in data}
    rows, colors = [], []
    for s in (1, 2, 3):
        for m in ORDER:
            if m == "naive":
                continue
            row, col = [LABEL[m], SC_SHORT[s]], ["#fff", "#fff"]
            any_val = False
            for ds in sorted(data):
                c, base = data[ds].get((s, m)), data[ds].get((s, "naive"))
                if c is None:
                    row += ["-", "-"]
                    col += ["#fff", "#fff"]
                    continue
                any_val = True
                v = c["daily"]["n_rmse"].mean()
                row.append(f"{v:.4f}")
                col.append("#fff")
                if base is not None:
                    b = base["daily"]["n_rmse"].mean()
                    p = paired_p(c["daily"]["n_rmse"], base["daily"]["n_rmse"])
                    pct = 100 * (v - b) / b
                    sig = "*" if p < ALPHA else ""
                    row.append(f"{pct:+.1f}%{sig}")
                    col.append("#cfeccf" if pct < 0 and sig else "#f6cccc" if pct > 0 and sig else "#e9e9e9")
                else:
                    row.append("-")
                    col.append("#fff")
            if any_val:
                rows.append(row)
                colors.append(col)
    if not rows:
        return
    cols = ["Method", "Scenario"]
    for ds in sorted(data):
        cols += [f"{tags[ds].upper()} N-RMSE", f"{tags[ds].upper()} vs baseline"]
    pd.DataFrame(rows, columns=cols).to_csv(outdir / "scorecard.csv", index=False)
    fig, ax = plt.subplots(figsize=(14, 0.42 * len(rows) + 1.6))
    ax.axis("off")
    widths = [0.15, 0.21] + [0.16] * (len(cols) - 2)
    widths = [w / sum(widths) for w in widths]
    t = ax.table(cellText=rows, colLabels=cols, cellColours=colors, loc="center", cellLoc="center",
                 colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2f5d95")
            cell.set_text_props(color="white", weight="bold")
    ax.set_title(f"Scorecard ({val_days}-day validation): N-RMSE and change vs 'same as yesterday'\n"
                 "green = significantly better, red = significantly worse, grey = not significant "
                 "(* paired t-test, alpha 0.1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "scorecard.png", dpi=170)
    plt.close(fig)


def kula_reference(data, outdir):
    rows = []
    for s in (1, 2, 3):
        for m in ("tide", "randomforest", "tsmixer", "xgboost", "arima"):
            r = {"scenario": s, "model": LABEL[m], "kula_paper_nrmse": KULA_TABLE10[s][m]}
            for ds in sorted(data):
                c = data[ds].get((s, m))
                r[f"{ds_tag(ds)}_nrmse"] = c["daily"]["n_rmse"].mean() if c else np.nan
            rows.append(r)
    pd.DataFrame(rows).to_csv(outdir / "kula_reference.csv", index=False)


def cyclicity(meta, outdir):
    fig, axes = plt.subplots(len(meta), 2, figsize=(13, 3.8 * len(meta)), squeeze=False)
    rows = []
    for i, (ds, mm) in enumerate(sorted(meta.items())):
        prep = mm["prep"]
        frames = []
        for g, mask in prep["servers"].values():
            cols = ["y"] + [c for c in ("Power", "CPU_Load") if c in g.columns]
            frames.append(g[cols])
        dc = pd.concat(frames).groupby(level=0).mean()
        for j, (grp, lab) in enumerate(((dc.index.hour, "hour of day"), (dc.index.dayofweek, "day of week"))):
            ax = axes[i, j]
            for col, name in (("y", f"target ({mm['target']})"), ("Power", "power"), ("CPU_Load", "CPU load")):
                if col not in dc:
                    continue
                prof = dc[col].groupby(grp).mean()
                cv = prof.std() / prof.mean()
                rows.append({"dataset": ds, "signal": name, "cycle": lab, "cv": cv,
                             "min": prof.min(), "max": prof.max()})
                ax.plot(prof.index, prof / prof.mean() * 100, marker="o", label=f"{name} (CV {cv:.3f})")
            ax.axhline(100, color="k", lw=0.6)
            ax.set_title(f"{ds}: profile by {lab}")
            ax.set_ylabel("% of overall mean")
            ax.legend(fontsize=8)
            ax.grid(alpha=.3)
    fig.suptitle("How strong are daily and weekly cycles? (flat lines = calendar features can add little)")
    fig.tight_layout()
    fig.savefig(outdir / "cyclicity.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(outdir / "cyclicity.csv", index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_dc_forecast", help="results prefix (S3 folder name)")
    ap.add_argument("--val-days", type=int, default=7, help="which tuning window's results to use")
    ap.add_argument("--dest", default="paper2_analysis")
    a = ap.parse_args()
    outdir = Path(a.dest)
    outdir.mkdir(exist_ok=True)
    data, meta = collect(a.out, a.val_days)
    if not data:
        raise SystemExit(f"No finished results found under {a.out} / {a.out}_S1 / {a.out}_S2 "
                         f"for {a.val_days}-day validation.")
    for ds in sorted(data):
        tag = ds_tag(ds)
        print("\n" + "=" * 90 + f"\n{tag.upper()} = {ds} (target {meta[ds]['target']}, "
              f"N-RMSE scale {meta[ds]['y_std']:.3f} °C)\n" + "=" * 90)
        cells = data[ds]
        found = sorted({m for _, m in cells})
        print("methods found:", ", ".join(LABEL[m] for m in found),
              "| scenarios:", sorted({s for s, _ in cells}))
        table10(cells, tag, outdir)
        claims(cells, tag, outdir)
        fig12(cells, tag, outdir)
        fig13(cells, tag, outdir)
        fig14(cells, tag, outdir)
        best_params(cells, tag, outdir)
    scorecard(data, outdir, a.val_days)
    kula_reference(data, outdir)
    cyclicity(meta, outdir)
    print(f"\nAll outputs in {outdir.resolve()}")


if __name__ == "__main__":
    main()
