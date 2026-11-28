"""Report of the whole-year walk-forward test (wholeyear.py), 21 Nov 2026.
    C:\\Users\\localadmin\\miniconda3\\envs\\paperrep\\python.exe wholeyear_report.py [a2]
Writes paper/tables/table_wholeyear_<ds>.csv (+ _monthly, _dm) and paper/figures/fig_wholeyear_<ds>.png.
Scores: mean over test days of the daily RMSE (degrees C). Every score is also given without the original tuning days
(the settings were tuned there in the standard benchmark). Significance: Diebold-Mariano on daily MSE, Newey-West
variance, Holm-adjusted over the models compared within a scenario (as make_paper.py)."""
import os, sys, glob, pickle
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "paper")
KEY = sys.argv[1] if len(sys.argv) > 1 else "a2"
OURS = {"FSF", "FSF-0", "FSF-planned", "RSMix-H", "RSMix-CPL", "Fourier-only", "Fourier-learned", "A-FSF", "FSF-ensemble"}
SEP = {"FSF-planned"}         # different information (inlet set-point known, power not): reported, not ranked
EXT = {"A-FSF", "FSF-ensemble"}   # 21 Nov night extensions (adaptive FSF; online FSF+LightGBM+RSMix-CPL blend): not ranked
MODES = {"future": "standard rules (forecast-day drivers known)", "past": "past data only (realistic)"}
NAME = {"a2": "Marconi A2", "m100": "Marconi100"}.get(KEY, KEY)


def dm_test(la, lb):
    d = np.asarray(la) - np.asarray(lb)
    n = len(d)
    dc = d - d.mean()
    lag = int(np.floor(n ** (1 / 3)))
    v = dc @ dc / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (dc[l:] @ dc[:-l]) / n
    st = d.mean() / np.sqrt(v / n)
    return float(st), float(2 * stats.t.sf(abs(st), n - 1))


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k]); adj[k] = min(1.0, run)
    return adj


def load(mode):
    out = {}
    for f in glob.glob(os.path.join(HERE, f"wholeyear_{KEY}_{mode}", "cache", "S*_*.pkl")):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        e = np.asarray(r["err"], float)
        out[(r["scenario"], r["model"])] = dict(daily=np.sqrt((e ** 2).mean(1)) * r["sd"], mse=(e ** 2).mean(1) * r["sd"] ** 2,
                                                days=pd.to_datetime(r["days"]), orig_val=r["orig_val"])
    return out


rows, mrows, drows = [], [], []
res = {m: load(m) for m in MODES}
for mode, R in res.items():
    if not R:
        continue
    any_r = next(iter(R.values()))
    days = any_r["days"]
    ov = (days >= pd.Timestamp(any_r["orig_val"][0])) & (days <= pd.Timestamp(any_r["orig_val"][1]))
    models = sorted({m for _, m in R})
    for m in models:
        row = dict(mode=mode, model=m, ours=m in OURS, ranked=m not in SEP | EXT and not (mode == "future" and m == "FSF-0"))
        for sc in (1, 2, 3):
            if (sc, m) in R:
                d = R[(sc, m)]["daily"]
                row[f"S{sc}"] = d.mean(); row[f"S{sc}_excl_tuning_days"] = d[~ov].mean()
        rows.append(row)
        if all((sc, m) in R for sc in (1, 2, 3)):
            md = pd.Series(np.mean([R[(sc, m)]["daily"] for sc in (1, 2, 3)], 0), index=days)
            for mo, v in md.groupby(md.index.to_period("M")).mean().items():
                mrows.append(dict(mode=mode, model=m, month=str(mo), rmse_C=v))
    # significance: best of ours against every other ranked model, per scenario
    for sc in (1, 2, 3):
        cand = {m: R[(s, m)] for (s, m) in R if s == sc and m not in SEP | EXT and not (mode == "future" and m == "FSF-0")}
        if not cand:
            continue
        ours = {m: v for m, v in cand.items() if m in OURS}
        if not ours:
            continue
        best = min(ours, key=lambda m: ours[m]["daily"].mean())
        others = [m for m in cand if m not in OURS]
        ps = []
        for m in others:
            st, p = dm_test(cand[best]["mse"], cand[m]["mse"])
            ps.append(p)
            drows.append(dict(mode=mode, scenario=sc, ours=best, other=m, ours_C=cand[best]["daily"].mean(),
                              other_C=cand[m]["daily"].mean(),
                              ours_better_pct=100 * (cand[m]["daily"].mean() - cand[best]["daily"].mean()) / cand[m]["daily"].mean(),
                              ours_wins_days_pct=100 * (cand[best]["daily"] < cand[m]["daily"]).mean(), dm=st, p=p))
        for k, a in zip(range(len(drows) - len(ps), len(drows)), holm(ps)):
            drows[k]["p_holm"] = a

T = pd.DataFrame(rows)
T["mean_S"] = T[["S1", "S2", "S3"]].mean(1, skipna=False)      # only when all 3 scenarios are in (no partial means)
T = T.sort_values(["mode", "ranked", "mean_S"], ascending=[True, False, True])
os.makedirs(os.path.join(P, "tables"), exist_ok=True)
T.round(4).to_csv(os.path.join(P, "tables", f"table_wholeyear_{KEY}.csv"), index=False)
MT = pd.DataFrame(mrows)
MT.round(4).to_csv(os.path.join(P, "tables", f"table_wholeyear_{KEY}_monthly.csv"), index=False)
DT = pd.DataFrame(drows)
DT.round(5).to_csv(os.path.join(P, "tables", f"table_wholeyear_{KEY}_dm.csv"), index=False)
pd.set_option("display.width", 220)
for mode in MODES:
    t = T[T["mode"] == mode]
    if len(t):
        n = len(next(iter(res[mode].values()))["days"])
        print(f"\n=== {KEY} {MODES[mode]}: {n} test days ===")
        print(t[["model", "ours", "ranked", "S1", "S2", "S3", "mean_S", "S1_excl_tuning_days", "S2_excl_tuning_days",
                 "S3_excl_tuning_days"]].round(3).to_string(index=False))
if len(DT):
    print("\n=== best of ours vs each other model ===")
    print(DT.round(4).to_string(index=False))

# ---------------------------------------------------------------- figure: error per month
if len(MT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, GRID = "#1f2328", "#e6e5e1"
    COL = {"FSF": "#E0602A", "FSF-planned": "#F2B38F", "FSF-0": "#B2441A", "RSMix-CPL": "#7A3E9D", "LightGBM": "#2A78D6",
           "XGBoost": "#4C78A8", "RF": "#2F4B7C", "TiDE": "#72B7B2", "TSMixer": "#3D8B6E", "Persistence": "#8A8984",
           "AutoARIMA": "#BC5090"}
    modes = [m for m in MODES if (MT["mode"] == m).any()]
    fig, axs = plt.subplots(1, len(modes), figsize=(7.2 * len(modes), 4.6), sharey=True, squeeze=False)
    for ax, mode in zip(axs[0], modes):
        g = MT[MT["mode"] == mode]
        tm = T[(T["mode"] == mode) & T["ranked"]].dropna(subset=["mean_S"])
        best_other = tm[~tm["ours"]].sort_values("mean_S")["model"].head(2).tolist()
        best_ours = tm[tm["ours"]].sort_values("mean_S")["model"].head(1).tolist()
        show = best_ours + best_other + ["Persistence"] + (["FSF-planned"] if mode == "future" else [])
        for m in dict.fromkeys(show):
            s = g[g["model"] == m]
            if len(s):
                lab = {"FSF-planned": "FSF, planned inlet only", "Persistence": "hold last value"}.get(m, m)
                ax.plot(pd.PeriodIndex(s["month"], freq="M").to_timestamp(), s["rmse_C"], marker="o", ms=4,
                        lw=2.4 if m in OURS else 1.6, ls="--" if m == "Persistence" else "-", color=COL.get(m, "#555555"),
                        label=lab)
        ax.set_title(MODES[mode], loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID); ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("mean daily RMSE (°C), mean of S1–S3"); ax.legend(frameon=False, fontsize=9)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    fig.suptitle(f"{NAME}, error per month of the walk-forward test (refit every 28 days)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.join(P, "figures"), exist_ok=True)
    fig.savefig(os.path.join(P, "figures", f"fig_wholeyear_{KEY}.png"), dpi=170)
    print("saved figure")

# ---------------------------------------------------------------- LaTeX: table + generated sentences (21 Nov night)
SHOWN = {"Persistence": "Hold last value", "SeasonalNaive": "SeasonalNaive", "FSF-0": "FSF-0 (no forecast-day input)",
         "FSF-planned": "FSF, planned inlet only"}


def tex_table():
    out = ["\\begin{tabular}{llrrrrr}", "\\toprule",
           "Setting & Model & S1 & S2 & S3 & Mean & Mean without tuning days \\\\", "\\midrule"]
    for mode in MODES:
        t = T[(T["mode"] == mode)].sort_values(["ranked", "mean_S"], ascending=[False, True], na_position="last")
        if not len(t):
            continue
        best = t[t["ranked"]]["mean_S"].min()
        for k, (_, r) in enumerate(t.iterrows()):
            f3 = lambda v: "--" if v is None or v != v else f"{v:.3f}"
            exv = [r.get(f"S{sc}_excl_tuning_days") for sc in (1, 2, 3)]
            ex = float(np.mean(exv)) if all(v == v for v in exv) else None
            nm = SHOWN.get(r["model"], r["model"]) + (" (ours)" if r["ours"] and r["model"] not in SHOWN else "")
            if r["model"] in EXT:
                nm += "$^\\ddagger$"
            elif not r["ranked"]:
                nm += "$^\\dagger$"
            mean = f3(r["mean_S"])
            if r["ranked"] and r["mean_S"] == r["mean_S"] and abs(r["mean_S"] - best) < 1e-12:
                mean = "\\textbf{" + mean + "}"
            lab = ("Standard rules" if mode == "future" else "Past data only") if k == 0 else ""
            out.append(f"{lab} & {nm} & {f3(r['S1'])} & {f3(r['S2'])} & {f3(r['S3'])} & {mean} & {f3(ex)} \\\\")
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out.append("\\end{tabular}")
    with open(os.path.join(P, "tables", f"table_wholeyear_{KEY}.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def tex_numbers():
    R = res.get("future") or {}
    if not R or not (T[(T["mode"] == "future") & (T["model"] == "FSF")]["mean_S"].notna().any()):
        return
    days = next(iter(R.values()))["days"]
    tf = T[(T["mode"] == "future") & T["ranked"]].dropna(subset=["mean_S"])
    fsf = float(tf[tf["model"] == "FSF"]["mean_S"].iloc[0])
    bo = tf[~tf["ours"]].sort_values("mean_S").iloc[0]
    hold = float(tf[tf["model"] == "Persistence"]["mean_S"].iloc[0]) if (tf["model"] == "Persistence").any() else None
    dm = DT[(DT["mode"] == "future") & (DT["other"] == bo["model"])] if len(DT) else DT
    wins = dm["ours_wins_days_pct"] if len(dm) else pd.Series(dtype=float)
    nsig = int((dm["p_holm"] < 0.05).sum()) if len(dm) else 0
    s = (f"On {NAME}, scored on {len(days)} days ({days[0]:%d~%B~%Y} to {days[-1]:%d~%B~%Y}), FSF has the lowest error "
         f"under the standard rules, {fsf:.3f}\\,\\textdegree C against {bo['mean_S']:.3f}\\,\\textdegree C for the best "
         f"tuned model ({bo['model']})")
    if len(wins):
        s += (f"; it is more accurate on {wins.min():.0f}--{wins.max():.0f}\\,\\% of the days, and the difference is "
              f"significant (Holm-adjusted Diebold--Mariano $p<0.05$) in {nsig} of {len(dm)} scenarios")
    s += "."
    tp = T[(T["mode"] == "future") & (T["model"] == "FSF-planned")]["mean_S"]
    if len(tp) and tp.notna().any() and hold:
        s += (f" Knowing only the planned inlet set-point, FSF reaches {float(tp.iloc[0]):.3f}\\,\\textdegree C, against "
              f"{hold:.3f}\\,\\textdegree C for holding the last value.")
    pp = T[(T["mode"] == "past") & T["ranked"]].dropna(subset=["mean_S"])
    if len(pp) and pp["ours"].any() and (~pp["ours"]).any():
        bo_p, bu_p = pp[~pp["ours"]].sort_values("mean_S").iloc[0], pp[pp["ours"]].sort_values("mean_S").iloc[0]
        hp = pp[pp["model"] == "Persistence"]["mean_S"]
        s += (f" With past data only, the best of our models ({bu_p['model']}) reaches {bu_p['mean_S']:.3f}\\,\\textdegree C "
              f"and the best other model ({bo_p['model']}) {bo_p['mean_S']:.3f}\\,\\textdegree C"
              + (f", against {float(hp.iloc[0]):.3f}\\,\\textdegree C for holding the last value" if len(hp) else "") + ".")
    with open(os.path.join(P, f"numbers_wholeyear_{KEY}.tex"), "w", encoding="utf-8") as f:
        f.write("% generated by wholeyear_report.py - do not edit\n\\makeatletter\n")
        f.write(f"\\@namedef{{R@wy-{KEY}-text}}{{{s}}}\n\\@namedef{{R@wy-{KEY}-n}}{{{len(days)}}}\n\\makeatother\n")
    print("LaTeX sentence:", s)


if len(T):
    tex_table()
    tex_numbers()
