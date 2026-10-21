"""
novel_hybrid_kula.py - NOVEL METHOD v1 on the Kula et al. dataset (prob1.csv)

"Adaptive horizon-wise hybrid + safety upper bound"
  1. Members: the already-tuned TiDE, TSMixer, XGBoost (their saved test predictions from your
     14-day / 100-trial run) + 'same time yesterday'.
  2. Every test day, member weights are re-estimated from the LAST --window days only
     (non-negative least squares, separately for each block of the 24-h horizon, shrunk towards
     equal weights for stability). No future information is used.
  3. Safety upper bound: forecast + the (1 - alpha) quantile of recent errors in the same horizon
     block (online split-conformal). Reports how often the real temperature stayed below it.

Run from C:\\Projects\\ayush.s  (needs prob1.csv, cuda_opt_code_val.py, the results folder):
    python novel_hybrid_kula.py
    python novel_hybrid_kula.py --window 7 --bins 8 --shrink 0.3
Writes novel_hybrid/ : summary.csv, daily_hybrid_s*.csv, weights_s*.csv, weights_s*.png
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

H = 96                                        # 15-min steps per day (Kula data)
PAPER = {1: {"tide": 0.153, "tsmixer": 0.136, "xgboost": 0.132},
         2: {"tide": 0.154, "tsmixer": 0.142, "xgboost": 0.132},
         3: {"tide": 0.127, "tsmixer": 0.145, "xgboost": 0.127}}


def load_member(res, m, s):
    f = res / f"preds_{m}_s{s}.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f, parse_dates=["timestamp"])
    return p.set_index("timestamp")


def day_stack(series, days):
    """(n_days, 96) array of a timestamp-indexed series for the given days."""
    out = np.full((len(days), H), np.nan)
    for i, d in enumerate(days):
        idx = pd.date_range(d, periods=H, freq="15min")
        out[i] = series.reindex(idx).to_numpy()
    return out


def fit_weights(P, y, shrink):
    """P (n, M) member forecasts, y (n,) truth -> non-negative weights summing to 1."""
    ok = ~np.isnan(P).any(1) & ~np.isnan(y)
    M = P.shape[1]
    if ok.sum() < 2 * M:
        return np.full(M, 1 / M)
    w, _ = nnls(P[ok], y[ok])
    w = w / w.sum() if w.sum() > 0 else np.full(M, 1 / M)
    return (1 - shrink) * w + shrink / M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_cuda_val14_100trials")
    ap.add_argument("--base", default="cuda_opt_code_val")
    ap.add_argument("--data", default="prob1.csv")
    ap.add_argument("--members", nargs="+", default=["tide", "tsmixer", "xgboost", "naive"])
    ap.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--window", type=int, default=14, help="past days used to set the weights")
    ap.add_argument("--bins", type=int, default=4, help="horizon blocks (4 = 6-hour blocks)")
    ap.add_argument("--shrink", type=float, default=0.2, help="pull towards equal weights (0..1)")
    ap.add_argument("--alpha", type=float, default=0.10, help="upper bound holds ~ (1 - alpha) of the time")
    ap.add_argument("--out", default="novel_hybrid")
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    base = importlib.import_module(a.base)
    df = base.load_data(base.find_file(a.data))
    y_all = df[base.TARGET]
    res, out = Path(a.results), Path(a.out)
    out.mkdir(exist_ok=True)
    bins = np.array_split(np.arange(H), a.bins)
    summary = []

    for s in a.scenarios:
        mem = {m: load_member(res, m, s) for m in a.members if m != "naive"}
        mem = {m: p for m, p in mem.items() if p is not None}
        if not mem:
            print(f"S{s}: no saved predictions found in {res}")
            continue
        first = next(iter(mem.values()))
        days = sorted(first.index.floor("D").unique())
        Y = day_stack(first["y_true"], days)
        names, F = [], []
        for m, p in mem.items():
            names.append(m)
            F.append(day_stack(p["y_pred"], days))
        if "naive" in a.members:                          # same time yesterday (known at 00:00)
            names.append("naive")
            F.append(day_stack(y_all.shift(H), days))
        F = np.stack(F, axis=-1)                          # (days, 96, M)
        M = len(names)

        hyb, upper = np.full_like(Y, np.nan), np.full_like(Y, np.nan)
        W = np.zeros((len(days), a.bins, M))
        for d in range(len(days)):
            lo = max(0, d - a.window)
            for b, hb in enumerate(bins):
                if d == 0:
                    w = np.full(M, 1 / M)
                else:
                    P = F[lo:d][:, hb, :].reshape(-1, M)
                    w = fit_weights(P, Y[lo:d][:, hb].ravel(), a.shrink)
                W[d, b] = w
                hyb[d, hb] = F[d][hb] @ w
                if d > 0:                                 # online conformal upper bound
                    past = (Y[lo:d][:, hb] - (F[lo:d][:, hb, :] @ w)).ravel()
                    past = past[~np.isnan(past)]
                    n = len(past)
                    q = np.quantile(past, min(1, np.ceil((n + 1) * (1 - a.alpha)) / n)) if n else np.nan
                    upper[d, hb] = hyb[d, hb] + q

        def daily(pred):
            e = pred - Y
            return np.sqrt(np.nanmean(e ** 2, 1)), np.nanmean(np.abs(e), 1)

        hy_n, hy_mae = daily(hyb)
        rows = {"day": days, "hybrid_n_rmse": hy_n, "hybrid_mae": hy_mae}
        for j, m in enumerate(names):
            rows[f"{m}_n_rmse"] = daily(F[:, :, j])[0]
        pd.DataFrame(rows).to_csv(out / f"daily_hybrid_s{s}.csv", index=False)
        wdf = pd.DataFrame([{"day": days[d], "block": b, **{names[j]: W[d, b, j] for j in range(M)}}
                            for d in range(len(days)) for b in range(a.bins)])
        wdf.to_csv(out / f"weights_s{s}.csv", index=False)

        valid = ~np.isnan(upper) & ~np.isnan(Y)
        coverage = np.mean(Y[valid] <= upper[valid])
        hot = Y >= np.nanquantile(Y, 0.9)
        bias_hot = np.nanmean((hyb - Y)[hot])
        member_means = {m: np.nanmean(daily(F[:, :, j])[0]) for j, m in enumerate(names)}
        best_m = min((m for m in names if m != "naive"), key=member_means.get)
        best_daily = daily(F[:, :, names.index(best_m)])[0]
        p = stats.ttest_rel(hy_n, best_daily, nan_policy="omit").pvalue
        r = {"scenario": s, "hybrid_n_rmse": np.nanmean(hy_n), "hybrid_mae": np.nanmean(hy_mae),
             "best_single": best_m, "best_single_n_rmse": member_means[best_m],
             "change_vs_best_pct": 100 * (np.nanmean(hy_n) / member_means[best_m] - 1),
             "p_value_vs_best": p,
             "change_vs_paper_best_pct": 100 * (np.nanmean(hy_n) / min(PAPER[s].values()) - 1),
             f"upper_bound_coverage_target_{1 - a.alpha:.0%}": coverage,
             "upper_bound_mean_margin": np.nanmean((upper - hyb)[valid]),
             "hybrid_bias_hottest10pct": bias_hot}
        for m in names:
            r[f"{m}_n_rmse"] = member_means[m]
        summary.append(r)

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, a.bins, figsize=(4 * a.bins, 3.4), sharey=True)
            for b in range(a.bins):
                sub = wdf[wdf.block == b]
                axes[b].stackplot(sub["day"], *[sub[m] for m in names], labels=names)
                axes[b].set_title(f"hours {b * 24 // a.bins}-{(b + 1) * 24 // a.bins}")
                axes[b].tick_params(axis="x", rotation=45)
            axes[0].set_ylabel("weight")
            axes[-1].legend(fontsize=7, loc="upper right")
            fig.suptitle(f"Scenario {s}: how much each model is trusted, per part of the day")
            fig.tight_layout()
            fig.savefig(out / f"weights_s{s}.png", dpi=140)
            plt.close(fig)
        except Exception as e:
            print("plot skipped:", e)

    if not summary:
        sys.exit("Nothing to evaluate.")
    t = pd.DataFrame(summary)
    t.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 100 + "\nNOVEL HYBRID v1 vs single models (test N-RMSE, lower is better)\n" + "=" * 100)
    cols = ["scenario", "hybrid_n_rmse", "best_single", "best_single_n_rmse", "change_vs_best_pct",
            "p_value_vs_best", "change_vs_paper_best_pct"]
    print(t[cols].round(4).to_string(index=False))
    cov_col = [c for c in t.columns if c.startswith("upper_bound_coverage")][0]
    print("\nSafety upper bound:")
    print(t[["scenario", cov_col, "upper_bound_mean_margin", "hybrid_bias_hottest10pct"]].round(4)
          .to_string(index=False))
    print(f"\nMean N-RMSE  hybrid {t.hybrid_n_rmse.mean():.4f} | best single {t.best_single_n_rmse.mean():.4f}"
          f" | paper best {np.mean([min(PAPER[s].values()) for s in t.scenario]):.4f}")
    print(f"Saved in {out.resolve()}")


if __name__ == "__main__":
    main()
