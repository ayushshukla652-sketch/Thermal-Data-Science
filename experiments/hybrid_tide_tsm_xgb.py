"""
hybrid_tide_tsm_xgb.py - simple hybrids of your saved TiDE, TSMixer and XGBoost forecasts (Kula data)

What it does
  Reads the saved test forecasts of the three tuned models (53 test days, 96 steps per day)
  and tests four simple ways of combining them. Every day is predicted using ONLY earlier days
  (no peeking at the future), so the result is honest.

  H1  Average        plain average of the three (no learning, nothing to overfit)
  H2  Switch         for each 6-hour part of the day, use ONLY the model that did best over the last 14 days
  H3  Bias-corrected H1 plus half of the average error made at the same time of day over the last 7 days
  H4  XGBoost fix    a small XGBoost learns, from the last 28 days, how far the average is off and corrects it

Usage (in the folder that holds the saved forecasts, e.g. C:\\Projects\\ayush.s):
    python hybrid_tide_tsm_xgb.py                      # looks in repro_check, then results_cuda_val14_100trials
    python hybrid_tide_tsm_xgb.py --folder repro_check

Needs files named preds_tide_s1.csv, preds_tsmixer_s1.csv, preds_xgboost_s1.csv (and s2, s3).
Writes hybrid_results/summary.csv. Takes seconds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

H = 96                                             # 15-minute steps per day on Kula's data
MODELS = ["tide", "tsmixer", "xgboost"]
NAMES = {"tide": "TiDE", "tsmixer": "TSMixer", "xgboost": "XGBoost"}
BAR = {1: 0.1014, 2: 0.1037, 3: 0.1064}            # best single tuned model per scenario (from our runs)


def load(path):
    d = pd.read_csv(path)
    low = {c.lower(): c for c in d.columns}
    tcol = next((low[k] for k in low if k in ("timestamp", "time", "date", "datetime", "ds", "index")), d.columns[0])

    def pick(words):
        for k, c in low.items():
            if c != tcol and any(w in k for w in words):
                return c
        return None

    ycol, pcol = pick(("true", "actual", "truth", "obs")), pick(("pred", "forecast", "hat"))
    if ycol is None or pcol is None:
        sys.exit(f"Cannot find the actual / forecast columns in {path}. Columns are: {list(d.columns)}")
    out = pd.DataFrame({"y": d[ycol].to_numpy(float), "p": d[pcol].to_numpy(float)}, index=pd.to_datetime(d[tcol]))
    return out[~out.index.duplicated()].sort_index()


def day_matrix(df, days):
    return np.stack([df.loc[d: d + pd.Timedelta(minutes=15 * (H - 1))].to_numpy(float) for d in days])


def get_scenario(folder, s):
    frames = {m: load(Path(folder) / f"preds_{m}_s{s}.csv") for m in MODELS}
    idx = frames[MODELS[0]].index
    for m in MODELS[1:]:
        idx = idx.intersection(frames[m].index)
    n_per_day = pd.Series(1, index=idx).groupby(idx.floor("D")).sum()
    days = n_per_day[n_per_day == H].index                     # complete days only
    A = day_matrix(frames[MODELS[0]].loc[idx, "y"], days)
    P = np.stack([day_matrix(frames[m].loc[idx, "p"], days) for m in MODELS])   # (3, days, 96)
    return days, A, P


def rmse_days(F, A):
    return np.sqrt(np.mean((F - A) ** 2, axis=1))


def hybrids(A, P):
    n = A.shape[0]
    avg = P.mean(axis=0)
    out = {"H1 Average": avg.copy(), "H2 Switch": avg.copy(), "H3 Bias-corrected": avg.copy(), "H4 XGBoost fix": avg.copy()}
    blocks = np.array_split(np.arange(H), 4)
    try:
        from xgboost import XGBRegressor
    except ImportError:
        XGBRegressor = None
    tod = np.arange(H) / H * 2 * np.pi
    for i in range(n):
        # H2: per 6-hour block, the single model with the lowest error over the last 14 days
        if i >= 3:
            lo = max(0, i - 14)
            for b in blocks:
                err = [np.sqrt(np.mean((P[k, lo:i][:, b] - A[lo:i][:, b]) ** 2)) for k in range(3)]
                out["H2 Switch"][i, b] = P[int(np.argmin(err)), i, b]
        # H3: add half of the recent same-time-of-day error of the average
        if i >= 1:
            lo = max(0, i - 7)
            out["H3 Bias-corrected"][i] = avg[i] + 0.5 * np.mean(A[lo:i] - avg[lo:i], axis=0)
        # H4: a small XGBoost learns the average's error from the last 28 days
        if XGBRegressor is not None and i >= 14:
            lo = max(0, i - 28)
            def feats(ii):
                f = P[:, ii].reshape(3, -1)
                return np.column_stack([f[0], f[1], f[2], f.mean(0), f.max(0) - f.min(0), np.tile(np.sin(tod), len(np.atleast_1d(ii))), np.tile(np.cos(tod), len(np.atleast_1d(ii)))])
            Xtr = np.vstack([feats(np.array([j])) for j in range(lo, i)])
            ytr = np.concatenate([A[j] - avg[j] for j in range(lo, i)])
            m = XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, n_jobs=4, verbosity=0, random_state=0)
            m.fit(Xtr, ytr)
            corr = m.predict(feats(np.array([i])))
            lim = 2 * ytr.std()
            out["H4 XGBoost fix"][i] = avg[i] + np.clip(corr, -lim, lim)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=None)
    ap.add_argument("--out", default="hybrid_results")
    a = ap.parse_args()
    folder = a.folder
    if folder is None:
        for f in ("repro_check", "results_cuda_val14_100trials"):
            if all((Path(f) / f"preds_{m}_s1.csv").exists() for m in MODELS):
                folder = f
                break
    if folder is None:
        sys.exit("Could not find preds_tide_s1.csv, preds_tsmixer_s1.csv and preds_xgboost_s1.csv. "
                 "Use --folder <folder with those files>.")
    print(f"Using saved forecasts from: {folder}")
    rows = []
    for s in (1, 2, 3):
        days, A, P = get_scenario(folder, s)
        print(f"\nScenario {s}: {len(days)} complete test days")
        res = {NAMES[m]: rmse_days(P[k], A) for k, m in enumerate(MODELS)}
        top = A >= np.quantile(A, 0.9)
        hot = {NAMES[m]: float(np.mean((P[k] - A)[top])) for k, m in enumerate(MODELS)}
        for name, F in hybrids(A, P).items():
            res[name] = rmse_days(F, A)
            hot[name] = float(np.mean((F - A)[top]))
        single = {k: v.mean() for k, v in res.items() if k in NAMES.values()}
        best_single = min(single, key=single.get)
        print(f"  {'Method':20s} {'N-RMSE':>8s} {'vs best single':>15s} {'p-value':>8s} {'hottest-10% bias':>17s}")
        for name, v in res.items():
            p = np.nan if name == best_single else stats.ttest_rel(v, res[best_single]).pvalue
            chg = 100 * (v.mean() / single[best_single] - 1)
            print(f"  {name:20s} {v.mean():8.4f} {chg:+14.1f}% {p:8.3f} {hot[name]:+17.3f}")
            rows.append(dict(scenario=s, method=name, n_rmse=v.mean(), vs_best_single_pct=chg, p_value=p, hot_bias=hot[name],
                             best_single=best_single, bar_to_beat=BAR[s]))
    t = pd.DataFrame(rows)
    Path(a.out).mkdir(exist_ok=True)
    t.to_csv(Path(a.out) / "summary.csv", index=False)
    print("\nMean N-RMSE over the three scenarios (bar to beat = best single model in each scenario, mean "
          f"{np.mean(list(BAR.values())):.4f}):")
    print(t.groupby("method").n_rmse.mean().sort_values().round(4).to_string())
    print(f"\nSaved: {Path(a.out) / 'summary.csv'}")


if __name__ == "__main__":
    main()
