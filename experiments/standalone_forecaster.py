"""
standalone_forecaster.py - an independent day-ahead forecaster that runs on the RAW Kula file

Needs only prob1.csv (no other model's output). Same protocol as the paper and our tuned runs:
  * one forecast per day at 00:00 for the next 24 hours (96 steps of 15 min)
  * test days 30 Apr - 21 Jun 2023 (53 days), settings chosen on the 14 days before (16-29 Apr)
  * the model is refitted from scratch on all earlier days before every forecast day
  * scenarios: S1 = 7 days of history, S2 = 7 days + calendar, S3 = 1 day + calendar
  * --drivers future = measured drivers of the forecast day are known (as in the paper)
    --drivers past   = realistic: only drivers up to midnight are used (yesterday's stand in)

How it forecasts (simple, no neural network, no random numbers):
  For each of the 96 steps of tomorrow it predicts the temperature with ONE ridge regression using
    - the drivers (AC power, cooling-unit power, outside temperature, ...)
    - the temperature at the same time on the previous 1 or 7 days
    - the current level (last hour and last 24 h) and how far today already differs from yesterday,
      faded out over 1 h, 6 h and 24 h (heat settles fast at first, then slowly)
    - calendar information in S2 and S3
  The only setting (ridge strength) is picked on the 14 validation days. A guard keeps forecasts
  inside the range the model has seen.

Run:   python standalone_forecaster.py                (looks for prob1.csv here)
       python standalone_forecaster.py --drivers past
Output (folder forecaster_results):
  predictions_s1.csv ...   time, actual, forecast for every step of every test day
  results_summary.csv      accuracy (N-RMSE, MAE), hottest-10% bias and TIME for each scenario
  run_log.txt              the same, in words
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = 96
START, STABLE = "2022-09-13 15:00", "2023-03-07"
VAL_START, TEST_START, TEST_END = "2023-04-16", "2023-04-30", "2023-06-21"
BASIC = {"P_ac-0": "P_AC", "P_cu-0": "P_CU", "T_out-0": "T_out", "T_MEAS-0": "T_cur", "T_celCC-0": "T_C"}
SCEN = {1: (7, False), 2: (7, True), 3: (1, True)}              # (days of history, calendar?)
PAPER = {1: 0.132, 2: 0.132, 3: 0.127}                           # best model in the paper
BAR = {1: 0.1014, 2: 0.1037, 3: 0.1064}                          # best tuned model of ours
TAUS = (4, 24, 96)                                               # 1 h, 6 h, 24 h in steps
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def load_kula(path):
    raw = pd.read_csv(path)
    if raw.shape[1] == 1:
        raw = pd.read_csv(path, sep=";")
    need = list(BASIC) + ["TLHC", "WeH"]
    miss = [c for c in need if c not in raw.columns]
    if miss:
        sys.exit(f"Not a Kula-format file, missing columns: {miss}")
    df = raw[list(BASIC)].rename(columns=BASIC).astype(np.float64)
    df["T_HC"] = raw["TLHC"].astype(np.float64)
    df["WoH"] = raw["WeH"].astype(np.float64)
    df.index = pd.date_range(START, periods=len(raw), freq="15min")
    qod, dow = df.index.hour * 4 + df.index.minute // 15, df.index.dayofweek
    df["QoD_sin"], df["QoD_cos"] = np.sin(2 * np.pi * qod / 96), np.cos(2 * np.pi * qod / 96)
    df["DoW_sin"], df["DoW_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return df.loc[STABLE:]


def day_features(y, X, cal, c, K, lagd):
    """Features for the 96 steps of the day that starts at index c (everything known at midnight, plus
    the drivers of the day itself if lagd == 0)."""
    h = np.arange(H)
    t = c + h
    drv = X[t - lagd]
    lags = np.stack([y[t - H * k] for k in range(1, K + 1)], axis=1)
    l1, l24 = y[c - 4:c].mean(), y[c - H:c].mean()
    delta = l1 - y[c - H - 4:c - H].mean()                       # how far today already differs from yesterday
    fade = np.stack([delta * np.exp(-h / tau) for tau in TAUS], axis=1)
    parts = [drv, lags, fade, np.column_stack([np.full(H, l24), np.full(H, l1)])]
    if cal is not None:
        parts.append(cal[t])
    return np.column_stack(parts)


def ridge_fit(F, T, lam):
    A = np.column_stack([F, np.ones(len(F))])
    pen = np.eye(A.shape[1]) * lam
    pen[-1, -1] = 0.0                                              # do not penalise the intercept
    return np.linalg.solve(A.T @ A + pen, A.T @ T)


def ridge_predict(F, w):
    return np.column_stack([F, np.ones(len(F))]) @ w


def walk(days_c, feats, targs, first_c, lam):
    """Forecast every day in days_c, refitting from scratch on all earlier complete days."""
    preds = []
    for c in days_c:
        tr = [j for j in feats if first_c <= j <= c - H]
        F = np.vstack([feats[j] for j in tr])
        T = np.concatenate([targs[j] for j in tr])
        w = ridge_fit(F, T, lam)
        lo, hi = T.min(), T.max()
        pad = 0.1 * (hi - lo)
        preds.append(np.clip(ridge_predict(feats[c], w), lo - pad, hi + pad))   # guard
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default="prob1.csv")
    ap.add_argument("--drivers", choices=["future", "past"], default="future")
    ap.add_argument("--out", default="forecaster_results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    log_lines = []

    def log(s):
        print(s, flush=True)
        log_lines.append(s)

    df = load_kula(a.data)
    y = df["T_HC"].to_numpy()
    X = df[["P_AC", "P_CU", "T_out", "T_cur", "T_C"]].to_numpy()
    cal_all = df[["QoD_sin", "QoD_cos", "DoW_sin", "DoW_cos", "WoH"]].to_numpy()
    idx = df.index
    lagd = 0 if a.drivers == "future" else H
    log(f"Raw data: {len(df)} rows, {idx[0]} -> {idx[-1]}.  Drivers: {a.drivers}.")
    c_of = lambda d: int(idx.get_loc(pd.Timestamp(d)))
    test_days = [d for d in pd.date_range(TEST_START, TEST_END, freq="D") if c_of(d) + H <= len(df)]
    val_days = list(pd.date_range(VAL_START, pd.Timestamp(TEST_START) - pd.Timedelta(days=1), freq="D"))
    rows = []
    for s, (K, use_cal) in SCEN.items():
        t0 = time.perf_counter()
        first_c = H * (K + 1)
        starts = list(range(first_c, len(df) - H + 1, H))
        starts = [c for c in starts if c % H == 0]
        feats = {c: day_features(y, X, cal_all if use_cal else None, c, K, lagd) for c in starts}
        targs = {c: y[c:c + H] for c in starts}
        t_feat = time.perf_counter() - t0
        # pick the ridge strength on the 14 validation days (walk-forward, same as the test)
        t1 = time.perf_counter()
        vc = [c_of(d) for d in val_days]
        best_lam, best_err = None, np.inf
        for lam in LAMBDAS:
            pv = walk(vc, feats, targs, first_c, lam)
            e = np.mean([np.sqrt(np.mean((p - targs[c]) ** 2)) for p, c in zip(pv, vc)])
            if e < best_err:
                best_lam, best_err = lam, e
        t_val = time.perf_counter() - t1
        # test: 53 days, refit from scratch every day
        t2 = time.perf_counter()
        tc = [c_of(d) for d in test_days]
        pt = walk(tc, feats, targs, first_c, best_lam)
        t_test = time.perf_counter() - t2
        total = time.perf_counter() - t0
        # forecast latency: one forecast once the model exists
        F = feats[tc[-1]]
        w = ridge_fit(np.vstack([feats[j] for j in starts if j <= tc[-1] - H]), np.concatenate([targs[j] for j in starts if j <= tc[-1] - H]), best_lam)
        t3 = time.perf_counter()
        for _ in range(1000):
            ridge_predict(F, w)
        lat_ms = (time.perf_counter() - t3)
        A = np.stack([targs[c] for c in tc])
        P = np.stack(pt)
        base = np.stack([y[c - H:c] for c in tc])                  # same as yesterday
        rm = np.sqrt(np.mean((P - A) ** 2, axis=1))
        mae = np.mean(np.abs(P - A), axis=1)
        top = A >= np.quantile(A, 0.9)
        pd.DataFrame({"time": np.concatenate([idx[c:c + H] for c in tc]), "actual": A.ravel(), "forecast": P.ravel()}) \
            .to_csv(out / f"predictions_s{s}.csv", index=False)
        row = dict(scenario=s, days=len(tc), n_rmse=rm.mean(), mae=mae.mean(),
                   baseline_same_as_yesterday=np.sqrt(np.mean((base - A) ** 2, axis=1)).mean(),
                   hottest10_bias=(P - A)[top].mean(), ridge_lambda=best_lam, parameters=F.shape[1] + 1,
                   seconds_total=total, seconds_features=t_feat, seconds_validation=t_val, seconds_test_53_days=t_test,
                   seconds_per_daily_refit=t_test / len(tc), ms_per_forecast=lat_ms, paper_best=PAPER[s], our_best_tuned=BAR[s])
        rows.append(row)
        log(f"S{s}: N-RMSE {row['n_rmse']:.4f} (paper {PAPER[s]:.3f}, our best tuned {BAR[s]:.4f}, same-as-yesterday "
            f"{row['baseline_same_as_yesterday']:.4f}) | MAE {row['mae']:.4f} | hottest-10% bias {row['hottest10_bias']:+.3f} | "
            f"ridge strength {best_lam} | TIME total {total:.1f} s (53 daily refits {t_test:.1f} s, "
            f"{1000 * t_test / len(tc):.0f} ms each; one forecast {lat_ms:.3f} ms)")
    t = pd.DataFrame(rows)
    t.to_csv(out / "results_summary.csv", index=False)
    log(f"\nMean N-RMSE over S1-S3: {t.n_rmse.mean():.4f}  (paper best {np.mean(list(PAPER.values())):.4f}, "
        f"our best tuned {np.mean(list(BAR.values())):.4f}).  Total time: {t.seconds_total.sum():.1f} s.")
    (out / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    main()
