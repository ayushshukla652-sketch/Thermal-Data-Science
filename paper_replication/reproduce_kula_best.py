"""
reproduce_kula_best.py - re-run the BEST settings already found (no new tuning) once on the
Kula et al. dataset (prob1.csv) and check that the published-in-deck results are reproduced.

It reuses YOUR OWN pipeline (cuda_opt_code_val.py): the same data loading, models, daily
retraining and 53 test days, so the only thing that can differ is run-to-run randomness.

Run from C:\\Projects\\ayush.s  (where prob1.csv, cuda_opt_code_val.py and the results folder are):
    python reproduce_kula_best.py
    python reproduce_kula_best.py --models xgboost --scenarios 3        # one quick check
    python reproduce_kula_best.py --results results_cuda_100trials       # another run

Reads   <results>/best_<model>_s<scenario>.json   (the winning settings)
        <results>/daily_<model>_s<scenario>.csv   (the stored test results to compare with)
Writes  repro_check/  daily_*, preds_*, reproduction_summary.csv  (nothing existing is touched)

How to read the result
  * XGBoost: should match almost exactly (difference ~0%).
  * TiDE / TSMixer on a GPU: small differences (typically < 1-3%) are normal, because GPU
    training is not bit-for-bit deterministic. A large difference means something changed
    (data file, library versions, or code).
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_NRMSE = {("tide", 1): 0.153, ("tsmixer", 1): 0.136, ("xgboost", 1): 0.132,
               ("tide", 2): 0.154, ("tsmixer", 2): 0.142, ("xgboost", 2): 0.132,
               ("tide", 3): 0.127, ("tsmixer", 3): 0.145, ("xgboost", 3): 0.127}
NAMES = {"tide": "TiDE", "tsmixer": "TSMixer", "xgboost": "XGBoost"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_cuda_val14_100trials",
                    help="folder with best_*.json and daily_*.csv of the run to reproduce")
    ap.add_argument("--base", default="cuda_opt_code_val",
                    help="your pipeline script (without .py) whose functions are reused")
    ap.add_argument("--data", default="prob1.csv")
    ap.add_argument("--models", nargs="+", default=["tide", "tsmixer", "xgboost"])
    ap.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default="repro_check")
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    base = importlib.import_module(a.base)          # your own cuda_opt_code_val.py
    res, out = Path(a.results), Path(a.out)
    out.mkdir(exist_ok=True)
    if not res.exists():
        sys.exit(f"Results folder not found: {res.resolve()}")

    df = base.load_data(base.find_file(a.data))
    print(f"Data: {len(df):,} rows | test {base.TEST_START} -> {base.TEST_END} | results from {res}")

    rows = []
    for s in a.scenarios:
        for m in a.models:
            bj = res / f"best_{m}_s{s}.json"
            if not bj.exists():
                print(f"  skip {NAMES[m]} S{s}: {bj.name} not found")
                continue
            best = json.loads(bj.read_text())
            params = best["params"]
            stored_f = res / f"daily_{m}_s{s}.csv"
            stored = pd.read_csv(stored_f) if stored_f.exists() else None

            print(f"\n=== {NAMES[m]} | Scenario {s} | settings from {bj.name} ===")
            print("    " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in params.items()))
            base.seed_everything(base.GLOBAL_SEED)       # same seed as the original run
            t0 = time.time()
            daily, preds = base.evaluate_test(model_name=m, params=params, df=df, scenario=s)
            mins = (time.time() - t0) / 60
            daily.to_csv(out / f"daily_{m}_s{s}.csv", index=False)
            preds.to_csv(out / f"preds_{m}_s{s}.csv", index=False)

            new_n, new_mae = daily["n_rmse"].mean(), daily["mae"].mean()
            old_n = stored["n_rmse"].mean() if stored is not None else np.nan
            old_mae = stored["mae"].mean() if stored is not None and "mae" in stored else np.nan
            diff = 100 * (new_n - old_n) / old_n if old_n == old_n else np.nan
            same_days = (stored is not None and len(stored) == len(daily))
            corr = (np.corrcoef(stored["n_rmse"], daily["n_rmse"])[0, 1]
                    if same_days and len(daily) > 2 else np.nan)
            verdict = ("no stored result to compare" if diff != diff else
                       "REPRODUCED" if abs(diff) < 1 else
                       "CLOSE (normal GPU noise)" if abs(diff) < 3 else "DIFFERENT - check")
            rows.append({"model": NAMES[m], "scenario": s, "paper_nrmse": PAPER_NRMSE[(m, s)],
                         "stored_nrmse": old_n, "rerun_nrmse": new_n, "diff_pct": diff,
                         "stored_mae": old_mae, "rerun_mae": new_mae, "days": len(daily),
                         "daily_correlation": corr, "rerun_vs_paper_pct":
                             100 * (new_n - PAPER_NRMSE[(m, s)]) / PAPER_NRMSE[(m, s)],
                         "minutes": round(mins, 1), "verdict": verdict})
            print(f"  -> stored N-RMSE {old_n:.4f} | re-run {new_n:.4f} | difference {diff:+.2f}% "
                  f"| {verdict} | {mins:.1f} min")
            pd.DataFrame(rows).to_csv(out / "reproduction_summary.csv", index=False)

    if not rows:
        sys.exit("Nothing was run (no best_*.json files found).")
    t = pd.DataFrame(rows)
    print("\n" + "=" * 100 + f"\nREPRODUCTION CHECK (test N-RMSE over {int(t.days.max())} test days; lower is better)\n" + "=" * 100)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t[["model", "scenario", "paper_nrmse", "stored_nrmse", "rerun_nrmse", "diff_pct",
                 "rerun_vs_paper_pct", "verdict"]].round(4).to_string(index=False))
    print(f"\nMean N-RMSE  stored {t.stored_nrmse.mean():.4f} | re-run {t.rerun_nrmse.mean():.4f} | "
          f"paper {t.paper_nrmse.mean():.4f}")
    print(f"Saved: {(out / 'reproduction_summary.csv').resolve()}")


if __name__ == "__main__":
    main()
