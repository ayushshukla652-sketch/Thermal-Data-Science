"""
CUDA HYPERPARAMETER OPTIMISATION WITH 7- AND 14-DAY VALIDATION SCREENING
=======================================================================

Based on cuda_opt_code.py / cuda_opt_code_val.py. Same data handling, models,
search spaces and scenarios, but both validation windows run in ONE script and the
results are compared at the end.

Models     : TiDE, TSMixer (GPU via PyTorch Lightning), XGBoost (CUDA)
Scenarios  : S1 = 672-step lookback, basic | S2 = 672, extended | S3 = 96, extended
Validation : windows ending 2023-04-29 (default 7 and 14 days -> start 04-23 / 04-16)
Test       : 2023-04-30 .. 2023-06-22, never used for selection

Changes compared with the reference scripts
  1. Both validation lengths in one run (--val-days 7 14). Each window/model/scenario
     gets its OWN Optuna study, so trials scored on different windows are never mixed
     (in the reference scripts the study name ignored the window, so reusing --out
     with a different --val-start silently mixed 7-day and 14-day trials).
  2. N-RMSE is now normalised: RMSE / std(T_HC) on data before the first validation
     day, as in the paper. The reference column "n_rmse" was RMSE in degC.
     Both are reported (n_rmse and rmse_c), plus MAE, N-MAE and MAPE.
  3. --cov-mode: "future" (reference/paper behaviour: measured covariates for the
     forecast day are treated as known) or "past" (realistic: measured covariates
     only up to forecast time, calendar features as future covariates).
  4. Paper's best settings are tried first in every study (--no-paper-start to skip),
     so tuned results can only match or beat the paper on validation.
  5. Optuna pruning of poor trials after a few validation days (--no-prune to skip).
  6. Final test results are cached by a hash of the parameters, so changed parameters
     are re-tested and identical parameters from both windows are run only once.
     --force exists now (the reference printed it but had no such option).
  7. Comparison report: chosen parameters, validation vs test scores, paper-style
     t-tests (alpha = 0.1), ranking agreement, and hot-period bias per window.

Examples
  python cuda_opt_multival.py                          # 7 and 14 days, all models
  python cuda_opt_multival.py --trials 40
  python cuda_opt_multival.py --models tide xgboost --scenarios 3
  python cuda_opt_multival.py --val-days 7 14 21
  python cuda_opt_multival.py --cov-mode past --out results_pastcov
Resume: run the same command again (SQLite studies and test caches persist).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 1))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count() or 1))

try:
    import torch
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
except Exception:
    torch = None

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------
# CONSTANTS (same as the reference scripts)
# ---------------------------------------------------------------------
TARGET = "T_HC"
BASIC = ["P_AC", "P_CU", "T_out", "T_cur", "T_C"]
EXTENDED = ["DoW_sin", "DoW_cos", "WoH", "QoD_sin", "QoD_cos"]
HORIZON = 96
START = "2022-09-13 15:00"
STABLE = "2023-03-07"
VALIDATION_END = "2023-04-29"
TEST_START = "2023-04-30"
TEST_END = "2023-06-22"
SCENARIOS = {1: (672, "basic"), 2: (672, "extended"), 3: (96, "extended")}
MODEL_NAMES = {"tide": "TiDE", "tsmixer": "TSMixer", "xgboost": "XGBoost"}
NEURAL_MODELS = {"tide", "tsmixer"}
DEFAULT_OUT = "results_cuda_multival"
GLOBAL_SEED = 42
ALPHA = 0.1

# Paper's selected settings (Kula et al. 2025, Tables 6-9), mapped onto this search space.
PAPER_START = {
    "tide": {"learning_rate": 1e-3, "weight_decay": 1e-7, "hidden_size": 128,
             "num_encoder_layers": 4, "decoder_output_dim": 5, "dropout": 0.0,
             "batch_size": 32, "n_epochs": 80},
    "tsmixer": {"learning_rate": 1e-3, "weight_decay": 1e-7, "hidden_size": 256,
                "ff_size": 64, "num_blocks": 2, "dropout": 0.1,
                "batch_size": 32, "n_epochs": 60},
    "xgboost": {"learning_rate": 0.01, "max_depth": 4, "n_estimators": 1000,
                "min_child_weight": 1, "subsample": 1.0, "colsample_bytree": 1.0,
                "reg_alpha": 1e-8, "reg_lambda": 1.0, "gamma": 0.0},
}

DEVICE = "cuda"          # set in main()
COV_MODE = "future"      # set in main()


def seed_everything(seed=GLOBAL_SEED):
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


seed_everything()


def free_memory():
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_hardware(models):
    print("\n" + "=" * 78 + "\nHARDWARE\n" + "=" * 78)
    if torch is None and NEURAL_MODELS & set(models):
        sys.exit("PyTorch is not importable; TiDE/TSMixer cannot run.")
    if torch is not None:
        print("PyTorch       :", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU           :", torch.cuda.get_device_name(0))
            print("VRAM GB       :", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    print("Device used   :", DEVICE)
    print("=" * 78)


# ---------------------------------------------------------------------
# DATA (identical to the reference load_data)
# ---------------------------------------------------------------------
def find_file(name="prob1.csv"):
    for p in [Path(name), Path("./") / name, Path("data") / name]:
        if p.exists():
            return str(p)
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        hits = list(kaggle.rglob("*.csv"))
        if hits:
            return str(hits[0])
    raise FileNotFoundError(f"Could not find {name}. Place prob1.csv beside this script.")


def load_data(path):
    raw = pd.read_csv(path)
    if raw.shape[1] == 1:
        raw = pd.read_csv(path, sep=";")
    base = {"P_ac-0": "P_AC", "P_cu-0": "P_CU", "T_out-0": "T_out",
            "T_MEAS-0": "T_cur", "T_celCC-0": "T_C", "TLHC": TARGET}
    missing = [c for c in base if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = raw[list(base)].rename(columns=base).copy()
    if "WeH" not in raw.columns:
        raise ValueError("Dataset is missing WeH column.")
    df["WoH"] = raw["WeH"].to_numpy(float)
    df.index = pd.date_range(START, periods=len(raw), freq="15min")
    df.index.name = "timestamp"
    if "P_ac-1" in raw.columns:
        a, b = raw["P_ac-1"].to_numpy()[1:], raw["P_ac-0"].to_numpy()[:-1]
        if not np.isclose(a, b, atol=1e-3).all():
            raise ValueError("Rows do not appear to be sequential.")
    qod = (df.index.hour * 4 + df.index.minute // 15).to_numpy()
    dow = df.index.dayofweek.to_numpy()
    df["QoD_sin"] = np.sin(2 * np.pi * qod / 96)
    df["QoD_cos"] = np.cos(2 * np.pi * qod / 96)
    df["DoW_sin"] = np.sin(2 * np.pi * dow / 7)
    df["DoW_cos"] = np.cos(2 * np.pi * dow / 7)
    return df.loc[STABLE:].copy()


def validation_days_for(n_days):
    end = pd.Timestamp(VALIDATION_END)
    return pd.date_range(end - pd.Timedelta(days=n_days - 1), end, freq="D")


# ---------------------------------------------------------------------
# SERIES AND COVARIATES
# ---------------------------------------------------------------------
def prepare_series(df, scenario):
    """Returns target, past covariates, future covariates, lookback.
    future mode : every covariate is a future covariate (reference behaviour).
    past mode   : measured variables are past covariates, calendar ones future."""
    from darts import TimeSeries
    lookback, varset = SCENARIOS[scenario]
    ext = EXTENDED if varset == "extended" else []
    target = TimeSeries.from_series(df[TARGET].astype("float32"), freq="15min")

    def ts(cols):
        return TimeSeries.from_dataframe(df[cols].astype("float32"), freq="15min") if cols else None

    if COV_MODE == "future":
        return target, None, ts(BASIC + ext), lookback
    return target, ts(BASIC), ts(ext), lookback


# ---------------------------------------------------------------------
# MODEL BUILDERS (same settings as the reference)
# ---------------------------------------------------------------------
def trainer_kwargs():
    return {"accelerator": "gpu" if DEVICE == "cuda" else "cpu", "devices": 1,
            "enable_progress_bar": False, "enable_model_summary": False, "logger": False}


def build_tide(params, lookback):
    from darts.models import TiDEModel
    return TiDEModel(input_chunk_length=lookback, output_chunk_length=HORIZON,
                     num_encoder_layers=params["num_encoder_layers"],
                     decoder_output_dim=params["decoder_output_dim"],
                     hidden_size=params["hidden_size"], dropout=params["dropout"],
                     n_epochs=params["n_epochs"], batch_size=params["batch_size"],
                     optimizer_kwargs={"lr": params["learning_rate"],
                                       "weight_decay": params["weight_decay"]},
                     use_static_covariates=False, random_state=GLOBAL_SEED,
                     pl_trainer_kwargs=trainer_kwargs())


def build_tsmixer(params, lookback):
    from darts.models import TSMixerModel
    return TSMixerModel(input_chunk_length=lookback, output_chunk_length=HORIZON,
                        hidden_size=params["hidden_size"], ff_size=params["ff_size"],
                        num_blocks=params["num_blocks"], dropout=params["dropout"],
                        n_epochs=params["n_epochs"], batch_size=params["batch_size"],
                        optimizer_kwargs={"lr": params["learning_rate"],
                                          "weight_decay": params["weight_decay"]},
                        use_static_covariates=False, random_state=GLOBAL_SEED,
                        pl_trainer_kwargs=trainer_kwargs())


def build_xgboost(params, lookback, has_past, has_future, cpu_count):
    from darts.models import XGBModel
    kw = dict(lags=lookback, output_chunk_length=HORIZON, multi_models=False)
    if has_past:
        kw["lags_past_covariates"] = lookback
    if has_future:
        kw["lags_future_covariates"] = (lookback, HORIZON)
    device_kw = {"device": "cuda", "tree_method": "hist"} if DEVICE == "cuda" else {"tree_method": "hist"}
    return XGBModel(max_depth=params["max_depth"], learning_rate=params["learning_rate"],
                    n_estimators=params["n_estimators"],
                    min_child_weight=params["min_child_weight"], subsample=params["subsample"],
                    colsample_bytree=params["colsample_bytree"], reg_alpha=params["reg_alpha"],
                    reg_lambda=params["reg_lambda"], gamma=params["gamma"],
                    n_jobs=cpu_count, verbosity=0, random_state=GLOBAL_SEED,
                    **device_kw, **kw)


# ---------------------------------------------------------------------
# OPTUNA SEARCH SPACES (same ranges as the reference)
# ---------------------------------------------------------------------
def suggest(model_name, trial):
    if model_name == "tide":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 96, 128, 160, 192, 256, 320]),
            "num_encoder_layers": trial.suggest_int("num_encoder_layers", 1, 6),
            "decoder_output_dim": trial.suggest_categorical("decoder_output_dim", [1, 2, 4, 5, 8]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.35, step=0.05),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "n_epochs": trial.suggest_categorical("n_epochs", [40, 60, 80, 100, 120]),
        }
    if model_name == "tsmixer":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 96, 128, 192, 256, 320, 384, 512]),
            "ff_size": trial.suggest_categorical("ff_size", [32, 64, 96, 128, 192, 256]),
            "num_blocks": trial.suggest_int("num_blocks", 1, 6),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4, step=0.05),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
            "n_epochs": trial.suggest_categorical("n_epochs", [40, 60, 80, 100, 120]),
        }
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "n_estimators": trial.suggest_int("n_estimators", 200, 1500, step=100),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0, step=0.05),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0, step=0.05),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 100.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


# ---------------------------------------------------------------------
# ONE DAILY FORECAST (retrained on all data before the day, as in the paper)
# ---------------------------------------------------------------------
def fit_predict_one(model_name, params, target, past, fut, day, lookback, cpu_count):
    from darts.dataprocessing.transformers import Scaler
    from sklearn.preprocessing import StandardScaler

    train = target.drop_after(day)            # drop_after excludes `day` -> ends 23:45
    actual = target.slice(day, day + pd.Timedelta(minutes=15 * (HORIZON - 1)))
    if len(actual) < HORIZON:
        return None, None

    if model_name in NEURAL_MODELS:
        ts_sc = Scaler(StandardScaler())
        y_tr = ts_sc.fit_transform(train)
        cov = {}
        for key, c in (("past_covariates", past), ("future_covariates", fut)):
            if c is not None:
                sc = Scaler(StandardScaler())
                sc.fit(c.drop_after(day))
                cov[key] = sc.transform(c)
        model = build_tide(params, lookback) if model_name == "tide" else build_tsmixer(params, lookback)
        model.fit(y_tr, **cov)
        pred = ts_sc.inverse_transform(model.predict(HORIZON, series=y_tr, **cov))
    else:
        cov = {}
        if past is not None:
            cov["past_covariates"] = past
        if fut is not None:
            cov["future_covariates"] = fut
        model = build_xgboost(params, lookback, past is not None, fut is not None, cpu_count)
        model.fit(train, **cov)
        pred = model.predict(HORIZON, series=train, **cov)

    if pred.start_time() != actual.start_time():
        raise ValueError(f"forecast starts {pred.start_time()} but actuals start {actual.start_time()}")
    return pred.values().ravel()[:HORIZON], actual.values().ravel()


def day_metrics(yp, yt, y_std):
    err = yp - yt
    rmse = math.sqrt(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    return {"n_rmse": rmse / y_std, "rmse_c": rmse, "n_mae": mae / y_std,
            "mae_c": mae, "mape_pct": float(100 * np.mean(np.abs(err / yt)))}


# ---------------------------------------------------------------------
# OPTUNA STUDY FOR ONE (validation window, model, scenario)
# ---------------------------------------------------------------------
def run_optimization(model_name, scenario, df, val_days, n_trials, out_dir, cpu_count,
                     y_std, prune, paper_start):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    target, past, fut, lookback = prepare_series(df, scenario)
    n_val = len(val_days)

    def objective(trial):
        params = suggest(model_name, trial)
        scores = []
        for step, day in enumerate(val_days):
            yp, yt = fit_predict_one(model_name, params, target, past, fut, day, lookback, cpu_count)
            free_memory()
            if yp is None:
                continue
            scores.append(day_metrics(yp, yt, y_std)["n_rmse"])
            trial.report(float(np.mean(scores)), step)
            if prune and trial.should_prune():
                raise optuna.TrialPruned()
        if not scores:
            return float("inf")
        trial.set_user_attr("daily_n_rmse", scores)
        return float(np.mean(scores))

    study_name = f"{model_name}_s{scenario}_val{n_val}d_{COV_MODE}"
    storage = "sqlite:///" + str((Path(out_dir) / "optuna_studies.db").resolve())
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=min(3, n_val - 1))
              if prune else optuna.pruners.NopPruner())
    study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True,
                                direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=GLOBAL_SEED),
                                pruner=pruner)
    if paper_start and len(study.trials) == 0:
        study.enqueue_trial(PAPER_START[model_name])

    done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, n_trials - done)
    print("\n" + "=" * 78)
    print(f"OPTIMISING {MODEL_NAMES[model_name]} | S{scenario} | "
          f"validation {val_days[0].date()} -> {val_days[-1].date()} ({n_val} days)")
    print("=" * 78)
    print(f"Finished trials: {done} | new: {remaining} | requested: {n_trials}")
    if remaining:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, show_progress_bar=False)

    best = study.best_trial
    print(f"Best validation N-RMSE: {best.value:.5f}")
    for k, v in best.params.items():
        print(f"  {k}: {v}")
    study.trials_dataframe().to_csv(Path(out_dir) / f"{study_name}_trials.csv", index=False)
    with open(Path(out_dir) / f"best_{study_name}.json", "w") as f:
        json.dump({"model": model_name, "scenario": scenario, "validation_days": n_val,
                   "cov_mode": COV_MODE, "validation_n_rmse": best.value,
                   "params": best.params}, f, indent=2)
    return best.params, best.value


# ---------------------------------------------------------------------
# FINAL TEST
# ---------------------------------------------------------------------
def evaluate_test(model_name, params, df, scenario, cpu_count, y_std, test_end):
    target, past, fut, lookback = prepare_series(df, scenario)
    rows, preds = [], []
    for day in pd.date_range(TEST_START, test_end, freq="D"):
        yp, yt = fit_predict_one(model_name, params, target, past, fut, day, lookback, cpu_count)
        free_memory()
        if yp is None:
            continue
        m = day_metrics(yp, yt, y_std)
        rows.append({"day": day.date(), **m})
        preds.append(pd.DataFrame({"timestamp": pd.date_range(day, periods=HORIZON, freq="15min"),
                                   "y_true": yt, "y_pred": yp}))
        print(f"    {MODEL_NAMES[model_name]} S{scenario} {day.date()} N-RMSE={m['n_rmse']:.4f}",
              flush=True)
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def params_hash(model_name, scenario, params, test_end):
    key = json.dumps([model_name, scenario, COV_MODE, test_end, params], sort_keys=True, default=str)
    return hashlib.md5(key.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------
# COMPARISON REPORT
# ---------------------------------------------------------------------
def comparison_report(results, daily_all, preds_all, out_dir, val_lengths):
    res = pd.DataFrame(results)
    res.to_csv(out_dir / "optimization_summary.csv", index=False)
    if daily_all.empty:
        print(res.to_string(index=False))
        return

    print("\n" + "=" * 78 + "\nVALIDATION-WINDOW SCREENING REPORT\n" + "=" * 78)

    # 1. test errors per window
    for metric in ["n_rmse", "mae_c", "mape_pct"]:
        tab = daily_all.pivot_table(index=["scenario", "model"], columns="val_days",
                                    values=metric, aggfunc="mean")
        tab.columns = [f"{c}d" for c in tab.columns]
        print(f"\nTest {metric} (mean over test days), by validation length:")
        print(tab.round(4).to_string())

    # 2. same hyperparameters?
    print("\nDid the validation windows choose the same hyperparameters?")
    for (m, s), g in res.groupby(["model", "scenario"]):
        same = g["params"].nunique() == 1
        vals = ", ".join(f"{r.val_days}d val={r.validation_n_rmse:.4f}" for r in g.itertuples())
        print(f"  {MODEL_NAMES[m]:<8} S{s}: {'SAME' if same else 'DIFFERENT'}  ({vals})")

    # 3. paper-style significance per window and scenario + robustness of the winner
    rows = []
    print(f"\nBest model per scenario and t-test vs best (alpha = {ALPHA}):")
    winners = {}
    for s in sorted(daily_all.scenario.unique()):
        for v in val_lengths:
            d = daily_all[(daily_all.scenario == s) & (daily_all.val_days == v)]
            if d.empty:
                continue
            means = d.groupby("model")["n_rmse"].mean().sort_values()
            best = means.index[0]
            winners[(s, v)] = best
            parts = []
            for m, val in means.items():
                if m == best:
                    flag = "best"
                else:
                    p = stats.ttest_ind(d[d.model == best]["n_rmse"], d[d.model == m]["n_rmse"]).pvalue
                    flag = "(+) worse" if p < ALPHA else "(-) n.s."
                rows.append({"scenario": s, "val_days": v, "model": m, "test_n_rmse": val, "vs_best": flag})
                parts.append(f"{MODEL_NAMES[m]} {val:.4f} {flag}")
            print(f"  S{s} | {v:>2}d: " + " | ".join(parts))
        ws = {winners[(s, v)] for v in val_lengths if (s, v) in winners}
        if len(ws) > 0:
            print(f"        -> winner {'ROBUST' if len(ws) == 1 else 'DEPENDS ON VALIDATION LENGTH'}"
                  f" ({', '.join(MODEL_NAMES[w] for w in ws)})")
    pd.DataFrame(rows).to_csv(out_dir / "significance_by_window.csv", index=False)

    # 4. ranking agreement between windows
    if len(val_lengths) >= 2:
        print("\nRanking agreement between validation windows (Spearman, test N-RMSE):")
        a, b = val_lengths[0], val_lengths[-1]
        for s in sorted(daily_all.scenario.unique()):
            ra = daily_all[(daily_all.scenario == s) & (daily_all.val_days == a)].groupby("model")["n_rmse"].mean()
            rb = daily_all[(daily_all.scenario == s) & (daily_all.val_days == b)].groupby("model")["n_rmse"].mean()
            common = ra.index.intersection(rb.index)
            if len(common) >= 3:
                print(f"  S{s}: {a}d vs {b}d rho = {stats.spearmanr(ra[common], rb[common])[0]:.2f}")
            elif len(common) == 2:
                same = (ra[common].idxmin() == rb[common].idxmin())
                print(f"  S{s}: {a}d vs {b}d same order: {same}")

    # 5. does validation predict test?
    print("\nValidation vs test N-RMSE (does a better validation score mean a better test score?):")
    print(res[["val_days", "model", "scenario", "validation_n_rmse", "test_n_rmse"]]
          .sort_values(["scenario", "model", "val_days"]).round(4).to_string(index=False))

    # 6. hot-period bias (the paper's XGBoost concern)
    if not preds_all.empty:
        bias = []
        for (v, m, s), g in preds_all.groupby(["val_days", "model", "scenario"]):
            hi = g["y_true"] >= g["y_true"].quantile(0.9)
            lo = g["y_true"] <= g["y_true"].quantile(0.1)
            bias.append({"val_days": v, "model": m, "scenario": s,
                         "bias_hottest10pct_C": (g.y_pred - g.y_true)[hi].mean(),
                         "bias_coolest10pct_C": (g.y_pred - g.y_true)[lo].mean()})
        bias = pd.DataFrame(bias)
        bias.to_csv(out_dir / "extreme_value_bias.csv", index=False)
        print("\nHot/cold-period bias (negative = under-predicts):")
        print(bias.round(3).to_string(index=False))

    print(f"\nResults saved to: {out_dir.resolve()}")


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    global DEVICE, COV_MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="prob1.csv")
    ap.add_argument("--models", nargs="+", default=["tide", "tsmixer", "xgboost"],
                    choices=["tide", "tsmixer", "xgboost"])
    ap.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--val-days", nargs="+", type=int, default=[7, 14],
                    help="Validation window lengths, each ending on 2023-04-29.")
    ap.add_argument("--trials", type=int, default=20, help="Optuna trials per window/model/scenario.")
    ap.add_argument("--cov-mode", choices=["future", "past"], default="future",
                    help="future = reference/paper behaviour; past = realistic forecasting.")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--test-end", default=TEST_END, help="Shorten the test period for quick checks.")
    ap.add_argument("--skip-final-test", action="store_true")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--no-paper-start", action="store_true")
    ap.add_argument("--force", action="store_true", help="Recompute final tests even if cached.")
    args = ap.parse_args()

    COV_MODE = args.cov_mode
    cuda_ok = torch is not None and torch.cuda.is_available()
    DEVICE = "cuda" if (args.device == "cuda" or (args.device == "auto" and cuda_ok)) else "cpu"
    if DEVICE == "cuda" and not cuda_ok:
        sys.exit("--device cuda requested but CUDA is not available.")
    print_hardware(args.models)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(find_file(args.data))
    val_lengths = sorted(set(args.val_days))
    first_val = validation_days_for(max(val_lengths))[0]
    y_std = float(df.loc[df.index < first_val, TARGET].std())
    print(f"\n[data] {len(df):,} samples, {df.index[0]} -> {df.index[-1]}")
    print(f"[norm] N-RMSE = RMSE / {y_std:.4f} degC (std of {TARGET} before {first_val.date()})")
    for v in val_lengths:
        vd = validation_days_for(v)
        print(f"[validation] {v:>2} days: {vd[0].date()} -> {vd[-1].date()}")
    print(f"[test] {TEST_START} -> {args.test_end} | covariates: {COV_MODE}")

    with open(out_dir / "experiment_config.json", "w") as f:
        json.dump({**vars(args), "y_std": y_std, "device": DEVICE,
                   "gpu": torch.cuda.get_device_name(0) if cuda_ok else "NONE"}, f, indent=2)

    results, daily_frames, pred_frames = [], [], []
    for v in val_lengths:
        val_days = validation_days_for(v)
        for scenario in args.scenarios:
            for model_name in args.models:
                t0 = time.perf_counter()
                params, val_score = run_optimization(
                    model_name, scenario, df, val_days, args.trials, out_dir,
                    max(1, args.cpu_threads), y_std, not args.no_prune, not args.no_paper_start)
                row = {"val_days": v, "model": model_name, "scenario": scenario,
                       "validation_n_rmse": val_score,
                       "optimization_hours": (time.perf_counter() - t0) / 3600,
                       "params": json.dumps(params, sort_keys=True)}

                if not args.skip_final_test:
                    h = params_hash(model_name, scenario, params, args.test_end)
                    dpath = out_dir / f"daily_{model_name}_s{scenario}_{h}.csv"
                    ppath = out_dir / f"preds_{model_name}_s{scenario}_{h}.csv"
                    if dpath.exists() and ppath.exists() and not args.force:
                        print(f"  -> final test cached ({dpath.name}); same parameters already tested")
                        daily, preds = pd.read_csv(dpath), pd.read_csv(ppath)
                    else:
                        print(f"\nFINAL TEST {MODEL_NAMES[model_name]} | S{scenario} | {v}-day validation")
                        daily, preds = evaluate_test(model_name, params, df, scenario,
                                                     max(1, args.cpu_threads), y_std, args.test_end)
                        daily.to_csv(dpath, index=False)
                        preds.to_csv(ppath, index=False)
                    if not daily.empty:
                        row.update({"test_n_rmse": daily["n_rmse"].mean(),
                                    "test_rmse_c": daily["rmse_c"].mean(),
                                    "test_mae_c": daily["mae_c"].mean(),
                                    "test_mape_pct": daily["mape_pct"].mean(),
                                    "test_days": len(daily), "test_file": dpath.name})
                        daily_frames.append(daily.assign(val_days=v, model=model_name, scenario=scenario))
                        pred_frames.append(preds.assign(val_days=v, model=model_name, scenario=scenario))
                        print(f"  TEST {MODEL_NAMES[model_name]} S{scenario} ({v}d): "
                              f"N-RMSE={row['test_n_rmse']:.4f}  MAE={row['test_mae_c']:.4f} degC")
                results.append(row)
                pd.DataFrame(results).to_csv(out_dir / "optimization_summary.csv", index=False)

    daily_all = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    preds_all = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    if not daily_all.empty:
        daily_all.to_csv(out_dir / "daily_all.csv", index=False)
    comparison_report(results, daily_all, preds_all, out_dir, val_lengths)


if __name__ == "__main__":
    main()
