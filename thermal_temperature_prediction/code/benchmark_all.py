"""
benchmark_all.py - every forecasting method, every scenario, tuned, with all plots and tables.

INPUT: a 15-minute CSV (first column = time), or a FOLDER of downloaded archives
(.tar/.tar.gz/.zip, nested allowed) holding .parquet/.csv files: wide per-node files
(e.g. M100 rack files 0.tar, 1.tar ...) or key=value folders (e.g. M100 monthly
plugin=.../metric=...). Archives are streamed (nothing unpacked), cached one by one,
series are averaged over nodes/devices per 15 minutes and written to
<out>/dataset_15min.csv. After downloading more archives just run it again.
--target is a name or part of a name (e.g. "ambient" -> ambient_avg).

Needs rsmix_final.py in the same folder. Uses the same data protocol as
"rsmix_final.py --protocol series": 15-minute CSV, forecast issued at every
midnight for the next 96 steps, validation = 14 complete days before the
test period, test = last --test_frac of complete days, scenarios
S1 = 7-day history + measured drivers, S2 = S1 + calendar, S3 = 1-day history + calendar.

Methods (everything used in the project)
  SeasonalNaive, RLinear, DLinear, PatchTST-lite, Fourier-only,
  PRS-only, RSMix, RSMix-uniform, RSMix-noPRS, RSMix-F, RSMix-H
  AR (ridge on lags + drivers), RF, XGBoost, LightGBM, ANN (MLP), TiDE, TSMixer
  AutoARIMA (statsforecast, hourly, automatic order search); SeasonalNaive has nothing to tune

Tuning of every trainable method, on the validation days only (test days never seen):
  stage 1  Optuna TPE, --trials settings (default 100); trial 0 = the default setting
  stage 2  fine sweep: each setting in turn over --sweep_points values (log-spaced for rates and
           penalties, all choices for categories), all others held at their best. The value moves only
           if the smoothed curve improves by more than --sweep_margin (1%). Gives error-vs-setting curves.
  outputs  tables/tuning_trials, sensitivity_curves, chosen_settings_explained (why each value),
           tuning_summary; figures fig12-14, fig19 (curves per model), fig20 (lr/wd/epochs/batch for all
           models), fig21 (default vs Optuna vs final)

Usage
  python benchmark_all.py <folder with tars | file.csv> --target ambient --out bench_m100
  python benchmark_all.py data.csv --target T_inlet --trials 200 --sweep_points 20
  python benchmark_all.py data.csv --target T_inlet --quick          (small smoke test)
Options: --models, --scenarios, --seeds, --tune all|external|none, --cov_mode future|past, --refit_days, --stride
The run is resumable: finished (scenario, method) results are cached in <out>/cache.
"""
import argparse, glob, json, math, os, pickle, sys, time, warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsmix_final as R

H = 96
PLANNED_LAG_COLS = ()        # planned mode (23 Nov): driver columns whose forecast-day values come from the previous day
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RSMIX_DEFAULT = ["SeasonalNaive", "RLinear", "DLinear", "PatchTST-lite", "Fourier-only", "PRS-only", "RSMix",
                 "RSMix-uniform", "RSMix-noPRS", "RSMix-F", "RSMix-H", "RSMix-CPL", "Fourier-learned"]
EXTERNAL = ["AR", "AutoARIMA", "RF", "XGBoost", "LightGBM", "ANN", "TiDE", "TSMixer"]
HYBRID = ["BRAID"]          # braid.py: cross-fitted XGBoost anchor + TiDE + TSMixer, regime-gated fusion
NEURAL_EXT = ("ANN", "TiDE", "TSMixer", "BRAID")
ALL_METHODS = RSMIX_DEFAULT + EXTERNAL + HYBRID
NO_TUNE = {"SeasonalNaive", "AutoARIMA"}
RSMIX_NET = {"PRS-only", "RSMix", "RSMix-uniform", "RSMix-noPRS", "RSMix-F", "RSMix-H", "RSMix-CPL"}
RSMIX_GRID = RSMIX_NET - {"RSMix-noPRS"}
FAMILY = {**{m: "ours" for m in RSMIX_DEFAULT if m.startswith(("RSMix", "PRS"))},
          "RSMix-H-tuned": "ours", "SeasonalNaive": "baseline", "RLinear": "baseline", "DLinear": "baseline",
          "PatchTST-lite": "neural", "Fourier-only": "statistical", "Fourier-learned": "ours",
          "AR": "statistical", "AutoARIMA": "statistical", "RF": "tree", "XGBoost": "tree", "LightGBM": "tree",
          "ANN": "neural", "TiDE": "neural", "TSMixer": "neural", "BRAID": "ours"}
COLORS = {"RSMix-H": "#E4572E", "RSMix-H-tuned": "#B2351A", "RSMix": "#F28E6B", "RSMix-uniform": "#F2A541",
          "RSMix-noPRS": "#F6C177", "PRS-only": "#1C7293", "RSMix-F": "#D9734E", "PatchTST-lite": "#8E6C8A",
          "Fourier-only": "#B8B8B8", "Fourier-learned": "#1BAF7A","LightGBM": "#6A8EC8", "SeasonalNaive": "#C9D6E3", "RLinear": "#9AA5B1",
          "DLinear": "#5B6B7C", "AR": "#7A5195", "AutoARIMA": "#BC5090", "RF": "#2F4B7C", "XGBoost": "#4C78A8",
          "ANN": "#58A55C", "TiDE": "#72B7B2", "TSMixer": "#3D8B6E", "BRAID": "#8B1E3F", "RSMix-CPL": "#C1121F"}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(A.out, "benchmark.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ============================================================================ archives -> dataset
ARCH_EXT = (".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".zip")
PART_EXT = (".crdownload", ".part", ".partial", ".tmp", ".download")
DEFAULT_KEEP = ["*total_power*", "*fan0_0*", "*cluster_cpu_util*", "*total_nodes_alloc*", "*weather*", "*vertiv*",
                "*cool*", "*chiller*", "*crac*", "*hvac*", "*room*", "*supply_air*", "*return_air*", "*outdoor*"]
TIME_COLS = ("timestamp", "time", "ts", "datetime", "date_time", "Time", "Timestamp", "date")


def _match(name, pats):
    import fnmatch
    n = name.lower()
    return any(fnmatch.fnmatch(n, p.lower()) or p.lower().strip("*") in n for p in pats)


def _robust(v):
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return -np.inf, np.inf
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1e-9
    return med - 10 * 1.4826 * mad, med + 10 * 1.4826 * mad


def _acc(store, name, t, v):
    """accumulate one entity series (already 15-min means) as sum / count per time step"""
    s = pd.DataFrame({"t": t, "v": v}).dropna()
    if not len(s):
        return
    g = s.groupby("t").v.agg(["sum", "count"])
    if name in store:
        store[name] = store[name].add(g, fill_value=0)
    else:
        store[name] = g


def _read_table(path, cols=None):
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(path).schema_arrow.names
        use = [c for c in (cols or names) if c in names]
        return pq.read_table(path, columns=use).to_pandas()
    return pd.read_csv(path, usecols=lambda c: cols is None or c in cols)


def _columns(path):
    if path.lower().endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema_arrow.names
    return list(pd.read_csv(path, nrows=0).columns)


def _process_member(path, inner, target, keep, store):
    """one data file: hive long format (plugin=/metric=, time,value,node) or wide per-entity file"""
    import re
    inner = inner.replace("\\", "/")
    kv = dict(re.findall(r"([A-Za-z_]+)=([^/]+)", inner))
    cols = _columns(path)
    tcol = next((c for c in TIME_COLS if c in cols), None)
    if tcol is None:
        return "skip"
    if "metric" in kv or "plugin" in kv:
        name = "_".join(v for k, v in kv.items() if k.lower() not in ("year_month", "year", "month", "day", "date"))
        if not (_match(name, [target]) or _match(name, keep)):
            return "long"
        vcol = next((c for c in ("value", "val", "Value") if c in cols), None)
        if vcol is None:
            return "long"
        dev = [c for c in cols if c.lower() in ("node", "device", "name", "unit", "host", "rack", "slot", "sensor")]
        d = _read_table(path, [tcol, vcol] + dev)
        d["_t"] = pd.to_datetime(d[tcol], utc=True, errors="coerce").dt.tz_convert(None).dt.floor("15min")
        d[vcol] = pd.to_numeric(d[vcol], errors="coerce")
        d = d.dropna(subset=["_t", vcol])
        lo, hi = _robust(d[vcol].to_numpy())
        d = d[(d[vcol] >= lo) & (d[vcol] <= hi)]
        per = d.groupby(["_t"] + dev)[vcol].mean().reset_index()
        g = per.groupby("_t")[vcol].agg(["sum", "count"])
        store[name] = store[name].add(g, fill_value=0) if name in store else g
        return "long"
    num = [c for c in cols if c != tcol]
    want = [c for c in num if _match(c, [target]) or _match(c, keep)]
    base = {c.rsplit("_", 1)[0] for c in want if c.lower().endswith("_avg")}
    want = [c for c in want if not (c.rsplit("_", 1)[-1].lower() in ("std", "min", "max") and c.rsplit("_", 1)[0] in base)]
    if not want:
        return "wide"
    d = _read_table(path, [tcol] + want)
    t = pd.to_datetime(d[tcol], utc=True, errors="coerce").dt.tz_convert(None).dt.floor("15min")
    for c in want:
        v = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        lo, hi = _robust(v)
        v = np.where((v >= lo) & (v <= hi), v, np.nan)
        s = pd.Series(v, index=t).groupby(level=0).mean()
        _acc(store, c, s.index, s.values)
    return "wide"


def _iter_archive(src, tmp):
    import shutil, tarfile, zipfile
    low = src.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(src) as zf:
            for zi in zf.infolist():
                n = zi.filename.lower()
                if n.endswith((".parquet", ".csv")) or n.endswith(ARCH_EXT):
                    p = os.path.join(tmp, f"m{abs(hash(zi.filename))}" + os.path.splitext(n)[1])
                    with zf.open(zi) as i, open(p, "wb") as o:
                        shutil.copyfileobj(i, o, 1 << 20)
                    if n.endswith(ARCH_EXT):
                        yield from _iter_archive(p, tmp)
                    else:
                        yield zi.filename, p
    else:
        if low.endswith(".tar"):
            size = os.path.getsize(src)
            with open(src, "rb") as fh:
                fh.seek(max(0, size - 1024))
                if fh.read(1024).strip(b"\0"):
                    raise EOFError("archive does not end like a complete tar (download incomplete?)")
        with open(src, "rb") as fh, tarfile.open(fileobj=fh, mode="r|*") as tf:
            for m in tf:
                n = m.name.lower()
                if not m.isfile() or not (n.endswith((".parquet", ".csv")) or n.endswith(ARCH_EXT)):
                    continue
                p = os.path.join(tmp, f"m{abs(hash(m.name))}" + (os.path.splitext(n)[1] if not n.endswith(".tar.gz") else ".tar.gz"))
                with open(p, "wb") as o:
                    shutil.copyfileobj(tf.extractfile(m), o, 1 << 20)
                if n.endswith(ARCH_EXT):
                    yield from _iter_archive(p, tmp)
                else:
                    yield m.name, p


def build_from_archives(folder):
    """reads every archive in the folder (cached per archive), aggregates each series over
    entities (nodes/devices) as a mean per 15 minutes, and writes <out>/dataset_15min.csv"""
    import tempfile, re
    cdir = os.path.join(A.out, "archive_cache")
    os.makedirs(cdir, exist_ok=True)
    keep = A.keep if A.keep else DEFAULT_KEEP
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*")))
             if f.lower().endswith(ARCH_EXT) and not f.lower().endswith(PART_EXT)]
    if A.archive_match:
        import fnmatch
        files = [f for f in files if any(fnmatch.fnmatch(os.path.basename(f), m) for m in A.archive_match)]
    if not files:
        sys.exit(f"no archives (.tar/.tar.gz/.zip) found in {folder}")
    log(f"archives: {len(files)} in {folder}; target pattern '{A.target}'; extra series {keep}")
    parts = []
    for f in files:
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(f)) + f"_{os.path.getsize(f)}"
        cp = os.path.join(cdir, key + ".pkl")
        if os.path.exists(cp):
            with open(cp, "rb") as fh:
                parts.append(pickle.load(fh))
            continue
        t0, store, kinds, n = time.time(), {}, set(), 0
        try:
            with tempfile.TemporaryDirectory(dir=cdir, prefix="_tmp_") as tmp:
                for inner, path in _iter_archive(f, tmp):
                    try:
                        kinds.add(_process_member(path, inner, A.target, keep, store))
                        n += 1
                    except Exception as e:
                        log(f"   !! {inner}: {str(e)[:100]}")
                    finally:
                        if os.path.exists(path):
                            os.remove(path)
        except Exception as e:
            log(f"   !! cannot read {os.path.basename(f)}: {e} - skipped (download again?)")
            continue
        kind = "wide" if "wide" in kinds else ("long" if "long" in kinds else "none")
        rec = dict(archive=os.path.basename(f), kind=kind, files=n, store=store)
        with open(cp, "wb") as fh:
            pickle.dump(rec, fh)
        parts.append(rec)
        log(f"   {os.path.basename(f)}: {kind} layout, {n} files, series {sorted(store)[:8]} ({time.time() - t0:.0f} s)")
    kinds = {}
    for p in parts:
        if p["store"]:
            kinds.setdefault(p["kind"], []).append(p)
    if not kinds:
        sys.exit("no matching series found in the archives (check --target / --keep)")

    def combine(group):
        allst = {}
        for p in group:
            for k, g in p["store"].items():
                allst[k] = allst[k].add(g, fill_value=0) if k in allst else g
        return allst

    def coverage(allst):
        tk = [k for k in allst if _match(k, [A.target])]
        return max((len(allst[k]) for k in tk), default=0), tk

    best_kind, best_cov, best_st, tkeys = None, -1, None, []
    for kd, group in kinds.items():
        st = combine(group)
        cov, tk = coverage(st)
        log(f"   layout '{kd}': {len(group)} archive(s), target steps {cov}, series {sorted(st)}")
        if cov > best_cov:
            best_kind, best_cov, best_st, tkeys = kd, cov, st, tk
    if len(kinds) > 1:
        log(f"   using the '{best_kind}' archives (longest target coverage); others ignored for the dataset")
    if not tkeys:
        sys.exit(f"target pattern '{A.target}' not found; series available: {sorted(best_st)}")
    tkey = sorted(tkeys, key=lambda k: (not k.lower().endswith("avg"), -len(best_st[k])))[0]
    df = pd.DataFrame({k: g["sum"] / g["count"].replace(0, np.nan) for k, g in best_st.items()})
    df["n_nodes"] = best_st[tkey]["count"]
    df = df[[c for c in df.columns if c != tkey] + [tkey]].sort_index()
    df = df[df["n_nodes"] >= max(1, 0.5 * df["n_nodes"].median())]
    df.index.name = "timestamp"
    out = os.path.join(A.out, "dataset_15min.csv")
    df.to_csv(out, float_format="%.5f")
    log(f"dataset -> {out}: {len(df)} rows, {df.index.min()} -> {df.index.max()}, target '{tkey}', "
        f"drivers {[c for c in df.columns if c not in (tkey, 'n_nodes')]}")
    return out, tkey


def resolve_target(path, target):
    cols = list(pd.read_csv(path, nrows=0).columns)[1:]
    if target in cols:
        return target
    hits = [c for c in cols if target.lower() in c.lower()]
    if not hits:
        sys.exit(f"--target '{target}' not found in {path}; columns: {cols}")
    return sorted(hits, key=lambda c: (not c.lower().endswith("avg"), len(c)))[0]


# ============================================================================ data
class Data:
    def __init__(self, a):
        ns = argparse.Namespace(file=a.file, target=a.target, drop=a.drop, test_frac=a.test_frac, val_days=a.val_days)
        out, drivers, val_days, test_days, at = R.load_series(ns, log)
        info = R.SERIES_INFO
        self.df, self.drivers, self.val_days, self.test_days, self.at = out, drivers, val_days, test_days, at
        self.mu, self.sd, self.valid = info["mu"], info["sd"], info["valid"]
        self.y = out["T_HC"].to_numpy(np.float32)
        self.cal = ["DoW_sin", "DoW_cos", "WoH", "QoD_sin", "QoD_cos"]
        self.val_idx = np.array([at(d) for d in val_days])
        self.test_idx = np.array([at(d) for d in test_days])
        self.first_val = int(self.val_idx[0])
        self.first_test = int(self.test_idx[0])
        global PLANNED_LAG_COLS              # set here so that spawned workers (which build their own Data) get it too
        PLANNED_LAG_COLS = ()
        if getattr(a, "cov_mode", "future") == "planned":
            PLANNED_LAG_COLS = tuple(drivers.index(c) for c in a.planned_lag if c in drivers)
            if not PLANNED_LAG_COLS:
                sys.exit(f"planned mode: none of {a.planned_lag} among the drivers {drivers}")
            bad = [m for m in a.models if m in RSMIX_NET or m.startswith(("RSMix", "PRS"))]
            if bad:
                sys.exit(f"planned mode supports external models only, not {bad}")
        raw = pd.read_csv(a.file)
        tcol = raw.columns[0]
        raw[tcol] = pd.to_datetime(raw[tcol], errors="coerce", utc=True).dt.tz_convert(None)
        self.raw = raw.dropna(subset=[tcol]).set_index(tcol).sort_index()

    def scenario(self, sc):
        L, ext = R.KULA_SCEN[sc]
        cols = self.drivers + (self.cal if ext else [])
        C = self.df[cols].to_numpy(np.float32)
        C = ((C - C[:self.first_val].mean(0)) / (C[:self.first_val].std(0) + 1e-8)).astype(np.float32)
        return L, ext, C, (len(self.cal) if ext else 0)

    def train_starts(self, end, L, stride=1):
        lo = max(L, H if A.cov_mode in ("past", "planned") else 0)
        r = np.arange(lo, end - H + 1)
        r = r[self.valid[r]]
        return r[::stride]


# ============================================================================ tabular features
def tab_features(y, C, nk, S, L, lag):
    """features for AR / RF / XGBoost / ANN: level-relative hourly target history,
    last 8 steps, past 24 h and forecast-day drivers (hourly means), calendar at issue time."""
    S = np.asarray(S)
    n = len(S)
    hist = y[S[:, None] + np.arange(-L, 0)]
    level = hist[:, -96:].mean(1)
    rel = hist - level[:, None]
    parts = [rel.reshape(n, L // 4, 4).mean(2), rel[:, -8:], level[:, None]]
    D = C.shape[1] - nk
    if D:
        meas = C[:, :D]
        past = meas[S[:, None] + np.arange(-96, 0)].reshape(n, 24, 4, D).mean(2).reshape(n, -1)
        fut = meas[S[:, None] + np.arange(H) - lag]
        if PLANNED_LAG_COLS:             # planned mode (23 Nov): e.g. power from the previous day, inlet as planned
            fut = fut.copy()
            pl = list(PLANNED_LAG_COLS)
            fut[:, :, pl] = meas[S[:, None] + np.arange(H) - H][:, :, pl]
        fut = fut.reshape(n, 24, 4, D).mean(2).reshape(n, -1)
        parts += [past, fut]
    if nk:
        parts.append(C[S, -nk:])
    X = np.concatenate(parts, 1).astype(np.float32)
    Y = (y[S[:, None] + np.arange(H)] - level[:, None]).astype(np.float32)
    return X, Y, level.astype(np.float32)


# ============================================================================ neural nets
class RevIN(nn.Module):
    def forward(self, x):
        self.mu = x.mean(1, keepdim=True)
        self.sd = x.std(1, keepdim=True) + 1e-5
        return (x - self.mu) / self.sd

    def back(self, y):
        return y * self.sd + self.mu


def act_fn(name):
    return {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[name]()


class MLPNet(nn.Module):
    def __init__(self, n_in, hp):
        super().__init__()
        layers, d = [], n_in
        for _ in range(hp["layers"]):
            layers += [nn.Linear(d, hp["width"]), act_fn(hp["act"]), nn.Dropout(hp["dropout"])]
            d = hp["width"]
        self.net = nn.Sequential(*layers, nn.Linear(d, H))

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, i, h, o, drop, ln=True):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o), nn.Dropout(drop))
        self.s = nn.Linear(i, o)
        self.n = nn.LayerNorm(o) if ln else nn.Identity()

    def forward(self, x):
        return self.n(self.f(x) + self.s(x))


class TiDE(nn.Module):
    """TiDE (Das et al., 2023): covariate projection, dense residual encoder/decoder,
    temporal decoder per step, global linear skip; RevIN on the target."""
    def __init__(self, L, Cdim, hp):
        super().__init__()
        r, hid, p, drop = hp["proj"], hp["hidden"], hp["dec_out"], hp["dropout"]
        self.L, self.p = L, p
        self.rev = RevIN()
        self.proj = ResBlock(Cdim, hid, r, drop) if Cdim else None
        n_in = L + ((L + H) * r if Cdim else 0)
        enc = [ResBlock(n_in, hid, hid, drop)] + [ResBlock(hid, hid, hid, drop) for _ in range(hp["enc_layers"] - 1)]
        dec = [ResBlock(hid, hid, hid, drop) for _ in range(hp["dec_layers"] - 1)] + [ResBlock(hid, hid, H * p, drop)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        # 19 Nov FIX: no LayerNorm on this 1-wide output. LayerNorm over a single value always returns
        # its bias, which made the output constant: encoder, decoder and covariates got zero gradient and
        # "TiDE" was only the linear skip. (Official TiDE / darts: layer norm is optional, off by default.)
        self.temporal = ResBlock(p + (r if Cdim else 0), hp["temporal"], 1, drop, ln=False)
        self.skip = nn.Linear(L, H)

    def forward(self, yh, xp, xf):
        z = self.rev(yh.unsqueeze(-1)).squeeze(-1)
        if self.proj is not None:
            pp, pf = self.proj(xp), self.proj(xf)
            e = torch.cat([z, pp.flatten(1), pf.flatten(1)], 1)
        else:
            e = z
        d = self.dec(self.enc(e)).view(-1, H, self.p)
        if self.proj is not None:
            d = torch.cat([d, pf], -1)
        out = self.temporal(d).squeeze(-1) + self.skip(z)
        return self.rev.back(out.unsqueeze(-1)).squeeze(-1)


class MixBlock(nn.Module):
    def __init__(self, T, F, ff, drop):
        super().__init__()
        self.tn, self.fn = nn.LayerNorm(F), nn.LayerNorm(F)
        self.time = nn.Sequential(nn.Linear(T, T), nn.ReLU(), nn.Dropout(drop))
        self.feat = nn.Sequential(nn.Linear(F, ff), nn.ReLU(), nn.Dropout(drop), nn.Linear(ff, F), nn.Dropout(drop))

    def forward(self, x):
        x = x + self.time(self.tn(x).transpose(1, 2)).transpose(1, 2)
        return x + self.feat(self.fn(x))


class TSMixer(nn.Module):
    """TSMixer with auxiliary information (Chen et al., 2023): time/feature mixing on the
    history, temporal projection L->H, then mixing together with future covariates."""
    def __init__(self, L, Cdim, hp):
        super().__init__()
        F = 1 + Cdim
        self.rev = RevIN()
        self.hist = nn.Sequential(*[MixBlock(L, F, hp["ff"], hp["dropout"]) for _ in range(hp["blocks"])])
        self.tproj = nn.Linear(L, H)
        F2 = F + Cdim
        self.fut = nn.Sequential(*[MixBlock(H, F2, hp["ff"], hp["dropout"]) for _ in range(max(1, hp["blocks"] // 2))])
        self.out = nn.Linear(F2, 1)

    def forward(self, yh, xp, xf):
        z = self.rev(yh.unsqueeze(-1))
        h = self.hist(torch.cat([z, xp], -1))
        h = self.tproj(h.transpose(1, 2)).transpose(1, 2)
        h = self.fut(torch.cat([h, xf], -1))
        return self.rev.back(self.out(h)).squeeze(-1)


def windows(y, C, nk, S, L, lag):
    """tensors for sequence models: history, past covariates, forecast-day covariates, target"""
    S = torch.as_tensor(np.asarray(S), device=y.device)
    pi, fi = torch.arange(-L, 0, device=y.device), torch.arange(H, device=y.device)
    yh, xp = y[S[:, None] + pi], C[S[:, None] + pi]
    D = C.shape[1] - nk
    xf = C[S[:, None] + fi - lag]
    if nk and lag:
        xf = torch.cat([xf[..., :D], C[S[:, None] + fi][..., D:]], -1)
    if PLANNED_LAG_COLS:                 # planned mode (23 Nov): these driver columns come from the previous day
        pl = list(PLANNED_LAG_COLS)
        xf = xf.clone()
        xf[..., pl] = C[S[:, None] + fi - H][..., pl]
    return yh, xp, xf, y[S[:, None] + fi]


class NeuralModel:
    """trains MLP / TiDE / TSMixer with AdamW, early stopping on the last 10% of the
    training windows (chronological); warm-start refits during the test period."""
    def __init__(self, kind, hp, L, C, nk, seed):
        self.kind, self.hp, self.L, self.nk, self.seed = kind, hp, L, nk, seed
        self.Cdim = C.shape[1]
        self.net, self.xs = None, None

    def _batches(self, y, C, S, lag, train):
        if self.kind == "ANN":
            X, Y, lev = tab_features(y, C, self.nk, S, self.L, lag)
            if train and self.xs is None:
                self.xs = (X.mean(0), X.std(0) + 1e-6)
            X = (X - self.xs[0]) / self.xs[1]
            return (torch.tensor(X, device=DEV),), torch.tensor(Y, device=DEV), lev
        yt, Ct = torch.tensor(y, device=DEV), torch.tensor(C, device=DEV)
        yh, xp, xf, yf = windows(yt, Ct, self.nk, S, self.L, lag)
        return (yh, xp, xf), yf, None

    def _build(self, n_in):
        torch.manual_seed(self.seed)
        if self.kind == "ANN":
            return MLPNet(n_in, self.hp).to(DEV)
        if self.kind == "TiDE":
            return TiDE(self.L, self.Cdim, self.hp).to(DEV)
        return TSMixer(self.L, self.Cdim, self.hp).to(DEV)

    def fit(self, y, C, S, lag, epochs=None, warm=False):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        S = np.asarray(S)
        n_es = max(1, int(0.1 * len(S)))
        tr, es = S[:-n_es], S[-n_es:]
        Xtr, Ytr, _ = self._batches(y, C, tr, lag, train=not warm)
        Xes, Yes, _ = self._batches(y, C, es, lag, train=False)
        if self.net is None or not warm:
            self.net = self._build(Xtr[0].shape[1] if self.kind == "ANN" else None)
        lr = self.hp["lr"] * (0.3 if warm else 1.0)
        opt = R.make_adamw(self.net.parameters(), lr, self.hp["wd"])
        bs, best, bad, state = self.hp["batch"], float("inf"), 0, None
        n_ep = epochs if epochs is not None else self.hp["epochs"]
        net = self.net
        # same step as before (MSE -> backward -> clip 1.0 -> AdamW), replayed as a CUDA graph
        step = R.GraphStep(net.parameters(), opt,
                           lambda b: ((net(*[x[b] for x in Xtr]) - Ytr[b]) ** 2).mean(), bs, DEV)
        for ep in range(n_ep):
            self.net.train()
            perm = torch.randperm(len(Ytr), device=DEV)
            for i in range(0, len(perm), bs):
                step(perm[i:i + bs])
            self.net.eval()
            with torch.no_grad():
                # early-stopping loss in chunks (18 Nov): same value, but the whole set in one pass
                # needed ~7 GB for the big TiDE/TSMixer settings and ran out of GPU memory
                se = 0.0
                for i in range(0, len(Yes), 1024):
                    se += float(((self.net(*[x[i:i + 1024] for x in Xes]) - Yes[i:i + 1024]) ** 2).sum())
                v = se / Yes.numel()
            if v < best - 1e-6:
                best, bad, state = v, 0, {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.hp.get("patience", 5):
                    break
        if state is not None:
            self.net.load_state_dict(state)
        self.epochs_used = ep + 1
        return self

    def predict(self, y, C, S, lag):
        X, _, lev = self._batches(y, C, np.asarray(S), lag, train=False)
        self.net.eval()
        with torch.no_grad():
            p = np.concatenate([self.net(*[x[i:i + 1024] for x in X]).cpu().numpy() for i in range(0, len(X[0]), 1024)])
        return p + lev[:, None] if self.kind == "ANN" else p

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())


class _Ridge:
    """multi-output ridge regression (closed form, numpy only)"""
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, Y):
        xm, ym = X.mean(0), Y.mean(0)
        Xc = X - xm
        A_ = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A_, Xc.T @ (Y - ym)).T
        self.intercept_ = ym - xm @ self.coef_.T
        return self

    def predict(self, X):
        return X @ self.coef_.T + self.intercept_


class _MultiLGBM:
    def __init__(self, **kw):
        self.kw = kw

    def fit(self, X, Y):
        import lightgbm as lgb
        self.estimators_ = [lgb.LGBMRegressor(**self.kw).fit(X, Y[:, j]) for j in range(Y.shape[1])]
        return self

    def predict(self, X):
        return np.stack([e.predict(X) for e in self.estimators_], 1)


NJOBS = int(os.environ.get("BENCH_NJOBS", "-1"))   # 21 Nov: side runs cap tree threads (XGBoost on CPU ignores OMP limits)


class TabModel:
    def __init__(self, kind, hp, L, nk, seed):
        self.kind, self.hp, self.L, self.nk, self.seed = kind, hp, L, nk, seed

    def fit(self, y, C, S, lag, **k):
        X, Y, _ = tab_features(y, C, self.nk, S, self.L, lag)
        hp = self.hp
        if self.kind == "AR":
            self.xs = (X.mean(0), X.std(0) + 1e-6)
            self.m = _Ridge(alpha=hp["alpha"]).fit(((X - self.xs[0]) / self.xs[1]).astype(np.float64), Y.astype(np.float64))
        elif self.kind == "RF":
            from sklearn.ensemble import RandomForestRegressor
            self.m = RandomForestRegressor(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"],
                                           min_samples_leaf=hp["min_samples_leaf"], max_features=hp["max_features"],
                                           max_samples=hp["max_samples"], n_jobs=NJOBS, random_state=self.seed).fit(X, Y)
        elif self.kind == "LightGBM":
            Yh = Y.reshape(len(Y), 24, 4).mean(2)
            self.m = _MultiLGBM(
                n_estimators=hp["n_estimators"], num_leaves=hp["num_leaves"], learning_rate=hp["learning_rate"],
                subsample=hp["subsample"], subsample_freq=1, colsample_bytree=hp["colsample_bytree"],
                min_child_samples=hp["min_child_samples"], reg_lambda=hp["reg_lambda"], random_state=self.seed,
                n_jobs=NJOBS, verbose=-1).fit(X, Yh)
        else:
            import xgboost as xgb
            n_es = max(1, int(0.1 * len(X)))
            kw = dict(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], learning_rate=hp["learning_rate"],
                      subsample=hp["subsample"], colsample_bytree=hp["colsample_bytree"],
                      min_child_weight=hp["min_child_weight"], reg_lambda=hp["reg_lambda"], tree_method="hist",
                      multi_strategy="multi_output_tree", random_state=self.seed, early_stopping_rounds=30,
                      device="cuda" if DEV.type == "cuda" else "cpu", n_jobs=NJOBS)
            Yh = Y.reshape(len(Y), 24, 4).mean(2)
            self.m = xgb.XGBRegressor(**kw).fit(X[:-n_es], Yh[:-n_es], eval_set=[(X[-n_es:], Yh[-n_es:])], verbose=False)
        return self

    def predict(self, y, C, S, lag):
        X, _, lev = tab_features(y, C, self.nk, S, self.L, lag)
        if self.kind == "AR":
            X = (X - self.xs[0]) / self.xs[1]
        p = self.m.predict(X)
        if self.kind in ("LightGBM", "XGBoost"):
            xs = np.arange(H) / 4.0 - 0.375
            p = np.stack([np.interp(xs, np.arange(24), r) for r in p])
        return p + lev[:, None]

    def n_params(self):
        if self.kind == "AR":
            return int(self.m.coef_.size + self.m.intercept_.size)
        if self.kind == "RF":
            return int(sum(e.tree_.node_count for e in self.m.estimators_))
        if self.kind == "LightGBM":
            return int(sum(e.booster_.num_trees() * e.num_leaves for e in self.m.estimators_))
        try:
            return int(sum(len(t) for t in self.m.get_booster().get_dump()))
        except Exception:
            return -1


def make_model(kind, hp, L, C, nk, seed):
    if kind == "BRAID":
        import braid
        return braid.BraidModel(sys.modules[__name__], hp, L, C, nk, seed)
    if kind in ("ANN", "TiDE", "TSMixer"):
        return NeuralModel(kind, hp, L, C, nk, seed)
    return TabModel(kind, hp, L, nk, seed)


# ============================================================================ search spaces
RANGE_REASON = {
    "lr": "Adam/AdamW step size from far too slow (1e-5) to unstable (1e-1)",
    "wd": "weight decay from almost none to very strong regularisation",
    "batch": "small batches = noisy but regularising updates, large = smooth and fast",
    "epochs": "maximum passes over the data (early stopping usually ends training sooner)",
    "dropout": "share of neurons switched off while training (regularisation)",
    "layers": "network depth", "width": "neurons per layer", "act": "activation function",
    "hid": "neurons per layer of the RSMix hyper-network / router", "depth": "layers of the RSMix hyper-network",
    "n_grid": "number of relaxation time constants in the physics (Bernstein) expert",
    "guard": "strength of the soft physics guard in RSMix-H (4 tanh(x/4) style clamp)",
    "ft_lr_mult": "learning rate of the daily warm-start update relative to the main learning rate",
    "ft_epochs": "passes of the daily warm-start update", "ft_frac": "share of history used in each daily update",
    "alpha": "ridge penalty: from almost plain least squares to heavy shrinkage",
    "n_estimators": "number of trees", "max_depth": "maximum tree depth", "min_samples_leaf": "minimum samples per leaf",
    "max_features": "share of inputs tried per split", "max_samples": "share of rows per tree",
    "num_leaves": "leaves per tree (LightGBM complexity)", "learning_rate": "boosting shrinkage per tree",
    "subsample": "share of rows per tree", "colsample_bytree": "share of inputs per tree",
    "min_child_samples": "minimum samples per leaf", "min_child_weight": "minimum weight per leaf",
    "reg_lambda": "L2 penalty on leaf values", "hidden": "TiDE hidden size", "enc_layers": "TiDE encoder layers",
    "dec_layers": "TiDE decoder layers", "dec_out": "TiDE decoder output size per step", "proj": "TiDE driver projection size",
    "temporal": "TiDE temporal decoder size", "blocks": "TSMixer mixing blocks", "ff": "TSMixer feed-forward size",
    "K": "Fourier: number of daily harmonics (1 = smooth daily wave, 24 = fine detail within the day)",
    "Kw": "Fourier: number of weekly harmonics (0 = no weekly cycle; used only with a 7-day history)",
    "ridge": "Fourier: ridge penalty on the harmonic fit (small = follow the history closely)",
}


def specs(kind):
    """search space: name -> ("float"|"int", lo, hi, log) or ("cat", [choices])"""
    if kind == "AR":
        return {"alpha": ("float", 1e-4, 1e4, True)}
    if kind == "RF":
        return {"n_estimators": ("int", 50, 800, True), "max_depth": ("cat", [4, 6, 8, 12, 16, 24, 32, None]),
                "min_samples_leaf": ("int", 1, 50, True), "max_features": ("float", 0.05, 1.0, False),
                "max_samples": ("float", 0.2, 1.0, False)}
    if kind == "LightGBM":
        return {"n_estimators": ("int", 50, 2000, True), "num_leaves": ("int", 4, 256, True),
                "learning_rate": ("float", 0.005, 0.3, True), "subsample": ("float", 0.4, 1.0, False),
                "colsample_bytree": ("float", 0.2, 1.0, False), "min_child_samples": ("int", 2, 200, True),
                "reg_lambda": ("float", 1e-4, 100, True)}
    if kind == "XGBoost":
        # 19 Nov: max_depth 2-8 (was 2-12) = at most 256 leaves, the same cap as LightGBM's num_leaves.
        # One 24-output tree keeps a histogram per node for all 24 targets, so memory doubles per level;
        # depth 9-12 needed more than the 16 GB GPU, spilled into RAM and stalled (S1 M100 trial 18)
        return {"n_estimators": ("int", 100, 2000, True), "max_depth": ("int", 2, 8, False),
                "learning_rate": ("float", 0.005, 0.3, True), "subsample": ("float", 0.4, 1.0, False),
                "colsample_bytree": ("float", 0.2, 1.0, False), "min_child_weight": ("float", 0.5, 100, True),
                "reg_lambda": ("float", 1e-4, 100, True)}
    if kind == "BRAID":
        # the tree anchor keeps the XGBoost defaults (shared by all trials, so the costly
        # cross-fitting is done once per scenario); the search is over the neural fusion part
        return {"lr": ("float", 1e-5, 1e-2, True), "wd": ("float", 1e-7, 1e-1, True),
                "batch": ("cat", [64, 128, 256, 512]), "epochs": ("int", 5, 12 if A.quick else 100, False),
                "dropout": ("float", 0.0, 0.5, False), "regime_dim": ("cat", [4, 8, 16]),
                "hidden": ("cat", [64, 128, 256]), "enc_layers": ("int", 1, 3, False), "dec_layers": ("int", 1, 3, False),
                "dec_out": ("cat", [4, 8, 16]), "proj": ("cat", [2, 4, 8]), "temporal": ("cat", [16, 32, 64]),
                "blocks": ("int", 1, 4, False), "ff": ("cat", [32, 64, 128])}
    if kind in ("ANN", "TiDE", "TSMixer"):
        sp = {"lr": ("float", 1e-5, 1e-1, True), "wd": ("float", 1e-7, 1e-1, True),
              "batch": ("cat", [32, 64, 128, 256, 512, 1024]), "epochs": ("int", 5, 12 if A.quick else 150, False),
              "dropout": ("float", 0.0, 0.5, False)}
        if kind == "ANN":
            sp.update(layers=("int", 1, 6, False), width=("cat", [16, 32, 64, 128, 256, 512, 1024]),
                      act=("cat", ["relu", "gelu", "tanh"]))
        elif kind == "TiDE":
            sp.update(hidden=("cat", [32, 64, 128, 256, 512, 1024]), enc_layers=("int", 1, 4, False),
                      dec_layers=("int", 1, 4, False), dec_out=("cat", [4, 8, 16, 32, 64]), proj=("cat", [2, 4, 8, 16]),
                      temporal=("cat", [8, 16, 32, 64, 128, 256]))
        else:
            sp.update(blocks=("int", 1, 8, False), ff=("cat", [16, 32, 64, 128, 256, 512]))
        return sp
    if kind == "Fourier-only":
        # 18 Nov: harmonic regression - number of daily / weekly harmonics and the ridge penalty
        return {"K": ("int", 1, 24, False), "Kw": ("int", 0, 6, False), "ridge": ("float", 1e-4, 10.0, True)}
    if kind in RSMIX_DEFAULT and kind not in NO_TUNE:
        E = A.rsmix_epochs
        sp = {"lr": ("float", 1e-5, 1e-1, True), "wd": ("float", 1e-7, 1e-1, True),
              "batch": ("cat", [32, 64, 128, 256, 512]), "epochs": ("int", max(2, E // 5), max(2 * E, 6), False),
              "ft_lr_mult": ("float", 0.01, 1.0, True), "ft_epochs": ("int", 1, 5, False),
              "ft_frac": ("float", 0.05, 1.0, False)}
        if kind in RSMIX_NET:
            sp.update(hid=("cat", [8, 16, 32, 64, 128, 256, 512]), depth=("int", 1, 5, False), act=("cat", ["gelu", "tanh"]))
        if kind in RSMIX_GRID:
            sp["n_grid"] = ("cat", [4, 6, 8, 12, 16, 24, 32])
        if kind in ("RSMix-H", "RSMix-CPL"):
            sp["guard"] = ("float", 0.5, 16.0, True)
        if kind == "Fourier-learned":
            sp["K"] = ("int", 1, 24, False)          # daily harmonics kept by the learned low-pass filter
        return sp
    raise ValueError(kind)


FIXED = {"ANN": dict(patience=5), "TiDE": dict(patience=5), "TSMixer": dict(patience=5), "BRAID": dict(patience=5)}

DEFAULTS = {
    "AR": dict(alpha=1.0),
    "Fourier-only": dict(K=4, Kw=2, ridge=1e-2),
    "RF": dict(n_estimators=300, max_depth=16, min_samples_leaf=5, max_features=0.5, max_samples=0.7),
    "LightGBM": dict(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
                     min_child_samples=20, reg_lambda=1.0),
    "XGBoost": dict(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7,
                    min_child_weight=5, reg_lambda=1.0),
    "ANN": dict(lr=1e-3, wd=1e-4, batch=256, epochs=40, dropout=0.1, layers=2, width=256, act="relu"),
    "TiDE": dict(lr=1e-3, wd=1e-4, batch=256, epochs=40, dropout=0.1, hidden=256, enc_layers=2,
                 dec_layers=2, dec_out=8, proj=4, temporal=64),
    "TSMixer": dict(lr=1e-3, wd=1e-4, batch=256, epochs=40, dropout=0.1, blocks=2, ff=64),
    "BRAID": dict(lr=5e-4, wd=1e-4, batch=256, epochs=40, dropout=0.1, regime_dim=8, hidden=128, enc_layers=2,
                  dec_layers=2, dec_out=8, proj=4, temporal=32, blocks=2, ff=64),
}


def default_hp(kind):
    if kind in DEFAULTS:
        d = dict(DEFAULTS[kind])
        if A.quick and "epochs" in d:
            d["epochs"] = 8
        return d
    d = dict(lr=1e-3, wd=1e-4, batch=128, epochs=A.rsmix_epochs, ft_lr_mult=0.3, ft_epochs=1, ft_frac=0.25)
    if kind in RSMIX_NET:
        d.update(hid=32, depth=1, act="tanh" if kind in ("RSMix-H", "RSMix-CPL") else "gelu")
    if kind in RSMIX_GRID:
        d["n_grid"] = 12
    if kind in ("RSMix-H", "RSMix-CPL"):
        d["guard"] = 4.0
    if kind == "Fourier-learned":
        d["K"] = 3
    return {k: v for k, v in d.items() if k in specs(kind)}


def space(kind, t, L=None):
    hp = {}
    for k, sp in specs(kind).items():
        if sp[0] == "float":
            hp[k] = t.suggest_float(k, sp[1], sp[2], log=sp[3])
        elif sp[0] == "int":
            hp[k] = t.suggest_int(k, sp[1], sp[2], log=sp[3])
        else:
            hp[k] = t.suggest_categorical(k, sp[1])
    return dict(hp, **FIXED.get(kind, {}))


def fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def sweep_grid(sp, n, extra=()):
    if sp[0] == "cat":
        return list(sp[1])
    lo, hi, lg = sp[1], sp[2], sp[3]
    g = np.geomspace(lo, hi, n) if lg else np.linspace(lo, hi, n)
    g = list(g) + [v for v in extra if v is not None and lo <= v <= hi]
    if sp[0] == "int":
        g = [int(round(v)) for v in g]
    else:
        g = [float(v) for v in g]
    return sorted(set(g))


# ============================================================================ evaluation helpers
def score_days(pred, y, starts):
    truth = y[np.asarray(starts)[:, None] + np.arange(H)]
    return pred - truth


def rsmix_opts(D, nk, extra=None):
    o = dict(cov_mode=A.cov_mode, retrain="daily", epochs=A.rsmix_epochs, patience=8, ft_epochs=1, ft_frac=0.25,
             n_known=nk, valid=D.valid, hp={})
    o.update(extra or {})
    return o


def run_rsmix(D, sc, name, seed, hp=None):
    L, ext, C, nk = D.scenario(sc)
    pack = (D.y, C, {"val": list(D.val_idx), "test": list(D.test_idx)}, L, H, str(DEV))
    base = name.replace("-tuned", "")
    t0 = time.time()
    r = R.run_kula_job((base, seed, sc, pack, rsmix_opts(D, nk, dict(hp=hp or {}))))
    return dict(err=r["err"], val=r["val_rmse"], params=r.get("params", 0), fit_s=time.time() - t0,
                router=r.get("router"), router_names=r.get("router_names"))


def val_score_rsmix(D, sc, hp, seed=0, kind="RSMix-H"):
    L, ext, C, nk = D.scenario(sc)
    pack = (D.y, C, {"val": list(D.val_idx), "test": list(D.test_idx)}, L, H, str(DEV))
    es = [D.at(d) for d in pd.date_range(D.val_days[0] - pd.Timedelta(days=7), D.val_days[0] - pd.Timedelta(days=1))]
    r = R.run_kula_job((kind, seed, sc, pack, rsmix_opts(D, nk, dict(hp=hp, val_only=True, val_walk=True, es_starts=es))))
    return r["val_rmse"]


FATAL_GPU = ("Offset increment outside graph capture", "CUDA graph capture failed", "CUDA error",
             "illegal memory access", "CUBLAS_STATUS", "cudaErrorLaunchFailure")


def val_score(D, sc, kind, hp):
    import gc
    try:
        v = val_score_rsmix(D, sc, hp, kind=kind) if kind in RSMIX_DEFAULT else val_score_external(D, sc, kind, hp)
        v = float(v)
    except R.GraphCaptureError:
        raise
    except Exception as e:
        if any(s in str(e) for s in FATAL_GPU):
            # the GPU state of this process is broken: every later trial would fail too, and
            # scoring them as infinite would quietly leave the method untuned. Stop the job.
            raise RuntimeError(f"GPU error, job stopped (it reruns cleanly on the next start): {str(e)[:200]}") from e
        log(f"      {kind} setting failed ({str(e)[:100]}) -> scored as infinite")
        v = float("inf")
    finally:
        gc.collect()                    # free this trial's CUDA graphs (see rsmix_final.run_kula_job)
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    return v if np.isfinite(v) else float("inf")


def val_score_external(D, sc, kind, hp, seed=0):
    L, ext, C, nk = D.scenario(sc)
    lag = H if A.cov_mode == "past" else 0
    stride = A.stride if kind in ("RF", "XGBoost", "LightGBM", "AR") else max(1, A.stride // 2)
    S = D.train_starts(D.first_val, L, stride)
    m = make_model(kind, hp, L, C, nk, seed).fit(D.y, C, S, lag)
    e = score_days(m.predict(D.y, C, D.val_idx, lag), D.y, D.val_idx)
    return float(np.sqrt((e ** 2).mean(1)).mean())


def run_external(D, sc, kind, hp, seed):
    """fit on everything before the first test day, predict each test day; refit every
    --refit_days with all data up to that day (trees/AR from scratch, neural nets warm-started)."""
    L, ext, C, nk = D.scenario(sc)
    lag = H if A.cov_mode == "past" else 0
    stride = A.stride if kind in ("RF", "XGBoost", "LightGBM", "AR") else max(1, A.stride // 2)
    t0 = time.time()
    m = make_model(kind, hp, L, C, nk, seed).fit(D.y, C, D.train_starts(D.first_test, L, stride), lag)
    fit_s, preds, pred_s, n_refit = time.time() - t0, [], 0.0, 0
    for k, s in enumerate(D.test_idx):
        if k and k % A.refit_days == 0:
            t1 = time.time()
            S = D.train_starts(int(s), L, stride)
            if kind in NEURAL_EXT:
                m.fit(D.y, C, S[-min(len(S), 20000):], lag, epochs=3, warm=True)
            else:
                m.fit(D.y, C, S, lag)
            fit_s += time.time() - t1
            n_refit += 1
        t1 = time.time()
        preds.append(m.predict(D.y, C, [int(s)], lag)[0])
        pred_s += time.time() - t1
    err = score_days(np.array(preds), D.y, D.test_idx)
    return dict(err=err, params=m.n_params(), fit_s=fit_s, pred_ms=1000 * pred_s / len(D.test_idx), refits=n_refit)


def run_autoarima(D, sc, starts):
    from statsforecast.models import AutoARIMA
    L, ext, C, nk = D.scenario(sc)
    preds = []
    t0 = time.time()
    for s in starts:
        hist = D.y[s - L:s].reshape(-1, 4).mean(1).astype(np.float64)
        season = 24 if len(hist) >= 72 else 1
        try:
            f = AutoARIMA(season_length=season).fit(hist).predict(h=24)["mean"]
        except Exception:
            f = np.repeat(hist[-1], 24)
        xs = np.arange(H) / 4.0 - 0.375
        preds.append(np.interp(xs, np.arange(24), f))
    return np.array(preds), time.time() - t0


def ckpt_dir():
    d = os.path.join(A.out, "checkpoints")
    os.makedirs(d, exist_ok=True)
    return d


def _eta(done, total, secs):
    if not done:
        return "?"
    m = secs / done * (total - done) / 60
    return f"{m:.0f} min" if m < 120 else f"{m / 60:.1f} h"


def tune(D, sc, kind, trials):
    """stage 1: Optuna TPE search over specs(kind) on the validation days (default setting = trial 0).
    Every finished trial is stored in <out>/checkpoints/S<sc>_<kind>_optuna.db, so an interrupted
    run continues from the last finished trial instead of starting the search again."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = os.path.join(ckpt_dir(), f"S{sc}_{kind}_optuna.db")
    study = optuna.create_study(study_name=f"S{sc}_{kind}", storage=f"sqlite:///{db}", load_if_exists=True,
                                direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=min(10, max(1, trials // 4))))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:            # fresh start, or the process died during the very first trial
        study.enqueue_trial(default_hp(kind))
    else:
        log(f"  S{sc} {kind}: resuming Optuna from checkpoint, {len(done)}/{trials} trials already done "
            f"(best so far {study.best_value:.4f})")
        # a new seed after a resume: with seed 0 again the sampler would re-propose the same settings
        study.sampler = optuna.samplers.TPESampler(seed=len(study.trials),
                                                   n_startup_trials=min(10, max(1, trials // 4)))
    prev_s = sum(t.user_attrs.get("seconds", 0.0) for t in done)
    t_start = time.time()

    def objective(t):
        hp = space(kind, t)
        t0 = time.time()
        v = val_score(D, sc, kind, hp)
        t.set_user_attr("seconds", time.time() - t0)
        return v

    def progress(st, tr):
        n = sum(1 for x in st.trials if x.state == optuna.trial.TrialState.COMPLETE)
        el = time.time() - t_start
        val = f"{tr.value:.4f}" if tr.value is not None else "failed"
        log(f"    S{sc} {kind} trial {n}/{trials}: val {val}  best {st.best_value:.4f}  "
            f"({tr.user_attrs.get('seconds', 0):.0f}s; tuning ETA {_eta(n - len(done), trials - len(done), el)})")

    left = trials - len(done)
    if left > 0:
        study.optimize(objective, n_trials=left, gc_after_trial=True, callbacks=[progress])
    comp = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    rows = [dict(trial=t.number, val_nrmse=t.value, seconds=t.user_attrs.get("seconds", np.nan), **t.params) for t in comp]
    imp = {}
    try:
        if trials >= 5:
            # fixed seed: the same importance order (= sweep order) after a resume
            imp = optuna.importance.get_param_importances(
                study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    except Exception:
        pass
    n_ok = sum(1 for t in comp if t.value is not None and np.isfinite(t.value))
    if n_ok < max(1, len(comp) // 2):
        raise RuntimeError(f"S{sc} {kind}: only {n_ok}/{len(comp)} tuning trials gave a finite score - "
                           f"not continuing with an untuned setting (delete checkpoints/S{sc}_{kind}_* to retune)")
    hp = dict(study.best_params, **FIXED.get(kind, {}))
    return hp, pd.DataFrame(rows), dict(imp), prev_s + time.time() - t_start, study.best_value


def sweep(D, sc, kind, hp, best_val, importance):
    """stage 2: one setting at a time, every other setting held at its current best, over a fine grid
    (log-spaced for rates/penalties). Gives the error-vs-setting curve. The value is moved only if the
    3-point smoothed curve is better by more than --sweep_margin (so noise is not chased).
    Settings are swept from most to least important (coordinate descent)."""
    sp_all = specs(kind)
    dflt = default_hp(kind)
    hp = dict(hp)
    optuna_hp = dict(hp)
    # every evaluated setting is written to <out>/checkpoints/S<sc>_<kind>_sweep.json at once,
    # so after a restart the sweep replays finished points from disk instead of retraining them
    cpath = os.path.join(ckpt_dir(), f"S{sc}_{kind}_sweep.json")
    cache = {}
    if os.path.exists(cpath):
        with open(cpath) as fh:
            cache = json.load(fh)
        log(f"  S{sc} {kind}: resuming sweep from checkpoint, {len(cache)} settings already evaluated")
    n_total = sum(len(sweep_grid(sp_all[p], A.sweep_points, extra=(dflt.get(p), hp[p]))) for p in sp_all)
    t_sw, n_new, n_gpu = time.time(), [0], [0]

    def f(h):
        key = json.dumps({k: h[k] for k in sp_all}, sort_keys=True, default=str)
        if key not in cache:
            t1 = time.time()
            # 18 Nov: a setting whose CUDA-graph capture runs out of GPU memory stops the job (the GPU
            # state of the process is broken) and the rerun starts in a fresh process with that setting
            # first. If it fails there too (first GPU setting of a fresh process, so not leftover memory
            # from earlier settings) it is too large for the GPU -> remembered and scored infinite on the
            # next start, like any other out-of-memory setting, instead of failing the job on every rerun.
            fpath = cpath + ".capture_failed.json"
            failed = json.load(open(fpath)) if os.path.exists(fpath) else []
            if key in failed:
                cache[key] = float("inf")
                log(f"      S{sc} {kind} sweep setting too large for the GPU (out of memory in a fresh process) -> scored as infinite")
            else:
                try:
                    cache[key] = val_score(D, sc, kind, h)
                except R.GraphCaptureError as e:
                    if "out of memory" in str(e) and n_gpu[0] == 0:
                        with open(fpath, "w") as fh:
                            json.dump(failed + [key], fh)
                    raise
                n_gpu[0] += 1
            n_new[0] += 1
            tmp = cpath + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(cache, fh)
            os.replace(tmp, cpath)          # atomic: a crash never leaves a half-written file
            log(f"      S{sc} {kind} sweep point {len(cache)}/~{n_total}: val {cache[key]:.4f} "
                f"({time.time() - t1:.0f}s; sweep ETA {_eta(n_new[0], max(n_new[0], n_total - len(cache) + n_new[0]), time.time() - t_sw)})")
        return cache[key]

    cache[json.dumps({k: hp[k] for k in sp_all}, sort_keys=True, default=str)] = best_val
    order = sorted(sp_all, key=lambda k: -importance.get(k, 0.0))
    curves, explain = [], []
    t0 = time.time()
    for p in order:
        sp = sp_all[p]
        grid = sweep_grid(sp, A.sweep_points, extra=(dflt.get(p), hp[p]))
        vals = np.array([f(dict(hp, **{p: v})) for v in grid], float)
        fin = np.where(np.isfinite(vals), vals, np.nan)
        ordered = sp[0] != "cat"
        sm = pd.Series(fin).rolling(3, center=True, min_periods=1).median().values if ordered and len(grid) >= 3 else fin
        cur_i = grid.index(hp[p]) if hp[p] in grid else int(np.nanargmin(sm))
        best_i = int(np.nanargmin(sm)) if np.isfinite(sm).any() else cur_i
        moved = bool(np.isfinite(sm[best_i]) and sm[best_i] < sm[cur_i] * (1 - A.sweep_margin) and fin[best_i] < fin[cur_i])
        old_v = hp[p]
        if moved:
            hp[p] = grid[best_i]
        fi = grid.index(hp[p])
        for v, raw, smv in zip(grid, fin, sm):
            curves.append(dict(scenario=sc, model=kind, parameter=p, value=fmt(v), value_num=float(v) if ordered else np.nan,
                               val_nrmse=raw, val_nrmse_smoothed=smv, is_default=(v == dflt.get(p)),
                               is_optuna_best=(v == optuna_hp[p]), is_final=(v == hp[p])))
        mn = np.nanmin(sm) if np.isfinite(sm).any() else np.nan
        mr = np.nanmin(fin) if np.isfinite(fin).any() else np.nan
        band = [g for g, v in zip(grid, fin) if np.isfinite(v) and v <= mr * (1 + A.sweep_margin)]
        sens = 100 * (np.nanmax(fin) - np.nanmin(fin)) / np.nanmin(fin) if np.isfinite(fin).sum() > 1 else np.nan
        natural = p in ("dropout", "subsample", "colsample_bytree", "max_features", "max_samples", "ft_frac") and hp[p] in (0, 0.0, 1, 1.0)
        edge = ordered and fi in (0, len(grid) - 1) and len(grid) > 2 and not natural
        dv = fin[grid.index(dflt[p])] if dflt.get(p) in grid else np.nan
        reason = []
        if moved:
            reason.append(f"fine sweep found {fmt(hp[p])} better than Optuna's {fmt(old_v)} by {100 * (1 - fin[fi] / fin[cur_i]):.1f}%")
        else:
            reason.append(f"Optuna's value {fmt(old_v)} kept: nothing on the {len(grid)}-point sweep was better by more than {100 * A.sweep_margin:.0f}%")
        if np.isfinite(sens):
            reason.append(("strong" if sens > 10 else "moderate" if sens > 2 else "weak") + f" effect: validation error varies {sens:.1f}% over the range")
        if ordered and band:
            reason.append(f"error within {100 * A.sweep_margin:.0f}% of the best measured for {fmt(band[0])} .. {fmt(band[-1])} (safe range)")
        if edge:
            reason.append("chosen value is at the edge of the searched range: a wider range might do better")
        if np.isfinite(dv) and dflt.get(p) != hp[p]:
            reason.append(f"default {fmt(dflt[p])} gives {100 * (dv / fin[fi] - 1):+.1f}% error")
        explain.append(dict(scenario=sc, model=kind, parameter=p, importance=importance.get(p, np.nan),
                            searched=(f"{sp[1]} .. {sp[2]}" + (" (log)" if sp[3] else "")) if ordered else " / ".join(map(str, sp[1])),
                            why_this_range=RANGE_REASON.get(p, ""), default=fmt(dflt.get(p)), optuna_value=fmt(optuna_hp[p]),
                            final_value=fmt(hp[p]), val_at_default=dv, val_at_optuna=fin[cur_i], val_at_final=fin[fi],
                            sensitivity_pct=sens, safe_range=f"{fmt(band[0])} .. {fmt(band[-1])}" if ordered and band else "",
                            at_range_edge=edge, reason="; ".join(reason)))
        log(f"      sweep {kind} {p}: {len(grid)} points, chosen {fmt(hp[p])}" + (" (moved)" if moved else ""))
    final_val = f(hp)
    return hp, final_val, pd.DataFrame(curves), pd.DataFrame(explain), time.time() - t0, len(cache)


def tune_and_sweep(D, sc, kind):
    hp, tr, imp, tt, bv = tune(D, sc, kind, A.trials)
    log(f"  S{sc} {kind}: Optuna best validation {bv:.4f} after {A.trials} trials ({tt / 60:.1f} min)")
    sw = dict(sweep=None, explain=None, sweep_s=0.0, sweep_evals=0, optuna_hp=dict(hp), optuna_val=bv)
    if A.sweep_points > 0:
        hp, bv2, cur, ex, st, ne = sweep(D, sc, kind, hp, bv, imp)
        sw.update(sweep=cur, explain=ex, sweep_s=st, sweep_evals=ne)
        log(f"  S{sc} {kind}: after fine sweep validation {bv2:.4f} ({ne} settings, {st / 60:.1f} min) final " + str({k: fmt(v) for k, v in hp.items()}))
        bv = bv2
    return hp, tr, imp, tt, bv, sw


# ============================================================================ main loop
def cache_path(sc, m):
    return os.path.join(A.out, "cache", f"S{sc}_{m}.pkl")


def run_method(D, sc, m):
    p = cache_path(sc, m)
    if os.path.exists(p):
        with open(p, "rb") as f:
            log(f"  S{sc} {m}: cached")
            return pickle.load(f)
    res = dict(scenario=sc, model=m, family=FAMILY.get(m, "other"), seeds={}, trials=None, importance={},
               tune_s=0.0, best_hp=None, val=float("nan"), tuned=False)
    t0 = time.time()
    tune_it = m not in NO_TUNE and (A.tune == "all" or (A.tune == "external" and m not in RSMIX_DEFAULT))
    hp = None
    if tune_it:
        tpath = os.path.join(ckpt_dir(), f"S{sc}_{m}_tuned.pkl")
        if os.path.exists(tpath):
            with open(tpath, "rb") as f:
                hp, tr, imp, tt, bv, sw = pickle.load(f)
            log(f"  S{sc} {m}: tuning loaded from checkpoint (val {bv:.4f})")
        else:
            hp, tr, imp, tt, bv, sw = tune_and_sweep(D, sc, m)
            with open(tpath, "wb") as f:
                pickle.dump((hp, tr, imp, tt, bv, sw), f)
        res.update(trials=tr, importance=imp, tune_s=tt + sw["sweep_s"], best_hp=hp, val=bv, tuned=True, **sw)
    elif m not in NO_TUNE and m not in RSMIX_DEFAULT:
        hp = default_hp(m) | FIXED.get(m, {})
        res.update(best_hp=hp)
    def seed_ckpt(sd, fn):
        sp = os.path.join(ckpt_dir(), f"S{sc}_{m}_seed{sd}.pkl")
        if os.path.exists(sp):
            with open(sp, "rb") as f:
                log(f"  S{sc} {m} seed {sd}: loaded from checkpoint")
                return pickle.load(f)
        log(f"  S{sc} {m} seed {sd}: test run started")
        r = fn()
        with open(sp, "wb") as f:
            pickle.dump(r, f)
        return r

    if m in RSMIX_DEFAULT:
        for sd in A.seeds:
            r = seed_ckpt(sd, lambda: run_rsmix(D, sc, m, sd, hp=hp))
            res["seeds"][sd] = r
            if not tune_it:
                res["val"] = r["val"]
            log(f"  S{sc} {m:14s} seed {sd}: test N-RMSE {np.sqrt((r['err'] ** 2).mean(1)).mean():.4f} ({r['fit_s']:.0f}s)")
    elif m == "AutoARIMA":
        pv, _ = run_autoarima(D, sc, D.val_idx)
        res["val"] = float(np.sqrt((score_days(pv, D.y, D.val_idx) ** 2).mean(1)).mean())
        pt, secs = run_autoarima(D, sc, D.test_idx)
        res["seeds"][0] = dict(err=score_days(pt, D.y, D.test_idx), params=0, fit_s=secs,
                               pred_ms=1000 * secs / len(D.test_idx), refits=len(D.test_idx))
        log(f"  S{sc} AutoARIMA: test N-RMSE {np.sqrt((res['seeds'][0]['err'] ** 2).mean(1)).mean():.4f} ({secs:.0f}s)")
    else:
        if not tune_it:
            res["val"] = val_score(D, sc, m, hp)
        for sd in (A.seeds if m != "AR" else [A.seeds[0]]):
            r = seed_ckpt(sd, lambda: run_external(D, sc, m, hp, sd))
            res["seeds"][sd] = r
            log(f"  S{sc} {m:14s} seed {sd}: test N-RMSE {np.sqrt((r['err'] ** 2).mean(1)).mean():.4f} "
                f"(fit {r['fit_s']:.0f}s, {r['pred_ms']:.1f} ms/forecast)")
    res["wall_s"] = time.time() - t0
    with open(p, "wb") as f:
        pickle.dump(res, f)
    return res


# ============================================================================ statistics (scipy, or approximations if scipy is unavailable)
def _get_stats():
    try:
        from scipy import stats
        return stats
    except Exception:
        pass
    from types import SimpleNamespace as NS
    nsf = lambda z: math.erfc(abs(z) / math.sqrt(2))

    def chi2_sf(x, k):
        if k <= 0:
            return float("nan")
        z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
        return 0.5 * math.erfc(z / math.sqrt(2))

    def ttest_rel(a, b):
        d = np.asarray(a) - np.asarray(b)
        se = d.std(ddof=1) / math.sqrt(len(d))
        return NS(pvalue=nsf(d.mean() / se) if se > 0 else 1.0)

    def ttest_ind(a, b):
        a, b = np.asarray(a), np.asarray(b)
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        return NS(pvalue=nsf((a.mean() - b.mean()) / se) if se > 0 else 1.0)

    def wilcoxon(a, b):
        d = np.asarray(a) - np.asarray(b)
        d = d[d != 0]
        n = len(d)
        if n == 0:
            return NS(pvalue=1.0)
        r = pd.Series(np.abs(d)).rank().to_numpy()
        w = r[d > 0].sum()
        mu, sd = n * (n + 1) / 4, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        return NS(pvalue=nsf((w - mu) / sd))

    def ks_2samp(a, b):
        a, b = np.sort(a), np.sort(b)
        x = np.concatenate([a, b])
        dmax = np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b)).max()
        en = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
        lam = (en + 0.12 + 0.11 / en) * dmax
        p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
        return NS(pvalue=float(min(1.0, max(0.0, p))))

    def rankdata(M, axis=0):
        return pd.DataFrame(np.asarray(M)).rank(axis=axis).to_numpy()

    def friedmanchisquare(*groups):
        M = np.asarray(groups)
        k, n = M.shape
        R_ = rankdata(M, axis=0).sum(1)
        q = 12 / (n * k * (k + 1)) * (R_ ** 2).sum() - 3 * n * (k + 1)
        return NS(pvalue=chi2_sf(q, k - 1))

    return NS(ttest_rel=ttest_rel, ttest_ind=ttest_ind, wilcoxon=wilcoxon, ks_2samp=ks_2samp,
              rankdata=rankdata, friedmanchisquare=friedmanchisquare)


# ============================================================================ tables
def summarise(D, results):
    stats = _get_stats()
    sd, mu = D.sd, D.mu
    days = [d.date() for d in D.test_days]
    rows, seed_rows, daily, horizon, monthly, tests, winrows, rankrows = [], [], [], [], [], [], [], []
    for sc in A.scenarios:
        res = {m: r for (s, m), r in results.items() if s == sc}
        E = {m: np.mean([v["err"] for v in r["seeds"].values()], 0) for m, r in res.items()}
        DR = {m: np.sqrt((e ** 2).mean(1)) for m, e in E.items()}
        ref = "RSMix-H" if "RSMix-H" in DR else min(DR, key=lambda k: DR[k].mean())
        rng = np.random.default_rng(0)
        for m, r in res.items():
            per_seed = [np.sqrt((v["err"] ** 2).mean(1)).mean() for v in r["seeds"].values()]
            for s_, v in r["seeds"].items():
                seed_rows.append(dict(scenario=sc, model=m, seed=s_, test_nrmse=np.sqrt((v["err"] ** 2).mean(1)).mean(),
                                      mae_C=np.abs(v["err"]).mean() * sd))
            e = E[m]
            boots = [DR[m][rng.integers(0, len(DR[m]), len(DR[m]))].mean() for _ in range(2000)]
            first = next(iter(r["seeds"].values()))
            truth = D.y[D.test_idx[:, None] + np.arange(H)] * sd + mu
            pred = truth + e * sd
            eC = e * sd
            naive_mae = np.abs(np.mean([v["err"] for v in res["SeasonalNaive"]["seeds"].values()], 0)).mean() * sd \
                if "SeasonalNaive" in res else np.nan
            naive_rmse = np.sqrt((np.mean([v["err"] for v in res["SeasonalNaive"]["seeds"].values()], 0) ** 2).mean()) * sd \
                if "SeasonalNaive" in res else np.nan
            ss_res, ss_tot = (eC ** 2).sum(), ((truth - truth.mean()) ** 2).sum()
            scores = dict(
                mape_pct=float(100 * np.mean(np.abs(eC) / np.maximum(np.abs(truth), 1e-6))),
                smape_pct=float(100 * np.mean(2 * np.abs(eC) / np.maximum(np.abs(truth) + np.abs(pred), 1e-6))),
                r2=float(1 - ss_res / ss_tot), max_abs_err_C=float(np.abs(eC).max()),
                mase_vs_naive=float(np.abs(eC).mean() / naive_mae) if naive_mae == naive_mae else np.nan,
                skill_vs_naive_pct=float(100 * (1 - np.sqrt((eC ** 2).mean()) / naive_rmse)) if naive_rmse == naive_rmse else np.nan,
                theils_u_vs_naive=float(np.sqrt((eC ** 2).mean()) / naive_rmse) if naive_rmse == naive_rmse else np.nan,
                corr_pred_actual=float(np.corrcoef(pred.ravel(), truth.ravel())[0, 1]),
                median_abs_err_C=float(np.median(np.abs(eC))))
            rows.append(dict(
                scenario=sc, model=m, family=r["family"], tuned=r["tuned"], trials=A.trials if r["tuned"] else 0,
                val_nrmse=r["val"], test_nrmse=float(np.mean(per_seed)), test_sd_seeds=float(np.std(per_seed)),
                ci95_low=float(np.percentile(boots, 2.5)), ci95_high=float(np.percentile(boots, 97.5)),
                rmse_C=float(np.sqrt((e ** 2).mean()) * sd), mae_C=float(np.abs(e).mean() * sd),
                bias_C=float(e.mean() * sd), worst_day_rmse_C=float(DR[m].max() * sd),
                p90_abs_err_C=float(np.percentile(np.abs(e), 90) * sd), **scores,
                vs_ref_pct=float(100 * (DR[m].mean() / DR[ref].mean() - 1)),
                wins_vs_ref=f"{int((DR[m] < DR[ref]).sum())}/{len(days)}" if m != ref else "",
                params=first.get("params", 0), tune_min=r["tune_s"] / 60,
                fit_min=float(np.mean([v["fit_s"] for v in r["seeds"].values()])) / 60,
                ms_per_forecast=float(np.mean([v.get("pred_ms", np.nan) for v in r["seeds"].values()])),
                seeds=len(r["seeds"]), best_hp=json.dumps(r["best_hp"], default=str) if r["best_hp"] else ""))
            for k, d in enumerate(days):
                daily.append(dict(scenario=sc, model=m, day=str(d), nrmse=DR[m][k], rmse_C=DR[m][k] * sd,
                                  mae_C=np.abs(e[k]).mean() * sd, bias_C=e[k].mean() * sd))
            hr = np.sqrt((e ** 2).mean(0)) * sd
            for h in range(H):
                horizon.append(dict(scenario=sc, model=m, step=h + 1, hours_ahead=(h + 1) / 4, rmse_C=hr[h]))
            mon = pd.Series(DR[m], index=pd.to_datetime([str(d) for d in days])).groupby(lambda t: t.strftime("%Y-%m")).mean()
            for k, v in mon.items():
                monthly.append(dict(scenario=sc, model=m, month=k, nrmse=v))
            if m != ref:
                t_p = stats.ttest_rel(DR[m], DR[ref]).pvalue
                try:
                    w_p = stats.wilcoxon(DR[m], DR[ref]).pvalue
                except Exception:
                    w_p = np.nan
                dm, dm_p = R.diebold_mariano(E[ref], E[m], H)
                ts_p = stats.ttest_ind(DR[m], DR[ref]).pvalue
                ks_p = stats.ks_2samp(DR[m], DR[ref]).pvalue
                d_ = DR[m] - DR[ref]
                cohen_d = float(d_.mean() / (d_.std(ddof=1) + 1e-12))
                tests.append(dict(scenario=sc, reference=ref, model=m, ref_nrmse=DR[ref].mean(), model_nrmse=DR[m].mean(),
                                  diff_pct=100 * (DR[m].mean() / DR[ref].mean() - 1), paired_t_p=t_p, wilcoxon_p=w_p,
                                  two_sample_t_p=ts_p, ks_p=ks_p, cohens_d_paired=cohen_d,
                                  dm_stat=dm, dm_p=dm_p, ref_wins=int((DR[ref] < DR[m]).sum()), days=len(days),
                                  verdict=("reference better" if DR[ref].mean() < DR[m].mean() else "model better")
                                  + (" (significant)" if t_p < 0.05 else " (not significant)")))
        names = list(DR)
        M = np.array([DR[m] for m in names])
        ranks = stats.rankdata(M, axis=0).mean(1)
        try:
            fr_p = stats.friedmanchisquare(*M).pvalue
        except Exception:
            fr_p = np.nan
        for m, rk in zip(names, ranks):
            rankrows.append(dict(scenario=sc, model=m, mean_rank=rk, friedman_p=fr_p))
        for i, a_ in enumerate(names):
            for j, b_ in enumerate(names):
                winrows.append(dict(scenario=sc, model=a_, opponent=b_, win_rate=float((M[i] < M[j]).mean()) if i != j else np.nan))
    T = {"results_summary": pd.DataFrame(rows).sort_values(["scenario", "test_nrmse"]),
         "results_per_seed": pd.DataFrame(seed_rows), "daily_errors": pd.DataFrame(daily),
         "horizon_errors": pd.DataFrame(horizon), "monthly_errors": pd.DataFrame(monthly),
         "significance_tests": pd.DataFrame(tests), "mean_ranks": pd.DataFrame(rankrows).sort_values(["scenario", "mean_rank"]),
         "win_rates": pd.DataFrame(winrows)}
    trials, imps, router = [], [], []
    for (sc, m), r in results.items():
        if r["trials"] is not None:
            t = r["trials"].copy(); t.insert(0, "model", m); t.insert(0, "scenario", sc); trials.append(t)
        for k, v in r["importance"].items():
            imps.append(dict(scenario=sc, model=m, parameter=k, importance=v))
        for sd_, v in r["seeds"].items():
            if v.get("router"):
                for nm, w in zip(v["router_names"], v["router"]):
                    router.append(dict(scenario=sc, model=m, seed=sd_, expert=nm, weight=w))
    if trials:
        T["tuning_trials"] = pd.concat(trials, ignore_index=True)
    if imps:
        T["param_importance"] = pd.DataFrame(imps)
    if router:
        T["expert_weights"] = pd.DataFrame(router).groupby(["scenario", "model", "expert"]).weight.mean().reset_index()
    sw = [r["sweep"] for r in results.values() if r.get("sweep") is not None and len(r["sweep"])]
    ex = [r["explain"] for r in results.values() if r.get("explain") is not None and len(r["explain"])]
    if sw:
        T["sensitivity_curves"] = pd.concat(sw, ignore_index=True)
    if ex:
        T["chosen_settings_explained"] = pd.concat(ex, ignore_index=True)
    T["tuning_summary"] = pd.DataFrame([dict(scenario=sc, model=m, tuned=r["tuned"], optuna_trials=A.trials if r["tuned"] else 0,
                                             optuna_val=r.get("optuna_val", np.nan), sweep_settings=r.get("sweep_evals", 0),
                                             final_val=r["val"], gain_from_sweep_pct=100 * (1 - r["val"] / r["optuna_val"])
                                             if r.get("optuna_val") and np.isfinite(r.get("optuna_val", np.nan)) else np.nan,
                                             tuning_min=r["tune_s"] / 60, optuna_hp=json.dumps(r.get("optuna_hp"), default=str) if r.get("optuna_hp") else "",
                                             final_hp=json.dumps(r["best_hp"], default=str) if r["best_hp"] else "")
                                        for (sc, m), r in results.items()])
    T["best_params"] = pd.DataFrame([dict(scenario=sc, model=m, **(r["best_hp"] or {})) for (sc, m), r in results.items()
                                     if r["best_hp"]])
    return T


def data_tables(D):
    t, raw = D.df.index, D.raw
    tgt = A.target
    y = D.y * D.sd + D.mu
    ov = [("file", A.file), ("target", tgt), ("drivers", ", ".join(D.drivers)), ("start", str(t[0])), ("end", str(t[-1])),
          ("steps (15 min)", len(t)), ("raw rows", len(raw)), ("missing target %", round(100 * (1 - len(raw[tgt].dropna()) / len(t)), 2)),
          ("validation days", f"{D.val_days[0].date()} -> {D.val_days[-1].date()} ({len(D.val_days)})"),
          ("test days", f"{D.test_days[0].date()} -> {D.test_days[-1].date()} ({len(D.test_days)})"),
          ("training windows excluded (long gaps) %", round(100 * (1 - D.valid.mean()), 2)),
          ("target mean / std / min / max", f"{raw[tgt].mean():.3f} / {raw[tgt].std():.3f} / {raw[tgt].min():.3f} / {raw[tgt].max():.3f}"),
          ("normalisation (pre-validation) mean / sigma", f"{D.mu:.4f} / {D.sd:.4f}"), ("cov_mode", A.cov_mode),
          ("refit every (days), external models", A.refit_days), ("training stride (steps)", A.stride),
          ("tuning trials per model", A.trials), ("seeds", " ".join(map(str, A.seeds))), ("device", str(DEV))]
    overview = pd.DataFrame(ov, columns=["item", "value"])
    s = raw[tgt]
    s = s.rename_axis(None)
    monthly = s.groupby(pd.Index(s.index.strftime("%Y-%m"), name="month")).agg(["mean", "std", "min", "max", "count"]).reset_index()
    profile = s.groupby([pd.Index(s.index.hour, name="hour"), pd.Index(s.index.minute, name="minute")]).mean().rename("mean_target").reset_index()
    stats_ = raw.describe().T.reset_index().rename(columns={"index": "column"})
    corr = raw.select_dtypes("number").corr().reset_index().rename(columns={"index": "column"})
    return {"data_overview": overview, "data_monthly": monthly, "data_daily_profile": profile,
            "data_column_stats": stats_, "data_correlations": corr}


# ============================================================================ plots
def plots(D, T, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    F = os.path.join(A.out, "figures")
    os.makedirs(F, exist_ok=True)
    col = lambda m: COLORS.get(m, "#888888")
    S = T["results_summary"]

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(F, name), dpi=200); plt.close(fig)

    try:
        raw, tgt = D.raw, A.target
        fig, ax = plt.subplots(3, 1, figsize=(11, 8))
        dm = raw[tgt].resample("D").mean()
        ax[0].plot(dm.index, dm.values, color="#2F4B7C", lw=0.8)
        ax[0].axvspan(D.val_days[0], D.val_days[-1] + pd.Timedelta(days=1), color="#F2A541", alpha=0.3, label="validation")
        ax[0].axvspan(D.test_days[0], D.test_days[-1] + pd.Timedelta(days=1), color="#E4572E", alpha=0.2, label="test")
        ax[0].set_title(f"Daily mean {tgt} over the whole period"); ax[0].legend()
        mon = raw[tgt].groupby(raw.index.month)
        ax[1].boxplot([g.dropna().values for _, g in mon], showfliers=False); ax[1].set_xticks(range(1, len(mon) + 1), [str(k) for k, _ in mon])
        ax[1].set_title(f"{tgt} by calendar month (seasonality)"); ax[1].set_xlabel("month")
        prof = raw[tgt].groupby(raw.index.hour * 4 + raw.index.minute // 15).agg(["mean", "std"])
        ax[2].plot(prof.index / 4, prof["mean"], color="#E4572E")
        ax[2].fill_between(prof.index / 4, prof["mean"] - prof["std"], prof["mean"] + prof["std"], color="#E4572E", alpha=0.2)
        ax[2].set_title(f"Average daily profile of {tgt} (+/- 1 sd)"); ax[2].set_xlabel("hour of day")
        save(fig, "fig01_data_overview.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 1 skipped: {_e}")

    try:
        num = raw.select_dtypes("number")
        if num.shape[1] > 1:
            fig, ax = plt.subplots(figsize=(1.1 * num.shape[1] + 2, 1.0 * num.shape[1] + 1.5))
            c = num.corr().values
            im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(num.columns)), num.columns, rotation=45, ha="right"); ax.set_yticks(range(len(num.columns)), num.columns)
            for i in range(len(c)):
                for j in range(len(c)):
                    ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=ax); ax.set_title("Correlation between columns")
            save(fig, "fig02_correlations.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 2 skipped: {_e}")

    try:
        scs = list(A.scenarios)
        models = list(S.groupby("model").test_nrmse.mean().sort_values().index)
        fig, ax = plt.subplots(figsize=(max(9, 0.9 * len(models)), 4.5))
        w = 0.8 / len(scs)
        for i, sc in enumerate(scs):
            s = S[S.scenario == sc].set_index("model").reindex(models)
            ax.bar(np.arange(len(models)) + (i - (len(scs) - 1) / 2) * w, s.test_nrmse, w, yerr=s.test_sd_seeds,
                   capsize=2, label=f"S{sc}", color=["#2F4B7C", "#F2A541", "#E4572E"][i % 3], alpha=0.9)
        ax.set_xticks(range(len(models)), models, rotation=40, ha="right"); ax.set_ylabel("test N-RMSE (lower is better)")
        ax.set_title("All methods, all scenarios (error bars: sd over seeds)"); ax.legend()
        save(fig, "fig03_test_nrmse_all.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 3 skipped: {_e}")

    try:
        for sc in scs:
            s = S[S.scenario == sc].sort_values("test_nrmse")
            fig, ax = plt.subplots(figsize=(8, 0.38 * len(s) + 1.2))
            ax.barh(s.model, s.test_nrmse, xerr=[s.test_nrmse - s.ci95_low, s.ci95_high - s.test_nrmse],
                    color=[col(m) for m in s.model], capsize=2)
            for y_, (v, hi) in enumerate(zip(s.test_nrmse, s.ci95_high)):
                ax.text(max(v, hi) if np.isfinite(hi) else v, y_, f"  {v:.4f}", va="center", fontsize=7)
            ax.invert_yaxis(); ax.set_xlabel("test N-RMSE (95% bootstrap CI over days)")
            ax.set_title(f"S{sc}: ranking of methods")
            save(fig, f"fig04_ranking_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 4 skipped: {_e}")

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        for sc, mk in zip(scs, "osD"):
            s = S[S.scenario == sc]
            ax.scatter(s.val_nrmse, s.test_nrmse, c=[col(m) for m in s.model], marker=mk, s=40, label=f"S{sc}")
            for _, r in s.iterrows():
                ax.annotate(r.model, (r.val_nrmse, r.test_nrmse), fontsize=6, xytext=(3, 2), textcoords="offset points")
        lim = [np.nanmin(S[["val_nrmse", "test_nrmse"]].values), np.nanmax(S[["val_nrmse", "test_nrmse"]].values)]
        ax.plot(lim, lim, "k--", lw=0.7); ax.set_xlabel("validation N-RMSE"); ax.set_ylabel("test N-RMSE")
        ax.set_title("Validation vs test (generalisation)"); ax.legend()
        save(fig, "fig05_validation_vs_test.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 5 skipped: {_e}")

    try:
        Hz = T["horizon_errors"]
        for sc in scs:
            fig, ax = plt.subplots(figsize=(9, 4.5))
            for m in models:
                h = Hz[(Hz.scenario == sc) & (Hz.model == m)]
                if len(h):
                    ax.plot(h.hours_ahead, h.rmse_C, color=col(m), lw=2 if m.startswith("RSMix-H") else 1, label=m)
            ax.set_xlabel("hours ahead (forecast issued at midnight = hour of day)"); ax.set_ylabel("RMSE (original units)")
            ax.set_title(f"S{sc}: error by forecast horizon"); ax.legend(fontsize=6, ncol=3)
            save(fig, f"fig06_horizon_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 6 skipped: {_e}")

    try:
        Dd = T["daily_errors"]
        for sc in scs:
            top = list(S[S.scenario == sc].sort_values("test_nrmse").model[:5])
            for extra in ("RSMix-H", "SeasonalNaive"):
                if extra in S[S.scenario == sc].model.values and extra not in top:
                    top.append(extra)
            fig, ax = plt.subplots(figsize=(11, 4))
            for m in top:
                d = Dd[(Dd.scenario == sc) & (Dd.model == m)]
                ax.plot(pd.to_datetime(d.day), d.rmse_C, color=col(m), lw=1.6 if m.startswith("RSMix-H") else 0.9, label=m)
            ax.set_ylabel("daily RMSE (original units)"); ax.set_title(f"S{sc}: daily error over the test period (top 5 + references)")
            ax.legend(fontsize=7, ncol=4)
            save(fig, f"fig07_daily_error_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 7 skipped: {_e}")

    try:
        Mo = T["monthly_errors"]
        for sc in scs:
            p = Mo[Mo.scenario == sc].pivot(index="model", columns="month", values="nrmse").reindex(models).dropna(how="all")
            fig, ax = plt.subplots(figsize=(1.0 * p.shape[1] + 3, 0.4 * p.shape[0] + 1.5))
            im = ax.imshow(p.values, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(p.shape[1]), p.columns, rotation=45, ha="right"); ax.set_yticks(range(p.shape[0]), p.index)
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    if not np.isnan(p.values[i, j]):
                        ax.text(j, i, f"{p.values[i, j]:.3f}", ha="center", va="center", fontsize=6, color="white")
            fig.colorbar(im, ax=ax, label="N-RMSE"); ax.set_title(f"S{sc}: error by month of the test period")
            save(fig, f"fig08_monthly_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 8 skipped: {_e}")

    try:
        y = D.y * D.sd + D.mu
        for sc in scs:
            ref = "RSMix-H" if (sc, "RSMix-H") in results else S[S.scenario == sc].sort_values("test_nrmse").model.iloc[0]
            dr = Dd[(Dd.scenario == sc) & (Dd.model == ref)].reset_index(drop=True)
            picks = {"best day": int(dr.nrmse.idxmin()), "median day": int((dr.nrmse - dr.nrmse.median()).abs().idxmin()),
                     "worst day": int(dr.nrmse.idxmax())}
            top = list(S[S.scenario == sc].sort_values("test_nrmse").model[:4])
            for extra in (ref, "SeasonalNaive"):
                if extra not in top and (sc, extra) in results:
                    top.append(extra)
            fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=False)
            for ax, (lab, k) in zip(axs, picks.items()):
                s0 = int(D.test_idx[k])
                tt = np.arange(H) / 4
                truth = y[s0:s0 + H]
                ax.plot(tt, truth, "k", lw=2, label="actual")
                for m in top:
                    e = np.mean([v["err"][k] for v in results[(sc, m)]["seeds"].values()], 0)
                    ax.plot(tt, truth + e * D.sd, color=col(m), lw=1.2, label=m)
                if (sc, ref) in results:
                    pass
                ax.set_title(f"S{sc} {lab}: {D.test_days[k].date()}"); ax.set_xlabel("hour")
            axs[0].legend(fontsize=6)
            save(fig, f"fig09_forecast_examples_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 9 skipped: {_e}")

    try:
        for sc in scs:
            fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(models)), 4))
            data = []
            for m in models:
                if (sc, m) in results:
                    e = np.mean([v["err"] for v in results[(sc, m)]["seeds"].values()], 0).ravel() * D.sd
                    data.append((m, e))
            ax.boxplot([e for _, e in data], showfliers=False); ax.set_xticks(range(1, len(data) + 1), [m for m, _ in data])
            ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("forecast error (forecast - actual)")
            ax.set_title(f"S{sc}: error distribution (bias and spread)")
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
            save(fig, f"fig10_error_distribution_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 10 skipped: {_e}")

    try:
        fig, ax = plt.subplots(figsize=(8, 5))
        for sc, mk in zip(scs, "osD"):
            s = S[S.scenario == sc]
            tot = (s.tune_min + s.fit_min).clip(lower=1e-3)
            ax.scatter(tot, s.test_nrmse, c=[col(m) for m in s.model], marker=mk, s=40, label=f"S{sc}")
            for _, r in s.iterrows():
                ax.annotate(r.model, (max(r.tune_min + r.fit_min, 1e-3), r.test_nrmse), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("total compute: tuning + training + refits (minutes, log)")
        ax.set_ylabel("test N-RMSE"); ax.set_title("Accuracy vs compute (lower-left is better)"); ax.legend()
        save(fig, "fig11_accuracy_vs_compute.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 11 skipped: {_e}")

    try:
        if "tuning_trials" in T:
            tr = T["tuning_trials"]
            for sc in scs:
                t = tr[tr.scenario == sc]
                if not len(t):
                    continue
                fig, ax = plt.subplots(figsize=(8, 4.5))
                for m, g in t.groupby("model"):
                    v = g.sort_values("trial").val_nrmse.replace(np.inf, np.nan)
                    ax.plot(g.sort_values("trial").trial, v, ".", color=col(m), alpha=0.35)
                    ax.plot(g.sort_values("trial").trial, v.cummin(), color=col(m), lw=1.6, label=m)
                ax.set_xlabel("trial"); ax.set_ylabel("validation N-RMSE"); ax.set_title(f"S{sc}: tuning history (dots: trials, line: best so far)")
                ax.legend(fontsize=7)
                save(fig, f"fig12_tuning_history_S{sc}.png")
        if "param_importance" in T:
            pi = T["param_importance"]
            for (sc, m), g in pi.groupby(["scenario", "model"]):
                fig, ax = plt.subplots(figsize=(6, 0.35 * len(g) + 1.2))
                g = g.sort_values("importance")
                ax.barh(g.parameter, g.importance, color=col(m))
                ax.set_xlabel("importance (fANOVA)"); ax.set_title(f"S{sc} {m}: which hyper-parameters matter")
                save(fig, f"fig13_param_importance_S{sc}_{m}.png")
        if "tuning_trials" in T:
            tr = T["tuning_trials"]
            for (sc, m), g in tr.groupby(["scenario", "model"]):
                pcols = [c for c in g.columns if c not in ("scenario", "model", "trial", "val_nrmse", "seconds")]
                pcols = [c for c in pcols if g[c].notna().any()]
                if not pcols:
                    continue
                n = len(pcols)
                fig, axs = plt.subplots(1, n, figsize=(2.6 * n, 2.8), squeeze=False)
                gg = g[np.isfinite(g.val_nrmse)]
                for ax, c in zip(axs[0], pcols):
                    x = gg[c]
                    if x.dtype == object or str(x.dtype) == "bool":
                        cats = sorted(x.astype(str).unique())
                        ax.scatter([cats.index(v) for v in x.astype(str)], gg.val_nrmse, s=10, color=col(m))
                        ax.set_xticks(range(len(cats)), cats, rotation=45, fontsize=6)
                    else:
                        ax.scatter(x.astype(float), gg.val_nrmse, s=10, color=col(m))
                        if c in ("lr", "wd", "alpha", "learning_rate", "reg_lambda", "min_child_weight", "num_leaves", "min_child_samples") and (x.astype(float) > 0).all():
                            ax.set_xscale("log")
                    ax.set_title(c, fontsize=8)
                axs[0][0].set_ylabel("validation N-RMSE")
                fig.suptitle(f"S{sc} {m}: validation error vs each hyper-parameter", fontsize=9)
                save(fig, f"fig14_param_slices_S{sc}_{m}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 12 skipped: {_e}")

    try:
        R_ = T["mean_ranks"]
        fig, ax = plt.subplots(figsize=(max(9, 0.9 * len(models)), 4))
        for i, sc in enumerate(scs):
            r = R_[R_.scenario == sc].set_index("model").reindex(models)
            ax.bar(np.arange(len(models)) + (i - (len(scs) - 1) / 2) * w, r.mean_rank, w, label=f"S{sc}",
                   color=["#2F4B7C", "#F2A541", "#E4572E"][i % 3])
        ax.set_xticks(range(len(models)), models, rotation=40, ha="right"); ax.set_ylabel("mean rank over test days (1 = best)")
        ax.set_title("Average daily rank of each method"); ax.legend()
        save(fig, "fig15_mean_ranks.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 13 skipped: {_e}")

    try:
        Wr = T["win_rates"]
        for sc in scs:
            p = Wr[Wr.scenario == sc].pivot(index="model", columns="opponent", values="win_rate").reindex(index=models, columns=models)
            p = p.dropna(how="all").dropna(how="all", axis=1)
            fig, ax = plt.subplots(figsize=(0.55 * len(p) + 3, 0.5 * len(p) + 2))
            im = ax.imshow(p.values, cmap="RdYlGn", vmin=0, vmax=1)
            ax.set_xticks(range(p.shape[1]), p.columns, rotation=45, ha="right"); ax.set_yticks(range(p.shape[0]), p.index)
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    if not np.isnan(p.values[i, j]):
                        ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
            fig.colorbar(im, ax=ax, label="share of test days row beats column")
            ax.set_title(f"S{sc}: head-to-head win rates")
            save(fig, f"fig16_win_rates_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 14 skipped: {_e}")

    try:
        Sg = T["significance_tests"]
        if len(Sg):
            fig, axs = plt.subplots(1, len(scs), figsize=(5 * len(scs), 0.35 * len(models) + 1.8), squeeze=False)
            for ax, sc in zip(axs[0], scs):
                g = Sg[Sg.scenario == sc].sort_values("diff_pct")
                cl = ["#58A55C" if (d > 0 and p < 0.05) else ("#E4572E" if (d < 0 and p < 0.05) else "#9AA5B1")
                      for d, p in zip(g.diff_pct, g.paired_t_p)]
                ax.barh(g.model, g.diff_pct, color=cl)
                ax.axvline(0, color="k", lw=0.6)
                ref = g.reference.iloc[0] if len(g) else ""
                ax.set_xlabel(f"% error vs {ref} (positive = {ref} better)"); ax.set_title(f"S{sc} (green/red: p<0.05)")
            save(fig, "fig17_vs_reference.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 15 skipped: {_e}")

    try:
        if "expert_weights" in T:
            ew = T["expert_weights"]
            g = ew[ew.model == "RSMix"]
            if len(g):
                p = g.pivot(index="scenario", columns="expert", values="weight").fillna(0)
                fig, ax = plt.subplots(figsize=(7, 3.5))
                bottom = np.zeros(len(p))
                for c in p.columns:
                    ax.bar([f"S{s}" for s in p.index], p[c], bottom=bottom, label=c,
                           color="#E4572E" if "PRS" in c else None)
                    bottom += p[c].values
                ax.set_ylabel("mean router weight"); ax.set_title("RSMix: weight given to each expert")
                ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
                save(fig, "fig18_expert_weights.png")
    except Exception as _e:
        plt.close("all"); log(f"  figure block 16 skipped: {_e}")
    try:
        if "sensitivity_curves" in T:
            cv = T["sensitivity_curves"]
            for (sc, m), g in cv.groupby(["scenario", "model"]):
                ps = list(dict.fromkeys(g.parameter))
                nc = min(4, len(ps)); nr = int(np.ceil(len(ps) / nc))
                fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.8 * nr), squeeze=False)
                sp_all = specs(m)
                for ax, p in zip(axs.ravel(), ps):
                    q = g[g.parameter == p]
                    sp = sp_all.get(p, ("cat",))
                    if sp[0] != "cat":
                        q = q.sort_values("value_num")
                        x = q.value_num.values
                        ax.plot(x, q.val_nrmse, "o", ms=3, color="#9AA5B1", label="each setting")
                        ax.plot(x, q.val_nrmse_smoothed, "-", color=col(m), lw=1.5, label="smoothed")
                        if sp[3]:
                            ax.set_xscale("log")
                    else:
                        x = np.arange(len(q))
                        vv = q.val_nrmse.replace(np.inf, np.nan)
                        ax.bar(x, vv, color="#C9D6E3")
                        if vv.notna().any():
                            ax.set_ylim(vv.min() * 0.97, vv.max() * 1.02)
                        ax.set_xticks(x, q.value, rotation=45, fontsize=6)
                    for flag, mk, c, lab in (("is_default", "s", "#555555", "default"), ("is_optuna_best", "D", "#F2A541", "Optuna best"),
                                             ("is_final", "*", "#E4572E", "chosen")):
                        r_ = q[q[flag]]
                        if len(r_):
                            xx = r_.value_num.values if sp[0] != "cat" else np.where(q[flag].values)[0]
                            ax.plot(xx, r_.val_nrmse, mk, ms=9 if mk == "*" else 6, color=c, label=lab, mfc="none" if mk != "*" else c)
                    ax.set_title(p, fontsize=8)
                for ax in axs.ravel()[len(ps):]:
                    ax.axis("off")
                axs[0][0].set_ylabel("validation N-RMSE"); axs[0][0].legend(fontsize=6)
                fig.suptitle(f"S{sc} {m}: validation error vs each setting (others held at their best)", fontsize=9)
                save(fig, f"fig19_sensitivity_S{sc}_{m}.png")
            for p in ("lr", "wd", "epochs", "batch"):
                for sc in scs:
                    g = cv[(cv.scenario == sc) & (cv.parameter == p)]
                    if g.model.nunique() < 2:
                        continue
                    fig, ax = plt.subplots(figsize=(8, 4.5))
                    for m, q in g.groupby("model"):
                        q = q.sort_values("value_num")
                        base = np.nanmin(q.val_nrmse.replace(np.inf, np.nan))
                        ax.plot(q.value_num, q.val_nrmse_smoothed / base, "-o", ms=2, color=col(m), lw=2 if m.startswith("RSMix-H") else 1, label=m)
                        fz = q[q.is_final]
                        ax.plot(fz.value_num, fz.val_nrmse_smoothed / base, "*", ms=10, color=col(m))
                    if p in ("lr", "wd", "batch"):
                        ax.set_xscale("log")
                    ax.set_ylim(0.98, min(2.0, ax.get_ylim()[1])); ax.set_xlabel(p)
                    ax.set_ylabel("validation error / each model's best (1 = best)")
                    ax.set_title(f"S{sc}: sensitivity to {p} for every tuned model (star = chosen)"); ax.legend(fontsize=6, ncol=3)
                    save(fig, f"fig20_{p}_all_models_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  sensitivity figures skipped: {_e}")
    try:
        ts = T.get("tuning_summary")
        if ts is not None and ts.tuned.any():
            for sc in scs:
                g = ts[(ts.scenario == sc) & ts.tuned]
                if not len(g):
                    continue
                fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(g)), 4))
                dv = []
                for m in g.model:
                    r_ = results[(sc, m)]
                    t_ = r_["trials"]
                    dv.append(t_.val_nrmse.iloc[0] if t_ is not None and len(t_) else np.nan)
                x = np.arange(len(g)); w_ = 0.27
                ax.bar(x - w_, dv, w_, label="default setting", color="#C9D6E3")
                ax.bar(x, g.optuna_val, w_, label=f"after Optuna ({A.trials} trials)", color="#F2A541")
                ax.bar(x + w_, g.final_val, w_, label="after fine sweep (final)", color="#E4572E")
                ax.set_xticks(x, g.model, rotation=40, ha="right"); ax.set_ylabel("validation N-RMSE")
                ax.set_title(f"S{sc}: what tuning gained (validation days only)"); ax.legend(fontsize=7)
                save(fig, f"fig21_tuning_gain_S{sc}.png")
    except Exception as _e:
        plt.close("all"); log(f"  tuning-gain figure skipped: {_e}")
    log(f"figures -> {F}")


# ============================================================================ parallel workers
_WD = None


def _capture_output(tag):
    """without a console (pythonw) print() output and tracebacks would be lost: send them to files"""
    if sys.stdout is None or sys.stderr is None:
        d = os.path.join(A.out, "process_logs")
        os.makedirs(d, exist_ok=True)
        f = open(os.path.join(d, f"{tag}_{os.getpid()}.txt"), "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f


def _worker_init(args_dict, threads):
    global A, _WD
    A = argparse.Namespace(**args_dict)
    _capture_output("worker")
    # 19 Nov: BENCH_THREADS caps CPU threads for CPU-only side runs (keeps total CPU under 90%)
    torch.set_num_threads(int(os.environ.get("BENCH_THREADS", threads)))
    if torch.cuda.is_available():
        # equal GPU-memory share per worker (added 18 Nov): without a cap Windows spills the overflow
        # into system RAM ("sysmem fallback"), which filled the RAM and destabilised the GPU
        # 19 Nov: BENCH_GPU_FRAC lets a short side run on the GPU take a fixed smaller share
        frac = float(os.environ.get("BENCH_GPU_FRAC", min(0.9, 0.92 / max(1, int(A.jobs)))))
        torch.cuda.set_per_process_memory_fraction(frac)
    _WD = Data(A)


def _worker_run(sc, m):
    import traceback
    t0 = time.time()
    try:
        run_method(_WD, sc, m)
        return sc, m, None, time.time() - t0
    except Exception as e:
        return sc, m, f"{e}\n{traceback.format_exc()[-600:]}", time.time() - t0


def run_parallel(D):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    weight = lambda m: (0 if m.startswith(("RSMix", "PRS")) else 1 if m in ("PatchTST-lite", "TiDE", "TSMixer", "ANN", "BRAID") else
                        2 if m in ("XGBoost", "RF", "LightGBM") else 3)
    todo = [(sc, m) for sc in A.scenarios for m in A.models if not os.path.exists(cache_path(sc, m))]
    todo.sort(key=lambda t: (weight(t[1]), t[0]))
    if not todo:
        return
    threads = max(1, (os.cpu_count() or 2) // A.jobs)
    log(f"running {len(todo)} (scenario, method) jobs on {A.jobs} parallel processes x {threads} threads")
    # max_tasks_per_child=1: every (scenario, method) job gets a fresh process, so GPU state left
    # broken by one job (or memory it never gave back) can never affect another job
    with ProcessPoolExecutor(A.jobs, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                             initargs=(vars(A), threads), max_tasks_per_child=1) as ex:
        futs = [ex.submit(_worker_run, sc, m) for sc, m in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            sc, m, err, secs = fu.result()
            log(f"  [{k}/{len(todo)}] S{sc} {m} " + ("finished" if err is None else f"FAILED - {err}") + f" ({secs / 60:.1f} min)")


# ============================================================================ entry point
def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--target", required=True)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--out", default="bench_results")
    ap.add_argument("--models", nargs="+", default=ALL_METHODS)
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--trials", type=int, default=100, help="Optuna trials per method and scenario")
    ap.add_argument("--sweep_points", type=int, default=12, help="points per setting in the fine one-at-a-time sweep (0 = no sweep)")
    ap.add_argument("--sweep_margin", type=float, default=0.01, help="a sweep value must beat the current one by this share")
    ap.add_argument("--tune", choices=["all", "external", "none"], default="all",
                    help="all = every trainable method incl. RSMix family; external = only AR/RF/XGB/LGBM/ANN/TiDE/TSMixer")
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--val_days", type=int, default=14)
    ap.add_argument("--cov_mode", choices=["future", "past", "planned"], default="future",
                    help="planned (23 Nov): forecast-day drivers measured, except --planned_lag columns (yesterday's); "
                         "external models only")
    ap.add_argument("--planned_lag", nargs="+", default=["P_node_mean"],
                    help="driver columns taken from the previous day in planned mode")
    ap.add_argument("--refit_days", type=int, default=14)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--rsmix_epochs", type=int, default=100)
    ap.add_argument("--no_tune_rsmix", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=0, help="methods run in parallel processes (0 = auto: cores/4, at most 6)")
    ap.add_argument("--keep", nargs="*", default=None,
                    help="archives: extra series to read (patterns); default: power, fans, workload, cooling, weather")
    ap.add_argument("--archive_match", nargs="*", default=None, help='archives: only files matching, e.g. "*.tar"')
    A = ap.parse_args()
    if A.quick:
        A.trials, A.seeds, A.rsmix_epochs, A.stride, A.sweep_points = 3, [0], 3, 16, 3
    if A.no_tune_rsmix:
        A.tune = "external"
    A.models = list(dict.fromkeys("RSMix-H" if m == "RSMix-H-tuned" else m for m in A.models))
    for mod, meth in (("statsforecast.models", "AutoARIMA"), ("xgboost", "XGBoost"), ("xgboost", "BRAID"), ("lightgbm", "LightGBM"),
                      ("sklearn.ensemble", "RF")):
        if meth not in A.models:
            continue
        try:
            __import__(mod)
        except Exception as e:
            A.models.remove(meth)
            print(f"{meth} skipped: cannot load {mod} ({type(e).__name__}: {str(e)[:90]})")
    if A.jobs <= 0:
        A.jobs = max(1, min(6, (os.cpu_count() or 4) // 4))
    os.makedirs(os.path.join(A.out, "cache"), exist_ok=True)
    _capture_output("main")
    t0 = time.time()
    log("=" * 70)
    log(f"benchmark_all: {A.file} target {A.target}; methods {A.models}; scenarios {A.scenarios}; seeds {A.seeds}; "
        f"trials {A.trials}; sweep points {A.sweep_points}; tune {A.tune}; parallel jobs {A.jobs}; device {DEV}")
    if os.path.isdir(A.file):
        A.file, A.target = build_from_archives(A.file)
    else:
        A.target = resolve_target(A.file, A.target)
    D = Data(A)
    if A.jobs >= 1 and A.tune != "none":   # 18 Nov: also 1 job -> a fresh process per job (no GPU memory carried over)
        run_parallel(D)
    else:
        torch.set_num_threads(os.cpu_count() or 1)
        if torch.cuda.is_available():
            # one job at a time: the whole GPU (90%) per job; larger settings fail as out-of-memory
            # (= infeasible) instead of spilling into system RAM (added 18 Nov)
            torch.cuda.set_per_process_memory_fraction(0.9)
    if torch.cuda.is_available():   # 18 Nov: a job still missing here runs in this process -> same 90% GPU budget
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("BENCH_GPU_FRAC", 0.9)))
    results = {}
    for sc in A.scenarios:
        L, ext, C, nk = D.scenario(sc)
        log(f"--- Scenario S{sc}: history {L} steps, drivers {D.drivers}" + (" + calendar" if ext else ""))
        for m in A.models:
            try:
                results[(sc, m)] = run_method(D, sc, m)
            except Exception as e:
                import traceback
                log(f"  S{sc} {m}: FAILED - {e}\n{traceback.format_exc()[-600:]}")
    T = summarise(D, results)
    T.update(data_tables(D))
    tdir = os.path.join(A.out, "tables")
    os.makedirs(tdir, exist_ok=True)
    for k, v in T.items():
        v.to_csv(os.path.join(tdir, f"{k}.csv"), index=False)
    try:
        with pd.ExcelWriter(os.path.join(A.out, "all_tables.xlsx")) as xw:
            for k, v in T.items():
                v.to_excel(xw, sheet_name=k[:31], index=False)
        log(f"tables -> {tdir} and all_tables.xlsx")
    except Exception as e:
        log(f"tables -> {tdir} (CSV only; Excel file not written: {str(e)[:80]})")
    try:
        plots(D, T, results)
    except Exception as e:
        log(f"figures not made: {str(e)[:150]}")
    S = T["results_summary"]
    for sc in A.scenarios:
        s = S[S.scenario == sc][["model", "val_nrmse", "test_nrmse", "test_sd_seeds", "mae_C", "fit_min", "tune_min"]]
        log(f"\nS{sc} results (sorted by test N-RMSE):\n" + s.round(4).to_string(index=False))
    log(f"DONE in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
