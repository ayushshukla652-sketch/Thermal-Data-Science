"""
RSMix - Relaxation-Spectrum Mixture forecaster  (final single-file research code)
===========================================================================
ONE file that (1) forecasts any CSV/Excel time series automatically and
(2) produces paper-ready, statistically tested comparisons.

THE METHOD
----------
RSMix averages, with EQUAL weights, three kinds of experts:
  * linear "pattern" experts on nested lookbacks (e.g. 1, 2, 4, 7 days),
    each with its own instance normalisation
  * a seasonal-naive expert ("repeat yesterday", no parameters)
  * the PASSIVE RELAXATION-SPECTRUM (PRS) physics expert  <- the novel part
A small head adds non-crossing P10 / P90 bands around the P50 forecast
(pinball loss). A learned router was tested and did worse than the equal
average; it is kept only as the ablation "RSMix".

The PRS expert: for a passive (dissipative) system every relaxation function
is completely monotone, i.e. by Bernstein's theorem a POSITIVE mixture of
decaying exponentials. The PRS expert forecasts
    y(t+h) = e_t + R(h)(y_t - e_t) + sum_tau G(h-tau+1) v(tau) + seasonal echo
    R(h) = sum_g pi_g exp(-lambda_g h),  pi on the simplex,  G = 1 - R
with spectrum pi, equilibrium e_t and driver gains produced per window by a
small hyper-network. Guarantees: stable, overshoot-free relaxation,
superposition in the drivers, readable time constants.

MODELS (--models)
-----------------
  baselines : SeasonalNaive, RLinear, DLinear, PatchTST-lite (reference only)
  ours      : RSMix-uniform (main model), PRS-only (physics alone),
              RSMix-H (per-horizon expert weights + soft guard on the physics
              forecast, tanh by default),
              RSMix-F (adds a closed-form Fourier / harmonic expert with daily
              and weekly harmonics), Fourier-only (that expert alone)
  ablations : RSMix-noPRS (no physics expert), RSMix (learned router)

PROTOCOLS (--protocol)
----------------------
  auto    any CSV/Excel: detects time column, varying parameters, target,
          seasonality; chronological 70/10/20 split; writes a forecast
  ett     standard ETT split (12/4/4 months), comparable to papers
  kula    exact replica of the Kula / tuned-benchmark evaluation on
          prob1.csv: S1-S3, daily midnight forecasts, 14-day validation,
          53 test days, daily warm-start retraining, paired t-tests;
          --cov_mode future (benchmark) or past (realistic)
  ilager  Melbourne D1 / D2: per server, 10-min data, realistic drivers,
          last 30% of days as test, weekly retraining, implausible target
          readings removed
Scaling and normalisation always use training data only.

SETTINGS
--------
  --act gelu|tanh  --depth N  --hid N  --lr X  --epochs N  (small networks)
  --tune N [--tune_robust]   Optuna search on validation only (kula);
      robust mode: separate early-stopping days, trials scored with daily
      retraining, 2 seeds per trial
  --seeds ...  --max_threads N  --max_workers N  --out DIR

USAGE
-----
  python rsmix.py data.xlsx
  python rsmix.py prob1.csv --protocol kula --seeds 0 1 2 3 4
  python rsmix.py prob1.csv --protocol kula --cov_mode past
  python rsmix.py prob1.csv --protocol kula --tune 200 --tune_robust
  python rsmix.py dataset1_combined.csv --protocol ilager --act tanh --epochs 15
Requires Python 3.9+, PyTorch, pandas, numpy, scipy (optuna for --tune).
"""
import os, sys, math, time, json, argparse, warnings


def _usable_cores():
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    try:
        import psutil
        n = min(n, psutil.cpu_count(logical=False) or n)
    except Exception:
        pass
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(p))))
    except Exception:
        pass
    return max(1, n)


_THREADS = int(os.environ.get("RSMIX_THREADS", "0")) or _usable_cores()
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[_v] = str(_THREADS)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
warnings.filterwarnings("ignore", category=UserWarning)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_table(path, sheet=0):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    if ext in (".tsv",):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path, sep=None, engine="python")


def inspect_first_column(df, log):
    col = df.columns[0]
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        parsed = s
    else:
        parsed = None
        if not pd.api.types.is_numeric_dtype(s):


            best = None
            for dayfirst in (False, True):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        p = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
                    except (TypeError, ValueError):
                        p = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
                ok = p.notna().mean()
                order = (p.dropna().diff().dropna() > pd.Timedelta(0)).mean() if ok > 0 else 0
                cand = (ok, order, p)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            if best[0] >= 0.9:
                parsed = best[2]
    if parsed is not None:
        log(f"First column '{col}': date/time index "
            f"({parsed.min()} -> {parsed.max()})")
        return "time", col, parsed
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9 and num.dropna().is_monotonic_increasing:
        log(f"First column '{col}': increasing numeric step index")
        return "step", col, num
    log(f"First column '{col}': not a time index -> treated as an ID, row order used as time")
    return "none", col, None


def regularise_time(df, tcol, log, max_gap_frac=0.2):
    df = df.sort_values(tcol).drop_duplicates(subset=tcol, keep="last")
    diffs = df[tcol].diff().dropna()
    if diffs.empty:
        return df, None
    step = diffs.mode().iloc[0]
    full = pd.date_range(df[tcol].iloc[0], df[tcol].iloc[-1], freq=step)
    missing = len(full) - len(df)
    log(f"Detected sampling step: {step}  ({len(df)} rows, {max(missing, 0)} missing time steps)")
    if 0 < missing <= max_gap_frac * len(full):
        df = df.set_index(tcol).reindex(full)
        num = df.select_dtypes("number").columns
        df[num] = df[num].interpolate(limit_direction="both")
        df = df.ffill().bfill().rename_axis(tcol).reset_index()
        log(f"Filled {missing} missing steps by interpolation")
    elif missing > max_gap_frac * len(full):
        log("WARNING: many missing steps; series kept as-is (irregular sampling)")
    return df, step


def profile_columns(df, skip, log, max_missing=0.4, max_cats=10):
    """Return numeric covariate frame of VARYING parameters + a drop report."""
    keep, report = {}, []
    n = len(df)
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        if s.isna().mean() > max_missing:
            report.append((c, f"{s.isna().mean():.0%} missing")); continue
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() > 0.95:
            num = num.interpolate(limit_direction="both")
            if num.std() < 1e-12 or num.nunique() <= 1:
                report.append((c, "constant")); continue
            if num.value_counts(normalize=True).iloc[0] > 0.98:
                report.append((c, "near-constant (>98% one value)")); continue
            d = num.diff().dropna()
            is_int = np.allclose(num, np.round(num))
            if is_int and num.nunique() == n and (d > 0).all() and (d == 1).mean() > 0.9:
                report.append((c, "row counter / ID")); continue
            keep[c] = num.astype(np.float32)
        else:
            k = s.nunique()
            if 1 < k <= max_cats:
                for lev in s.dropna().unique():
                    keep[f"{c}={lev}"] = (s == lev).astype(np.float32)
                report.append((c, f"categorical -> {k} one-hot columns"))
            else:
                report.append((c, f"text with {k} distinct values"))
    X = pd.DataFrame(keep)

    cols = list(X.columns)
    dropped = set()
    if len(cols) > 1:
        corr = X.corr().abs().to_numpy()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if cols[i] not in dropped and cols[j] not in dropped and corr[i, j] > 0.9999:
                    dropped.add(cols[j]); report.append((cols[j], f"duplicate of '{cols[i]}'"))
    X = X.drop(columns=list(dropped))
    log(f"Varying parameters found ({X.shape[1]}): {list(X.columns)}")
    for c, why in report:
        log(f"  - '{c}': {why}")
    return X


def detect_period(y, max_period, log, step=None):
    """Seasonal period from the autocorrelation of the series after removing
    its slow trend (long centred moving average). If the sampling step is
    known, a peak within 10% of a natural cycle (hour, day, week, year) is
    snapped onto it, e.g. 94 -> 96 for 15-minute data with a daily cycle."""
    n = len(y)
    w = int(min(max(3 * max_period, 50), n // 4)) | 1
    trend = pd.Series(y).rolling(w, center=True, min_periods=1).mean().to_numpy()
    r = y - trend
    r = (r - r.mean()) / (r.std() + 1e-12)
    f = np.fft.rfft(r, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / n
    lo, hi = 4, min(max_period, n // 3)
    if hi <= lo:
        return 1
    seg = acf[lo:hi]
    peaks = [i + lo for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        log("No clear seasonality found; period set to 1")
        return 1
    best = max(peaks, key=lambda i: acf[i])
    if acf[best] < 0.1:
        log(f"Weak seasonality (acf {acf[best]:.2f}); period set to 1")
        return 1
    if step is not None:
        for cyc in ["1h", "1D", "7D", "365D"]:
            k = pd.Timedelta(cyc) / step
            if k >= 2 and abs(best - k) <= 0.1 * k and int(round(k)) < n // 3:
                if int(round(k)) != best:
                    log(f"Autocorrelation peak {best} snapped to the natural {cyc} cycle")
                best = int(round(k))
                break
    log(f"Detected seasonal period: {best} steps (autocorrelation {acf[best]:.2f})")
    return best


def calendar_features(t):
    t = pd.to_datetime(t)
    h = t.dt.hour + t.dt.minute / 60
    out = {}
    if t.dt.hour.nunique() > 1 or t.dt.minute.nunique() > 1:
        out["hod_sin"], out["hod_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    if t.dt.dayofweek.nunique() > 1:
        d = t.dt.dayofweek
        out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)
    if t.dt.dayofyear.nunique() > 31:
        y = t.dt.dayofyear
        out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * y / 365.25), np.cos(2 * np.pi * y / 365.25)
    return pd.DataFrame(out).astype(np.float32)


def revin(w):
    mu, sd = w.mean(1, keepdim=True), w.std(1, keepdim=True) + 1e-5
    return (w - mu) / sd, mu, sd


class SeasonalNaive(nn.Module):
    def __init__(s, L, H, P, **k):
        super().__init__(); s.register_buffer("idx", L - P + torch.arange(H) % P)
        s.dummy = nn.Parameter(torch.zeros(1))
    def forward(s, y, x, fx):
        return (y[:, s.idx] + 0 * s.dummy).unsqueeze(-1).repeat(1, 1, 3)


class RLinear(nn.Module):
    def __init__(s, L, H, P, **k):
        super().__init__(); s.lin = nn.Linear(L, H)
    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        return (s.lin(z) * sd + mu).unsqueeze(-1).repeat(1, 1, 3)


class DLinear(nn.Module):
    def __init__(s, L, H, P, **k):
        super().__init__(); s.ls, s.lt, s.k = nn.Linear(L, H), nn.Linear(L, H), 25
    def forward(s, y, x, fx):
        p = (s.k - 1) // 2
        yp = torch.cat([y[:, :1].repeat(1, p), y, y[:, -1:].repeat(1, p)], 1)
        tr = F.avg_pool1d(yp.unsqueeze(1), s.k, 1).squeeze(1)
        return (s.ls(y - tr) + s.lt(tr)).unsqueeze(-1).repeat(1, 1, 3)


class HyMix(nn.Module):
    """Content-routed mixture: nested-lookback linear experts + seasonal-naive
    expert + hyper-network driver-relaxation core. Outputs P10/P50/P90."""
    def __init__(s, L, H, P, n_cov=0, subs=None, hid=32, use_drivers=True, **k):
        super().__init__()
        s.L, s.H, s.P = L, H, max(P, 1)
        s.subs = subs or [L]
        s.experts = nn.ModuleList([nn.Linear(l, H) for l in s.subs])
        s.use_drivers = use_drivers and n_cov > 0
        s.pool = max(1, L // 32)
        nf = L // s.pool + 3
        if s.use_drivers:
            s.n_cov = n_cov
            s.hyper = nn.Sequential(nn.Linear(nf + 2 * n_cov, hid), nn.GELU(),
                                    nn.Linear(hid, 2 + n_cov))
        n_exp = len(s.subs) + 1 + int(s.use_drivers)
        s.router = nn.Sequential(nn.Linear(nf, hid), nn.GELU(), nn.Linear(hid, n_exp))
        s.spread = nn.Sequential(nn.Linear(nf, hid), nn.GELU(), nn.Linear(hid, 2 * H))
        s.register_buffer("sidx", L - s.P + torch.arange(H) % s.P)

    def feats(s, z, sd):
        return torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1),
                          z[:, -1:], z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0,
                          sd.log()], 1)

    def driver_core(s, z, x, fx, f):
        raw = s.hyper(torch.cat([f, x[:, -s.P:].mean(1), x[:, -1]], 1))
        c = torch.sigmoid(raw[:, :1]).clamp(1e-4, 1 - 1e-4)
        b, w = raw[:, 1:2], raw[:, 2:]


        du = fx - x[:, -s.P:].mean(1, keepdim=True)
        eq = b + (du * w.unsqueeze(1)).sum(-1)
        v = (1 - c) * eq
        v = torch.cat([v[:, :1] + c * z[:, -1:], v[:, 1:]], 1)
        p, d = c, 1
        while d < s.H:
            v = torch.cat([v[:, :d], v[:, d:] + p * v[:, :-d]], 1)
            p, d = p * p, d * 2
        return v

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = s.feats(z, sd)
        outs = []
        for l, lin in zip(s.subs, s.experts):
            zw, m2, s2 = revin(y[:, -l:])
            outs.append(((lin(zw) * s2 + m2) - mu) / sd)
        outs.append(z[:, s.sidx])
        if s.use_drivers:
            outs.append(s.driver_core(z, x, fx, f))
        E = torch.stack(outs, 1)
        wts = torch.softmax(s.router(f), 1).unsqueeze(-1)
        med = (wts * E).sum(1)
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([med - sp[:, 0], med, med + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


def mlp(n_in, hid, n_out, depth=1, act="gelu"):
    """Small fully-connected network: `depth` hidden layers of `hid` neurons,
    activation GELU or tanh."""
    A = {"gelu": nn.GELU, "tanh": nn.Tanh}[act]
    layers, d = [], n_in
    for _ in range(max(1, depth)):
        layers += [nn.Linear(d, hid), A()]
        d = hid
    return nn.Sequential(*layers, nn.Linear(d, n_out))


class PRSF(nn.Module):
    """Passive Relaxation-Spectrum Forecaster (mathematically constrained,
    no free-form neural mapping from history to future).

    Model of a linear passive (dissipative) system:
      y(t+h) = e_t + R(h) (y_t - e_t)                         current deviation decays
             + sum_{tau=1..h} G(h-tau+1) v(tau)                 future driver changes
             + gamma * S(h) * cyc[h mod P]                      damped seasonal echo
      e_t    = b + sum_j beta_j (u_j(t) - recent mean u_j)      equilibrium
      v(tau) = sum_j beta_j (u_j(t+tau) - u_j(t+tau-1))         driver steps
      R(h)   = sum_g pi_g exp(-lambda_g h),  pi in simplex     relaxation function
      G(h)   = 1 - R(h)                                         step response
      S(h)   = sum_g rho_g exp(-lambda_g h), rho in simplex
    By Bernstein's theorem R and S are completely monotone (positive mixtures
    of decaying exponentials = a positive relaxation spectrum), so every
    forecast is stable, overshoot-free and obeys superposition, as passive
    physical systems (e.g. RC thermal networks) must. Spectrum weights,
    gains, equilibrium and seasonal gain are produced per window by a small
    hyper-network. Complexity O(H^2) per window, independent of lookback L.
    """
    def __init__(s, L, H, P, n_cov=0, hid=32, n_grid=12, act="gelu", depth=1, **k):
        super().__init__()
        s.L, s.H, s.P, s.J = L, H, max(P, 1), n_cov
        s.pool = max(1, L // 32)
        nf = L // s.pool + 3
        s.hyper = mlp(nf + 2 * n_cov, hid, 2 * n_grid + 2 + n_cov, depth, act)
        s.spread = mlp(nf, hid, 2 * H, depth, act)
        lam = torch.logspace(math.log10(1 / (4 * H)), math.log10(2.0), n_grid)
        m = torch.arange(H + 1, dtype=torch.float32)
        s.register_buffer("E", torch.exp(-lam.view(-1, 1) * m.view(1, -1)))
        hh, tt = torch.meshgrid(torch.arange(1, H + 1), torch.arange(1, H + 1), indexing="ij")
        s.register_buffer("tidx", (hh - tt + 1).clamp(min=0))
        s.register_buffer("tmask", (tt <= hh).float())
        s.register_buffer("sidx", L - s.P + torch.arange(H) % s.P)
        s.G = n_grid

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1), z[:, -1:],
                       z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0,
                       sd.log()], 1)
        hin = torch.cat([f, x[:, -s.P:].mean(1), x[:, -1]], 1) if s.J else f
        raw = s.hyper(hin)
        G = s.G
        pi = torch.softmax(raw[:, :G], 1)
        rho = torch.softmax(raw[:, G:2 * G], 1)
        b, gam = raw[:, 2 * G:2 * G + 1], raw[:, 2 * G + 1:2 * G + 2]
        R = pi @ s.E
        Sx = rho @ s.E
        h = slice(1, s.H + 1)
        out = b + R[:, h] * (z[:, -1:] - b)
        if s.J:
            beta = raw[:, 2 * G + 2:]
            ubar = x[:, -s.P:].mean(1)
            e_shift = ((x[:, -1] - ubar) * beta).sum(1, keepdim=True)
            out = out + (1 - R[:, h]) * e_shift
            steps = torch.cat([x[:, -1:], fx], 1).diff(dim=1)
            v = (steps * beta.unsqueeze(1)).sum(-1)
            T = (1 - R[:, s.tidx]) * s.tmask
            out = out + torch.bmm(T, v.unsqueeze(-1)).squeeze(-1)
        if s.P > 1:
            cyc = z[:, -s.P:] - z[:, -s.P:].mean(1, keepdim=True)
            idx = torch.arange(s.H, device=z.device) % s.P
            out = out + gam * Sx[:, h] * cyc[:, idx]
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([out - sp[:, 0], out, out + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class Windows:
    def __init__(s, y, X, lo, hi, L, H, P):
        s.y = torch.tensor(y, device=DEVICE); s.X = torch.tensor(X, device=DEVICE)
        s.L, s.H, s.P = L, H, P
        s.starts = torch.arange(max(lo, L), hi - H + 1, device=DEVICE)
        s.pi, s.fi = torch.arange(-L, 0, device=DEVICE), torch.arange(H, device=DEVICE)

        lag = P if P >= H else P * math.ceil(H / P)
        s.fdi = s.fi - lag
    def __len__(s):
        return len(s.starts)
    def get(s, idx):
        st = s.starts[idx].unsqueeze(1)
        return s.y[st + s.pi], s.X[st + s.pi], s.X[st + s.fdi], s.y[st + s.fi]


_QS_CACHE = {}


def pinball(q, y, qs=(0.1, 0.5, 0.9)):
    # the quantile tensor is cached per device: creating it on every call is a
    # host->device copy, which is not allowed inside a CUDA graph capture
    t = _QS_CACHE.get((q.device, qs))
    if t is None:
        t = _QS_CACHE[(q.device, qs)] = torch.tensor(qs, device=q.device).view(1, 1, -1)
    e = y.unsqueeze(-1) - q
    return torch.maximum(t * e, (t - 1) * e).mean()


# ---------------------------------------------------------------- CUDA-graph training step
# The models are tiny, so one plain training step is several hundred microscopic GPU
# kernels and the time goes into launching them, not computing (measured: ~14-22 ms per
# step regardless of batch size). A CUDA graph records the whole step once and replays it
# as a single launch (measured: 0.8-2 ms). Same arithmetic, same order of updates.
# RSMIX_GRAPHS=0 switches back to the plain loop.
USE_GRAPHS = os.environ.get("RSMIX_GRAPHS", "1") == "1"
# RSMIX_COMPILE=1 additionally fuses the forward+backward of the full-size batch with
# torch.compile (needs Triton, i.e. Linux / WSL): several hundred tiny kernels become a few
# dozen larger ones (measured: another 4-7x per step). Loss and gradients are unchanged
# (relative gradient difference ~1e-7). Off by default.
USE_COMPILE = os.environ.get("RSMIX_COMPILE", "0") == "1"
if USE_COMPILE:
    import torch._dynamo
    for _k in ("recompile_limit", "cache_size_limit"):
        if hasattr(torch._dynamo.config, _k):
            setattr(torch._dynamo.config, _k, 64)


def make_adamw(params, lr, wd):
    """AdamW whose step counter lives on the GPU (needed for graph capture)"""
    cap = USE_GRAPHS and DEVICE.type == "cuda"
    kw = dict(fused=True) if (cap and USE_COMPILE) else {}
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=cap, **kw)


class GraphCaptureError(RuntimeError):
    """the GPU state of this process can no longer be trusted: the job must stop"""


class GraphStep:
    """One optimizer step: loss_fn(batch) -> backward -> clip grad norm 1.0 -> opt.step().
    For batches of size `bs` it is captured as a CUDA graph after WARM normal steps (which
    count as real training steps) and replayed from then on; batches of another size
    (the last, partial batch of an epoch) and CPU runs use the plain step."""
    WARM = 3

    def __init__(s, params, opt, loss_fn, bs, device):
        s.params, s.opt, s.loss_fn, s.bs = list(params), opt, loss_fn, bs
        s.on = USE_GRAPHS and device.type == "cuda"
        s.graph, s.n = None, 0
        s.loss_full = loss_fn       # used for full-size batches (warm-up + capture)
        if s.on:
            s.buf = None
            s.stream = torch.cuda.Stream(device)
            if USE_COMPILE:
                # each trial is a new model: drop code compiled for earlier ones (bounded memory,
                # never hits the recompile limit, which would silently fall back to slow code)
                torch._dynamo.reset()
                s.loss_full = torch.compile(loss_fn, dynamic=False)

    def _plain(s, batch, fn=None):
        s.opt.zero_grad(set_to_none=True)
        (fn or s.loss_fn)(batch).backward()
        nn.utils.clip_grad_norm_(s.params, 1.0)
        s.opt.step()

    def __call__(s, batch):
        if not s.on or len(batch) != s.bs:
            return s._plain(batch)
        if s.buf is None:
            s.buf = torch.empty_like(batch)
        s.buf.copy_(batch)
        if s.graph is not None:
            s.graph.replay()
            return
        if s.n < s.WARM:
            s.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s.stream):
                try:
                    s._plain(s.buf, s.loss_full)
                except Exception as e:
                    if s.loss_full is s.loss_fn:
                        raise
                    print(f"[GraphStep] torch.compile failed ({type(e).__name__}: {str(e)[:120]}); "
                          f"continuing without it", flush=True)
                    s.loss_full = s.loss_fn
                    s._plain(s.buf)
            torch.cuda.current_stream().wait_stream(s.stream)
            s.n += 1
            return
        g = torch.cuda.CUDAGraph()
        s.opt.zero_grad(set_to_none=True)
        try:
            with torch.cuda.graph(g):
                s.loss_full(s.buf).backward()
                nn.utils.clip_grad_norm_(s.params, 1.0)
                s.opt.step()
        except Exception as e:
            # A failed capture leaves the CUDA random-number generator of this process in a broken
            # state (every later dropout/randperm raises "Offset increment outside graph capture"),
            # so carrying on would silently ruin every later trial. Stop the job instead; each job
            # runs in a fresh process (benchmark_all run_parallel), so the next one starts clean.
            raise GraphCaptureError(f"CUDA graph capture failed: {type(e).__name__}: {str(e)[:300]}") from e
        s.graph = g
        g.replay()          # capturing does not execute anything: run this step for real


def fit(model, tr, va, epochs=100, patience=8, lr=1e-3):
    if not any(p.requires_grad for p in model.parameters() if p.numel() > 1):
        return model
    bs = int(min(512, max(32, 2 ** int(math.log2(max(32, len(tr) // 30))))))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, bad, state = float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), device=DEVICE)
        for i in range(0, len(perm), bs):
            yb, xb, fxb, tb = tr.get(perm[i:i + bs])
            loss = pinball(model(yb, xb, fxb), tb)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = score(model, va)["MAE"]
        sched.step(v)
        if v < best - 1e-7:
            best, bad = v, 0
            state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if state:
        model.load_state_dict(state)
    return model


@torch.inference_mode()
def predict(model, ds):
    model.eval()
    Q, Y = [], []
    for i in range(0, len(ds), 1024):
        yb, xb, fxb, tb = ds.get(torch.arange(i, min(i + 1024, len(ds)), device=DEVICE))
        Q.append(model(yb, xb, fxb)); Y.append(tb)
    return torch.cat(Q).cpu().numpy(), torch.cat(Y).cpu().numpy()


def aci_coverage(q90, y, target=0.9, gamma=0.05):
    """Adaptive conformal calibration of P90, one offset per horizon step,
    walking forward through test windows in time order. A window's outcome is
    only fully known H steps later, so the update uses the window issued
    H steps ago (no look-ahead)."""
    n, H = y.shape
    off, hits, miss = np.zeros(H), np.zeros((n, H)), np.zeros((n, H))
    for t in range(n):
        miss[t] = y[t] > q90[t] + off
        hits[t] = 1 - miss[t]
        if t >= H:
            off += gamma * (miss[t - H] - (1 - target))
    return float(hits.mean())


def score(model, ds, full=False):
    q, y = predict(model, ds)
    out = {"MAE": float(np.abs(q[..., 1] - y).mean()),
           "MSE": float(((q[..., 1] - y) ** 2).mean())}
    if full:
        point_only = np.allclose(q[..., 0], q[..., 2])
        out["P10-P90 coverage"] = float("nan") if point_only else \
            float(((y >= q[..., 0]) & (y <= q[..., 2])).mean())
        out["P90 coverage (ACI)"] = float("nan") if point_only else aci_coverage(q[..., 2], y)
    return out


class RSMix(nn.Module):
    """Content-routed mixture of nested-lookback linear experts, a
    seasonal-naive expert and a passive relaxation-spectrum (PRS) expert."""
    def __init__(s, L, H, P, n_cov=0, subs=None, hid=32, use_prs=True, router=True, n_grid=12,
                 act="gelu", depth=1, **k):
        super().__init__()
        s.L, s.H, s.P = L, H, max(P, 1)
        s.subs = subs or [L]
        s.experts = nn.ModuleList([nn.Linear(l, H) for l in s.subs])
        s.use_prs, s.use_router = use_prs, router
        if use_prs:
            s.prs = PRSF(L, H, P, n_cov=n_cov, hid=hid, n_grid=n_grid, act=act, depth=depth)
        s.pool = max(1, L // 32)
        nf = L // s.pool + 3
        s.n_exp = len(s.subs) + 1 + int(use_prs)
        s.router = mlp(nf, hid, s.n_exp, depth, act)
        s.spread = mlp(nf, hid, 2 * H, depth, act)
        s.register_buffer("sidx", L - s.P + torch.arange(H) % s.P)
        s.last_weights = None

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1), z[:, -1:],
                       z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0,
                       sd.log()], 1)
        outs = []
        for l, lin in zip(s.subs, s.experts):
            zw, m2, s2 = revin(y[:, -l:])
            outs.append(((lin(zw) * s2 + m2) - mu) / sd)
        outs.append(z[:, s.sidx])
        if s.use_prs:
            outs.append((s.prs(y, x, fx)[..., 1] - mu) / sd)
        E = torch.stack(outs, 1)
        if s.use_router:
            w = torch.softmax(s.router(f), 1)
        else:
            w = torch.full((z.shape[0], s.n_exp), 1.0 / s.n_exp, device=z.device)
        s.last_weights = w.detach()
        med = (w.unsqueeze(-1) * E).sum(1)
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([med - sp[:, 0], med, med + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class RSMixH(RSMix):
    """RSMix-H: horizon-weighted, guarded hybrid.
    * the same experts as RSMix (nested linear, seasonal-naive, PRS physics)
    * ONE learned weight per expert per forecast step (softmax over experts),
      shared by all windows - so the mix can lean on physics for the first
      hours and on patterns later, without an input-dependent router
      (which overfitted); weights start equal, i.e. at plain RSMix
    * physics guard: the PRS forecast is softly limited to +/- `guard`
      window standard deviations, so a wild physics forecast cannot pull
      the average far (the failure seen on fast CPU data)"""
    def __init__(s, L, H, P, guard=4.0, **k):
        k.pop("router", None)
        super().__init__(L, H, P, router=False, **k)
        s.hw = nn.Parameter(torch.zeros(s.n_exp, H))
        s.guard = guard

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1), z[:, -1:],
                       z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0,
                       sd.log()], 1)
        outs = []
        for l, lin in zip(s.subs, s.experts):
            zw, m2, s2 = revin(y[:, -l:])
            outs.append(((lin(zw) * s2 + m2) - mu) / sd)
        outs.append(z[:, s.sidx])
        if s.use_prs:
            ph = (s.prs(y, x, fx)[..., 1] - mu) / sd
            outs.append(s.guard * torch.tanh(ph / s.guard))
        E = torch.stack(outs, 1)
        w = torch.softmax(s.hw, 0).unsqueeze(0)
        s.last_weights = w.mean(-1).expand(z.shape[0], -1).detach()
        med = (w * E).sum(1)
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([med - sp[:, 0], med, med + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class RSMixCPL(RSMixH):
    """RSMix-CPL: RSMix-H + a changepoint-posterior level (new model, Nov 2026).
    Motivation (level_premise_test.py): a flat forecast at a well-tracked level is already within
    2-6% of the best models, and the worst days are sudden level drops, after which window-mean
    models keep the old level. Two additions to RSMix-H:
    1. Level expert. Inside each input window, for every candidate run length r (a grid of
       4 ... L-1 steps, plus "no change in the window") the exact one-change fit is computed
       in closed form from cumulative sums:
          gain(r) = S1^2/n1 + S2^2/r - S^2/L        (squared error removed by a change r steps ago)
          logit(r) = beta * gain(r) / (2 sigma^2) - 0.5 log(r n1 / L) + prior(r)
       (Gaussian segments with flat priors on their means: the second term is the Occam factor
       from integrating the two means out; sigma^2 = half the mean squared 15-min difference;
       beta and prior(r) are learned). The posterior P(r | window) = softmax(logit) gives
          level = sum_r P(r) * mean(last r points)
       i.e. the Bayesian-online-changepoint level (Adams & MacKay 2007) restricted to at most
       one change per window, so it is O(L) per window, vectorised, and differentiable.
       The level expert forecasts this level flat for the next H steps.
    2. Change-aware weights. RSMix-H keeps one weight per expert and horizon (an input-driven
       router overfitted). Here the weights get ONE input-driven term:
          w(e, h) = softmax_e( hw[e, h] + cw[e, h] * p_recent )
       p_recent = P(a change within the last min(96, L/2) steps), so after a detected change the
       mix can move weight to the level expert. cw starts at 0, i.e. training starts from RSMix-H
       plus an equally weighted level expert."""
    def __init__(s, L, H, P, guard=4.0, **k):
        super().__init__(L, H, P, guard=guard, **k)
        r = [g for g in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512) if g < L]
        rl = torch.tensor(r, dtype=torch.float32)
        s.register_buffer("rl", rl)
        s.register_buffer("ri", torch.tensor([L - g - 1 for g in r]))     # cumsum index before the last r points
        s.register_buffer("occam", -0.5 * torch.log(rl * (L - rl) / L))
        s.register_buffer("recent", (rl <= min(96, L // 2)).float())
        prior = torch.zeros(len(r) + 1)
        prior[-1] = math.log(len(r)) + 1.0     # last entry = no change; without evidence P(no change) ~ 0.73
        s.cp_prior = nn.Parameter(prior)
        s.log_beta = nn.Parameter(torch.tensor(math.log(0.5)))
        s.n_exp += 1
        s.hw = nn.Parameter(torch.zeros(s.n_exp, H))
        s.cw = nn.Parameter(torch.zeros(s.n_exp, H))
        s.last_recent = None

    def cp_level(s, z):
        L = z.shape[1]
        S = torch.cumsum(z, 1)
        tot = S[:, -1:]
        s1 = S[:, s.ri]
        s2 = tot - s1
        gain = s1 ** 2 / (L - s.rl) + s2 ** 2 / s.rl - tot ** 2 / L
        d = z[:, 1:] - z[:, :-1]
        noise = (d ** 2).mean(1, keepdim=True) / 2 + 1e-3
        lg = torch.exp(s.log_beta) * gain / (2 * noise) + s.occam
        lg = torch.cat([lg, torch.zeros_like(tot)], 1) + s.cp_prior
        w = torch.softmax(lg, 1)
        means = torch.cat([s2 / s.rl, tot / L], 1)
        return (w * means).sum(1, keepdim=True), (w[:, :-1] * s.recent).sum(1, keepdim=True)

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1), z[:, -1:],
                       z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0,
                       sd.log()], 1)
        outs = []
        for l, lin in zip(s.subs, s.experts):
            zw, m2, s2 = revin(y[:, -l:])
            outs.append(((lin(zw) * s2 + m2) - mu) / sd)
        outs.append(z[:, s.sidx])
        if s.use_prs:
            ph = (s.prs(y, x, fx)[..., 1] - mu) / sd
            outs.append(s.guard * torch.tanh(ph / s.guard))
        level, recent = s.cp_level(z)
        outs.append(level.expand(-1, s.H))
        E = torch.stack(outs, 1)
        w = torch.softmax(s.hw.unsqueeze(0) + s.cw.unsqueeze(0) * recent.unsqueeze(-1), 1)
        s.last_weights = w.mean(-1).detach()
        s.last_recent = recent.detach()
        med = (w * E).sum(1)
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([med - sp[:, 0], med, med + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class FourierExpert(nn.Module):
    """Harmonic-regression expert: per window, least-squares fit of
    a0 + sum_k [a_k cos(2 pi k t / P) + b_k sin(2 pi k t / P)]  (daily, K harmonics)
    + weekly harmonics if the window covers >= 2 weeks... or 1 week,
    with a small ridge penalty, then the same waves are continued for H steps.
    No learned weights (closed-form fit), so it cannot overfit the training data."""
    def __init__(s, L, H, P, K=4, Kw=2, ridge=1e-2):
        super().__init__()
        t = torch.arange(-L, H, dtype=torch.float32)
        cols = [torch.ones_like(t)]
        for k in range(1, K + 1):
            cols += [torch.cos(2 * math.pi * k * t / P), torch.sin(2 * math.pi * k * t / P)]
        if L >= 7 * P:
            for k in range(1, Kw + 1):
                cols += [torch.cos(2 * math.pi * k * t / (7 * P)), torch.sin(2 * math.pi * k * t / (7 * P))]
        B = torch.stack(cols, 1)
        Bp, Bf = B[:L], B[L:]
        A = Bp.T @ Bp + ridge * L * torch.eye(B.shape[1])
        s.register_buffer("Wfit", Bf @ torch.linalg.solve(A, Bp.T))
    def forward(s, z):
        return z @ s.Wfit.T


class RSMixF(RSMix):
    """RSMix + Fourier expert (equal average)."""
    def __init__(s, L, H, P, **k):
        k.pop("router", None)
        super().__init__(L, H, P, router=False, **k)
        s.fourier = FourierExpert(L, H, max(P, 1))
        s.n_exp += 1
    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        f = torch.cat([F.avg_pool1d(z.unsqueeze(1), s.pool).squeeze(1), z[:, -1:],
                       z[:, -s.P:].std(1, keepdim=True) if s.P > 1 else z[:, -1:] * 0, sd.log()], 1)
        outs = []
        for l, lin in zip(s.subs, s.experts):
            zw, m2, s2 = revin(y[:, -l:])
            outs.append(((lin(zw) * s2 + m2) - mu) / sd)
        outs.append(z[:, s.sidx])
        if s.use_prs:
            outs.append((s.prs(y, x, fx)[..., 1] - mu) / sd)
        outs.append(s.fourier(z))
        E = torch.stack(outs, 1)
        w = torch.full((z.shape[0], s.n_exp), 1.0 / s.n_exp, device=z.device)
        s.last_weights = w.detach()
        med = (w.unsqueeze(-1) * E).sum(1)
        sp = F.softplus(s.spread(f)).view(-1, 2, s.H)
        q = torch.stack([med - sp[:, 0], med, med + sp[:, 1]], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class FourierOnly(nn.Module):
    """Fourier (harmonic regression) model: per forecast, a closed-form ridge fit of K daily
    (+ Kw weekly, if the history covers a week) harmonics to the history, continued for H steps.
    18 Nov: point forecast only (no spread head, so nothing is trained and every Optuna trial
    takes seconds); K, Kw and ridge are the tuned settings (benchmark_all.specs)."""
    def __init__(s, L, H, P, K=4, Kw=2, ridge=1e-2, **k):
        super().__init__()
        s.fourier = FourierExpert(L, H, max(P, 1), K=int(K), Kw=int(Kw), ridge=float(ridge)); s.H = H
    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        med = s.fourier(z)
        q = torch.stack([med, med, med], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class FourierLearned(nn.Module):
    """Trained Fourier forecaster (19 Nov). FITS-style (Xu et al., ICLR 2024) frequency-domain map,
    plus the forecast-day drivers:
      1. history z (RevIN-normalised, length L) -> rfft -> keep the lowest `cut` frequencies
         (K harmonics of the daily period P: cut = K * L / P + 1, a learned low-pass filter);
      2. ONE complex linear layer maps them to the frequencies of the extended signal (length L + H)
         - learned from all training windows by minimising the forecast error (pinball loss);
      3. irfft -> the last H steps are the forecast (initialised as the plain Fourier continuation,
         i.e. training starts from the closed-form Fourier model and improves on it);
      4. + a linear effect of the forecast-day drivers (relative to their last-day mean), start 0.
    Tiny (a few thousand parameters), so it also trains fast on the CPU."""
    def __init__(s, L, H, P, n_cov=0, K=3, **k):
        super().__init__()
        s.L, s.H, s.P, s.J = L, H, max(P, 1), n_cov
        f_day = L / s.P                                           # rfft index of the daily cycle
        s.cut = int(min(L // 2 + 1, round(int(K) * f_day) + 1))
        n_out = L + H
        s.out_cut = int(min(n_out // 2 + 1, math.ceil(s.cut * n_out / L)))
        Wr = torch.zeros(s.cut, s.out_cut)
        for i in range(s.cut):                                    # init: frequency i of the window
            j = round(i * n_out / L)                              # = frequency j of the longer signal
            if j < s.out_cut:
                Wr[i, j] = 1.0
        s.Wr, s.Wi = nn.Parameter(Wr), nn.Parameter(torch.zeros(s.cut, s.out_cut))
        s.drv = nn.Linear(n_cov, 1, bias=False) if n_cov else None
        if s.drv is not None:
            nn.init.zeros_(s.drv.weight)
        s.lo, s.hi = nn.Parameter(torch.zeros(H)), nn.Parameter(torch.zeros(H))   # spread (q10 / q90)

    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        Z = torch.fft.rfft(z, dim=1)[:, :s.cut]
        Zr, Zi = Z.real, Z.imag
        Yr, Yi = Zr @ s.Wr - Zi @ s.Wi, Zr @ s.Wi + Zi @ s.Wr
        n_out = s.L + s.H
        full = torch.zeros(z.shape[0], n_out // 2 + 1, dtype=Z.dtype, device=z.device)
        full[:, :s.out_cut] = torch.complex(Yr, Yi)
        med = torch.fft.irfft(full, n=n_out, dim=1)[:, s.L:] * (n_out / s.L)
        if s.drv is not None:
            med = med + s.drv(fx - x[:, -s.P:].mean(1, keepdim=True)).squeeze(-1)
        q = torch.stack([med - F.softplus(s.lo) - 0.1, med, med + F.softplus(s.hi) + 0.1], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


class PatchTSTLite(nn.Module):
    """Compact PatchTST-style baseline: RevIN, patching, 2-layer Transformer
    encoder, flatten head. Re-implementation for reference only."""
    def __init__(s, L, H, P, patch=16, stride=8, d=64, heads=4, layers=2, **k):
        super().__init__()
        s.patch, s.stride = patch, stride
        n = (L - patch) // stride + 1
        s.embed = nn.Linear(patch, d)
        s.pos = nn.Parameter(torch.randn(1, n, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        s.enc = nn.TransformerEncoder(enc, layers)
        s.head = nn.Linear(n * d, H * 3)
        s.H = H
    def forward(s, y, x, fx):
        z, mu, sd = revin(y)
        p = z.unfold(1, s.patch, s.stride)
        h = s.enc(s.embed(p) + s.pos).flatten(1)
        r = s.head(h).view(-1, s.H, 3)
        med = r[..., 1]
        q = torch.stack([med - F.softplus(r[..., 0]), med, med + F.softplus(r[..., 2])], -1)
        return q * sd.unsqueeze(-1) + mu.unsqueeze(-1)


def build_model(name, L, H, P, n_cov, subs, hp=None):
    hp = hp or {}
    net = dict(hid=hp.get("hid", 32), act=hp.get("act", "gelu"), depth=hp.get("depth", 1))
    ng = hp.get("n_grid", 12)
    if name == "SeasonalNaive": return SeasonalNaive(L, H, max(P, 1))
    if name == "RLinear":       return RLinear(L, H, P)
    if name == "DLinear":       return DLinear(L, H, P)
    if name == "PatchTST-lite": return PatchTSTLite(L, H, P)
    if name == "RSMix":         return RSMix(L, H, P, n_cov=n_cov, subs=subs, n_grid=ng,
                                             router=hp.get("router", True), **net)
    if name == "RSMix-noPRS":   return RSMix(L, H, P, n_cov=n_cov, subs=subs, use_prs=False, **net)
    if name == "RSMix-uniform": return RSMix(L, H, P, n_cov=n_cov, subs=subs, n_grid=ng, router=False, **net)
    if name == "PRS-only":      return PRSF(L, H, P, n_cov=n_cov, n_grid=ng, **net)
    if name == "RSMix-F":       return RSMixF(L, H, P, n_cov=n_cov, subs=subs, n_grid=ng, **net)
    if name == "Fourier-only":  return FourierOnly(L, H, P, K=hp.get("K", 4), Kw=hp.get("Kw", 2),
                                                   ridge=hp.get("ridge", 1e-2))
    if name == "Fourier-learned": return FourierLearned(L, H, P, n_cov=n_cov, K=hp.get("K", 3))
    if name == "RSMix-H":       return RSMixH(L, H, P, n_cov=n_cov, subs=subs, n_grid=ng,
                                              guard=hp.get("guard", 4.0),
                                              **dict(net, act=hp.get("act", "tanh")))
    if name == "RSMix-CPL":     return RSMixCPL(L, H, P, n_cov=n_cov, subs=subs, n_grid=ng,
                                                guard=hp.get("guard", 4.0),
                                                **dict(net, act=hp.get("act", "tanh")))
    raise ValueError(name)

ALL_MODELS = ["SeasonalNaive", "RLinear", "DLinear", "PatchTST-lite",
              "RSMix", "RSMix-noPRS", "RSMix-uniform", "PRS-only", "RSMix-H", "RSMix-CPL"]


def diebold_mariano(e1, e2, h):
    """DM test on absolute errors, one loss value per forecast window,
    HAC (Newey-West) variance with h-1 lags because windows overlap.
    Negative statistic = model 1 better. Returns (stat, two-sided p)."""
    d = np.abs(e1).mean(1) - np.abs(e2).mean(1)
    n = len(d)
    dc = d - d.mean()
    var = (dc @ dc) / n
    for k in range(1, min(h, n - 1)):
        var += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / n
    if var <= 0:
        return 0.0, 1.0
    stat = d.mean() / math.sqrt(var / n)
    p = math.erfc(abs(stat) / math.sqrt(2))
    return float(stat), float(p)


def run_job(job):
    name, seed, pack, epochs = job
    torch.manual_seed(seed); np.random.seed(seed)
    y, C, (a_tr, a_va, n), L, H, P, subs, dev = pack
    device = torch.device(dev)
    global DEVICE
    DEVICE = device
    t0 = time.time()
    tr, va, te = (Windows(y, C, lo, hi, L, H, P) for lo, hi in [(0, a_tr), (a_tr, a_va), (a_va, n)])
    m = fit(build_model(name, L, H, P, C.shape[1], subs).to(device), tr, va, epochs=epochs)
    q, yt = predict(m, te)
    v = score(m, va)
    point_only = np.allclose(q[..., 0], q[..., 2])
    out = dict(model=name, seed=seed, val_MAE=v["MAE"],
               MAE=float(np.abs(q[..., 1] - yt).mean()),
               MSE=float(((q[..., 1] - yt) ** 2).mean()),
               cov80=float("nan") if point_only else float(((yt >= q[..., 0]) & (yt <= q[..., 2])).mean()),
               covP90_ACI=float("nan") if point_only else aci_coverage(q[..., 2], yt),
               params=sum(p.numel() for p in m.parameters() if p.numel() > 1),
               seconds=time.time() - t0, err=(q[..., 1] - yt).astype(np.float32))
    if name == "RSMix":
        with torch.inference_mode():
            yb, xb, fxb, _ = te.get(torch.arange(len(te), device=device))
            m(yb, xb, fxb)
            out["router"] = m.last_weights.mean(0).cpu().numpy().round(3).tolist()
            raw = m.prs.hyper(torch.cat([
                torch.cat([F.avg_pool1d(revin(yb)[0].unsqueeze(1), m.prs.pool).squeeze(1),
                           revin(yb)[0][:, -1:],
                           revin(yb)[0][:, -m.prs.P:].std(1, keepdim=True) if m.prs.P > 1 else yb[:, -1:] * 0,
                           revin(yb)[2].log()], 1)] +
                ([xb[:, -m.prs.P:].mean(1), xb[:, -1]] if m.prs.J else []), 1))
            pi = torch.softmax(raw[:, :m.prs.G], 1).mean(0).cpu().numpy()
            lam = torch.logspace(math.log10(1 / (4 * H)), math.log10(2.0), m.prs.G).numpy()
            out["time_constants"] = sorted(zip((1 / lam).round(1).tolist(), pi.round(3).tolist()),
                                           key=lambda t: -t[1])[:3]
        out["model_obj"] = {k: v.cpu() for k, v in m.state_dict().items()}
    return out


GPU_WORKERS = 1


def plan_workers(n_jobs, max_workers=None):
    if DEVICE.type == "cuda":
        ng = torch.cuda.device_count()
        n = min(n_jobs, ng * max(1, GPU_WORKERS))
        devs = [f"cuda:{i % ng}" for i in range(n)]
    else:
        n = max(1, min(n_jobs, _THREADS // 2 if _THREADS >= 4 else 1)); devs = ["cpu"] * n
    if max_workers:
        n = max(1, min(n, max_workers)); devs = devs[:n]
    return n, max(1, _THREADS // n), devs


def run_all(jobs_spec, pack_base, epochs, max_workers, log):
    n_w, thr, devs = plan_workers(len(jobs_spec), max_workers)
    log(f"Plan: {len(jobs_spec)} job(s) on {n_w} worker(s) x {thr} thread(s), devices={sorted(set(devs))}")
    jobs = [(nm, sd, pack_base + (devs[i % n_w],), epochs) for i, (nm, sd) in enumerate(jobs_spec)]
    if n_w == 1:
        torch.set_num_threads(thr)
        res = []
        for j in jobs:
            r = run_job(j); res.append(r)
            log(f"  {r['model']:14s} seed {r['seed']}: MAE {r['MAE']:.4f}  ({r['seconds']:.0f}s)")
        return res
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    old = os.environ.get("RSMIX_THREADS")
    os.environ["RSMIX_THREADS"] = str(thr)
    try:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            if devs[0].startswith("cuda"):
                groups = {}
                for j in jobs:
                    groups.setdefault(j[2][-1], []).append(j)
                futs = [ex.submit(_run_group, g) for g in groups.values()]
                res = [r for f in futs for r in f.result()]
            else:
                res = list(ex.map(run_job, jobs))
    finally:
        if old is None: os.environ.pop("RSMIX_THREADS", None)
        else: os.environ["RSMIX_THREADS"] = old
    for r in res:
        log(f"  {r['model']:14s} seed {r['seed']}: MAE {r['MAE']:.4f}  ({r['seconds']:.0f}s)")
    return res


def _run_group(g):
    return [run_job(j) for j in g]


KULA_START, KULA_STABLE = "2022-09-13 15:00", "2023-03-07"
KULA_VAL_END, KULA_TEST_START, KULA_TEST_END = "2023-04-29", "2023-04-30", "2023-06-22"
KULA_SCEN = {1: (672, False), 2: (672, True), 3: (96, True)}
KULA_BASIC = {"P_ac-0": "P_AC", "P_cu-0": "P_CU", "T_out-0": "T_out",
              "T_MEAS-0": "T_cur", "T_celCC-0": "T_C"}


KULA_PAPER = {("TiDE", 1): 0.153, ("TiDE", 2): 0.154, ("TiDE", 3): 0.127,
              ("TSMixer", 1): 0.136, ("TSMixer", 2): 0.142, ("TSMixer", 3): 0.145,
              ("XGBoost", 1): 0.132, ("XGBoost", 2): 0.132, ("XGBoost", 3): 0.127}
KULA_TUNED = {("TiDE", 1): 0.1155, ("TiDE", 2): 0.1152, ("TiDE", 3): 0.1074,
              ("TSMixer", 1): 0.1014, ("TSMixer", 2): 0.1110, ("TSMixer", 3): 0.1100,
              ("XGBoost", 1): 0.1050, ("XGBoost", 2): 0.1037, ("XGBoost", 3): 0.1064}


def load_kula(path):
    raw = pd.read_csv(path)
    if raw.shape[1] == 1:
        raw = pd.read_csv(path, sep=";")
    need = list(KULA_BASIC) + ["TLHC", "WeH"]
    miss = [c for c in need if c not in raw.columns]
    if miss:
        sys.exit(f"Not a Kula-format file, missing columns: {miss}")
    a, b = raw["P_ac-1"].to_numpy()[1:], raw["P_ac-0"].to_numpy()[:-1]
    if not np.isclose(a, b, atol=1e-3).all():
        sys.exit("Rows do not appear to be sequential.")
    df = raw[list(KULA_BASIC)].rename(columns=KULA_BASIC).astype(np.float32)
    df["T_HC"] = raw["TLHC"].astype(np.float32)
    df["WoH"] = raw["WeH"].astype(np.float32)
    df.index = pd.date_range(KULA_START, periods=len(raw), freq="15min")
    qod = df.index.hour * 4 + df.index.minute // 15
    dow = df.index.dayofweek
    df["QoD_sin"], df["QoD_cos"] = np.sin(2 * np.pi * qod / 96), np.cos(2 * np.pi * qod / 96)
    df["DoW_sin"], df["DoW_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return df.loc[KULA_STABLE:].astype(np.float32)


IT_HOLIDAYS = ["01-01", "01-06", "04-25", "05-01", "06-02", "08-15", "11-01", "12-08", "12-25", "12-26"]
SERIES_INFO = {}


def load_series(a, log):
    raw = pd.read_csv(a.file)
    tcol = raw.columns[0]
    raw[tcol] = pd.to_datetime(raw[tcol], errors="coerce", utc=True).dt.tz_convert(None)
    raw = raw.dropna(subset=[tcol]).drop_duplicates(tcol).set_index(tcol).sort_index()
    target = a.target or raw.columns[-1]
    if target not in raw.columns:
        sys.exit(f"--target '{target}' not found; columns: {list(raw.columns)}")
    drop = set(a.drop or []) | {c for c in raw.columns if c.lower() in ("n_nodes", "n_servers", "count", "id")}
    drivers = [c for c in raw.columns if c != target and c not in drop
               and pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique() > 1]
    full = pd.date_range(raw.index.min().ceil("15min"), raw.index.max().floor("15min"), freq="15min")
    df = raw[[target] + drivers].astype(float).reindex(full)
    real = df[target].notna().to_numpy()
    isna = df[target].isna()
    run = isna.groupby((~isna).cumsum()).transform("sum")
    df = df.interpolate(limit_direction="both")
    real_or_short = real | (isna & (run <= 8)).to_numpy()
    days = pd.date_range(df.index[0].normalize() + pd.Timedelta(days=8), df.index[-1].normalize() - pd.Timedelta(days=1))
    t = df.index
    def at(d):
        return int(np.searchsorted(t, d))
    ok_day = [d for d in days if real[at(d):at(d) + 96].all()
              and real_or_short[max(0, at(d) - 672):at(d)].mean() > 0.9]
    n_test = max(7, int(round(a.test_frac * len(ok_day))))
    test_days = ok_day[-n_test:]
    pre = [d for d in ok_day if d < test_days[0]]
    val_days = pre[-a.val_days:]
    first_val = at(val_days[0])
    mu, sd = df[target].iloc[:first_val].mean(), df[target].iloc[:first_val].std()
    out = df[drivers].copy()
    out["T_HC"] = (df[target] - mu) / sd
    dow, qod = t.dayofweek, t.hour * 4 + t.minute // 15
    hol = np.isin(t.strftime("%m-%d"), IT_HOLIDAYS)
    out["DoW_sin"], out["DoW_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["WoH"] = ((dow >= 5) | hol).astype(float)
    out["QoD_sin"], out["QoD_cos"] = np.sin(2 * np.pi * qod / 96), np.cos(2 * np.pi * qod / 96)
    valid = np.zeros(len(t), bool)
    cs = np.concatenate([[0], np.cumsum(real_or_short)])
    for i in range(672, len(t) - 96 + 1):
        valid[i] = (cs[i + 96] - cs[i] == 96) and (cs[i] - cs[i - 672]) >= 0.9 * 672
    SERIES_INFO.update(target=target, drivers=drivers, mu=float(mu), sd=float(sd), valid=valid)
    log(f"Series protocol: '{a.file}', target '{target}' (mean {mu:.3f}, sigma {sd:.3f} before validation; "
        f"N-RMSE x sigma = RMSE in original units)")
    log(f"  drivers: {drivers}" + (f"  (ignored: {sorted(drop & set(raw.columns))})" if drop & set(raw.columns) else ""))
    log(f"  {len(t)} steps {t[0]} -> {t[-1]}; {100 * (1 - real.mean()):.1f}% missing target readings "
        f"(never scored); {len(ok_day)} complete days usable")
    log(f"  {100 * (1 - valid.mean()):.1f}% of training windows excluded because they cross long gaps")
    return out.astype(np.float32), drivers, val_days, test_days, at


class IdxWindows:
    """Windows at explicit start indices (start = first forecast step).
    The last `n_known` columns of X are calendar features: they are known in
    advance, so they are never shifted by fut_lag (only measured drivers are)."""
    def __init__(s, y, X, n_known, starts, L, H, fut_lag):
        s.y, s.X, s.nk = y, X, n_known
        s.L, s.H, s.lag = L, H, fut_lag
        s.starts = torch.as_tensor(np.asarray(starts), device=y.device)
        s.pi = torch.arange(-L, 0, device=y.device)
        s.fi = torch.arange(H, device=y.device)
        s.fdi = s.fi - fut_lag
    def __len__(s):
        return len(s.starts)
    def at(s, st):
        """windows for explicit start positions (a tensor of indices into y)"""
        st = st.unsqueeze(1)
        fx = s.X[st + s.fdi]
        if s.nk and s.lag:      # == "fdi != fi"; a Python test, so no GPU sync (graph-safe)
            fx = torch.cat([fx[..., :fx.shape[-1] - s.nk], s.X[st + s.fi][..., -s.nk:]], -1)
        return s.y[st + s.pi], s.X[st + s.pi], fx, s.y[st + s.fi]
    def get(s, idx):
        return s.at(s.starts[idx])


def _train_epochs(model, ds, opt, epochs, bs, frac=1.0):
    # one GraphStep per optimizer and window geometry; reused across the daily
    # walk-forward datasets (they share y, X and the window shape, only the starts differ)
    key = (id(ds.y), id(ds.X), ds.nk, ds.L, ds.H, ds.lag, bs)
    steps = opt.__dict__.setdefault("_graph_steps", {})
    if key not in steps:
        def loss_fn(st, _ds=ds):
            yb, xb, fxb, tb = _ds.at(st)
            return pinball(model(yb, xb, fxb), tb)
        steps[key] = GraphStep(model.parameters(), opt, loss_fn, bs, ds.y.device)
    step = steps[key]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ds), device=ds.y.device)[:max(bs, int(len(ds) * frac))]
        for i in range(0, len(perm), bs):
            step(ds.starts[perm[i:i + bs]])


def _daily(model, ds):
    q, y = predict(model, ds)
    e = q[..., 1] - y
    return np.sqrt((e ** 2).mean(1)), np.abs(e).mean(1), e


def run_kula_job(job):
    """runs one training job, then frees its CUDA graphs. Each optimizer and its GraphStep refer to
    each other (a reference cycle), so without an explicit collection the graphs' private GPU
    memory pools pile up over hundreds of tuning trials until a graph capture fails."""
    import gc
    try:
        return _run_kula_job(job)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_kula_job(job):
    name, seed, scen, pack, opts = job
    y_np, C_np, idx_of, L, H, dev = pack
    device = torch.device(dev)
    global DEVICE
    DEVICE = device
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    y = torch.tensor(y_np, device=device); X = torch.tensor(C_np, device=device)
    lag = 0 if opts["cov_mode"] == "future" else H
    nk = opts.get("n_known", 0)
    val_starts, test_starts = idx_of["val"], idx_of["test"]
    lo = max(L, lag)
    valid = opts.get("valid")
    if valid is None:
        trainable = lambda end: np.arange(lo, end - H + 1)
    else:
        trainable = lambda end: (lambda r: r[valid[r]])(np.arange(lo, end - H + 1))
    es_starts = opts.get("es_starts") or val_starts
    tr = IdxWindows(y, X, nk, trainable(es_starts[0]), L, H, lag)
    va = IdxWindows(y, X, nk, es_starts, L, H, lag)
    P = 96
    hp = opts.get("hp") or {}
    subs = [l for l in hp.get("subs", (96, 192, 384, 672)) if l <= L] or [L]
    model = build_model(name, L, H, P, X.shape[1], subs, hp).to(device)
    trainable_params = [p for p in model.parameters() if p.numel() > 1]
    val_rmse = float("nan")
    if trainable_params:
        bs = hp.get("batch", 128)
        lr, wd = hp.get("lr", 1e-3), hp.get("wd", 1e-4)
        opt = make_adamw(model.parameters(), lr, wd)
        best, bad, state = float("inf"), 0, None
        hist = []
        for ep in range(hp.get("epochs", opts["epochs"])):
            _train_epochs(model, tr, opt, 1, bs)
            v = _daily(model, va)[0].mean()
            hist.append(float(v))
            if v < best - 1e-6:
                best, bad, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= opts["patience"]:
                    break
        model.load_state_dict(state)
        val_rmse = float(best)
        ft = make_adamw(model.parameters(), lr * hp.get("ft_lr_mult", 0.3), wd)
    else:
        hist = []
        val_rmse = float(_daily(model, va)[0].mean())
    if opts.get("val_only") and opts.get("val_walk") and not trainable_params:
        # 18 Nov: nothing to train (e.g. Fourier-only) -> score the tuning trial on the validation
        # days themselves (va above holds the early-stopping days before them)
        vs = IdxWindows(y, X, nk, val_starts, L, H, lag)
        return dict(model=name + opts.get("tag", ""), seed=seed, scenario=scen,
                    val_rmse=float(_daily(model, vs)[0].mean()), seconds=time.time() - t0, hist=[])
    if opts.get("val_only") and opts.get("val_walk") and trainable_params:

        fe, ff = hp.get("ft_epochs", opts["ft_epochs"]), hp.get("ft_frac", opts["ft_frac"])
        scores = []
        for d in val_starts:
            _train_epochs(model, IdxWindows(y, X, nk, trainable(d), L, H, lag), ft, fe, hp.get("batch", 128), frac=ff)
            scores.append(_daily(model, IdxWindows(y, X, nk, [d], L, H, lag))[0][0])
        return dict(model=name + opts.get("tag", ""), seed=seed, scenario=scen, val_rmse=float(np.mean(scores)),
                    seconds=time.time() - t0, hist=hist)
    if opts.get("val_only"):
        return dict(model=name, seed=seed, scenario=scen, val_rmse=val_rmse, seconds=time.time() - t0)
    ft_epochs = hp.get("ft_epochs", opts["ft_epochs"])
    ft_frac = hp.get("ft_frac", opts["ft_frac"])
    rm, ma, errs = [], [], []
    for k, d in enumerate(test_starts):
        if trainable_params and (opts["retrain"] == "daily" or (opts["retrain"] == "weekly" and k % 7 == 0)):
            _train_epochs(model, IdxWindows(y, X, nk, trainable(d), L, H, lag), ft,
                          ft_epochs, hp.get("batch", 128), frac=ft_frac)
        r, m_, e = _daily(model, IdxWindows(y, X, nk, [d], L, H, lag))
        rm.append(r[0]); ma.append(m_[0]); errs.append(e[0])
    out = dict(model=name + opts.get("tag", ""), seed=seed, scenario=scen, val_rmse=val_rmse, hist=hist,
               daily_rmse=np.array(rm), daily_mae=np.array(ma), err=np.array(errs),
               params=sum(p.numel() for p in trainable_params), seconds=time.time() - t0)
    if name.startswith("RSMix") and getattr(model, "use_prs", False):
        with torch.inference_mode():
            te = IdxWindows(y, X, nk, test_starts, L, H, lag)
            yb, xb, fxb, _ = te.get(torch.arange(len(te), device=device))
            model(yb, xb, fxb)
            out["router"] = model.last_weights.mean(0).cpu().numpy().tolist()
            out["router_names"] = [f"linear-{l}" for l in subs] + ["seasonal-naive", "PRS-physics"] + \
                (["cp-level"] if isinstance(model, RSMixCPL) else [])
    return out


def tune_kula(a, log, df, at, val_days, test_days, basic, ext, first_val):
    """Optuna search for RSMix on the 14-day validation window (test days are
    never used), resumable via SQLite. Then builds the final test jobs:
    the tuned RSMix and, with the same settings, its no-physics ablation."""
    import optuna, json
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = "sqlite:///" + os.path.abspath(os.path.join(a.out, "rsmix_optuna.db"))
    jobs = []
    for sc in a.scenarios:
        L, extended = KULA_SCEN[sc]
        cols = basic + (ext if extended else [])
        C = df[cols].to_numpy(np.float32)
        C = ((C - C[:first_val].mean(0)) / (C[:first_val].std(0) + 1e-8)).astype(np.float32)
        y = df["T_HC"].to_numpy(np.float32)
        idx_of = {"val": [at(d) for d in val_days], "test": [at(d) for d in test_days]}
        _, _, devs = plan_workers(1, a.max_workers)
        pack = (y, C, idx_of, L, 96, devs[0])
        base = dict(cov_mode=a.cov_mode, retrain=a.retrain, epochs=a.epochs, patience=a.patience,
                    ft_epochs=a.ft_epochs, ft_frac=a.ft_frac, n_known=len(ext) if extended else 0)
        sub_sets = {"short": (96, 192), "all": (96, 192, 384, 672), "long": (384, 672)} if L > 96 else {"all": (96,)}

        es_days = [at(d) for d in pd.date_range(val_days[0] - pd.Timedelta(days=7), val_days[0] - pd.Timedelta(days=1), freq="D")]

        def objective_robust(trial):
            hp = dict(lr=trial.suggest_float("lr", 1e-4, 5e-3, log=True),
                      wd=trial.suggest_float("wd", 1e-6, 1e-2, log=True),
                      hid=trial.suggest_categorical("hid", [16, 32, 64, 128]),
                      depth=trial.suggest_int("depth", 1, 3),
                      act=trial.suggest_categorical("act", ["gelu", "tanh"]),
                      n_grid=trial.suggest_categorical("n_grid", [6, 12, 24]),
                      ft_frac=trial.suggest_float("ft_frac", 0.1, 0.5),
                      ft_lr_mult=trial.suggest_float("ft_lr_mult", 0.1, 1.0, log=True),
                      epochs=trial.suggest_categorical("epochs", [5, 10, 20, 60]),
                      router=False, subs=sub_sets["all"],
                      ft_epochs=1, batch=128)
            vals = []
            for sd in (0, 1):
                r = run_kula_job(("RSMix", sd, sc, pack, dict(base, hp=hp, val_only=True, val_walk=True,
                                                              es_starts=es_days)))
                vals.append(r["val_rmse"])
                trial.report(float(np.mean(vals)), len(vals))
            return float(np.mean(vals))

        def objective(trial):
            hp = dict(lr=trial.suggest_float("lr", 2e-4, 5e-3, log=True),
                      wd=trial.suggest_float("wd", 1e-6, 1e-2, log=True),
                      hid=trial.suggest_categorical("hid", [16, 32, 64, 128]),
                      n_grid=trial.suggest_categorical("n_grid", [6, 12, 24]),
                      batch=trial.suggest_categorical("batch", [64, 128, 256]),
                      subs=sub_sets[trial.suggest_categorical("subs", list(sub_sets))],
                      ft_epochs=trial.suggest_int("ft_epochs", 1, 3),
                      ft_frac=trial.suggest_float("ft_frac", 0.1, 0.5),
                      ft_lr_mult=trial.suggest_float("ft_lr_mult", 0.1, 1.0, log=True))
            hp["router"] = trial.suggest_categorical("router", [False, True])
            r = run_kula_job(("RSMix", a.seeds[0], sc, pack, dict(base, hp=hp, val_only=True)))
            return r["val_rmse"]

        name = f"rsmix_s{sc}_{a.cov_mode}_val{a.val_days}d" + ("_robust" if a.tune_robust else "")
        study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                    direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        if not study.trials:
            if a.tune_robust:
                study.enqueue_trial(dict(lr=1e-3, wd=1e-4, hid=32, depth=1, act="gelu", n_grid=12, ft_frac=0.25,
                                         ft_lr_mult=0.3, epochs=60))
            else:
                study.enqueue_trial(dict(lr=1e-3, wd=1e-4, hid=32, n_grid=12, batch=128,
                                         subs=list(sub_sets)[-1] if L > 96 else "all", ft_epochs=1,
                                         ft_frac=0.25, ft_lr_mult=0.3, router=False))
        done = len([t for t in study.trials if t.state.is_finished()])
        log(f"\nTuning S{sc}: {done} trial(s) done, running {max(0, a.tune - done)} more")
        t0 = time.time()
        if a.tune > done:
            study.optimize(objective_robust if a.tune_robust else objective, n_trials=a.tune - done, gc_after_trial=True)
        bp = dict(study.best_params)
        log(f"  best validation N-RMSE {study.best_value:.4f} after {len(study.trials)} trials "
            f"({(time.time() - t0) / 60:.1f} min this session)")
        log(f"  best settings: {bp}")
        with open(os.path.join(a.out, f"best_{name}.json"), "w") as f:
            json.dump(dict(scenario=sc, cov_mode=a.cov_mode, val_n_rmse=study.best_value, params=bp), f, indent=2)
        hp = dict(bp)
        if a.tune_robust:
            hp.update(router=False, ft_epochs=1, batch=128, subs=sub_sets["all"])
        else:
            hp["subs"] = sub_sets[bp["subs"]]
        for sd in a.seeds:
            jobs.append(("RSMix", sd, sc, pack, dict(base, hp=hp, tag="-tuned")))
            jobs.append(("RSMix-noPRS", sd, sc, pack, dict(base, hp=hp, tag="-tuned")))
            if a.tune_robust:
                jobs.append(("RSMix-uniform", sd, sc, pack, dict(base)))
    return jobs


def parallel_map(fn, jobs, log, max_workers=None):
    n_w, thr, devs = plan_workers(len(jobs), max_workers)
    log(f"Plan: {len(jobs)} job(s) on {n_w} worker(s) x {thr} thread(s), devices={sorted(set(devs))}")
    jobs = [j[:-1] + (j[-1],) for j in jobs]
    def show(r):
        if "daily_rmse" not in r:
            log(f"  S{r['scenario']} {r['model']:24s} seed {r['seed']}: validation N-RMSE {r['val_rmse']:.4f}"
                f"  ({r['seconds']:.0f}s)")
            return
        log(f"  S{r['scenario']} {r['model']:14s} seed {r['seed']}: test N-RMSE {np.nanmean(r['daily_rmse']):.4f}"
            f"  (val {r['val_rmse']:.4f}, {r['seconds']:.0f}s)")
    if n_w == 1:
        torch.set_num_threads(thr)
        res = []
        for j in jobs:
            r = fn(j); show(r); res.append(r)
        return res
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    old = os.environ.get("RSMIX_THREADS"); os.environ["RSMIX_THREADS"] = str(thr)
    try:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(fn, jobs))
    finally:
        if old is None: os.environ.pop("RSMIX_THREADS", None)
        else: os.environ["RSMIX_THREADS"] = old
    for r in res:
        show(r)
    return res


SENS_GRID = {
    "lr": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "depth": [1, 2, 3],
    "hid": [16, 32, 64, 128, 256],
    "epochs": [5, 10, 15, 20, 40, 60],
    "act": ["gelu", "tanh"],
    "n_grid": [6, 12, 24],
}
SENS_DEFAULT = dict(lr=1e-3, depth=1, hid=32, epochs=100, act="gelu", n_grid=12)


def sensitivity_report(res, a, log, base_hp):
    rows = []
    for r in res:
        _, setting = r["model"].split("|", 1)
        factor, value = setting.split("=", 1)
        rows.append(dict(scenario=r["scenario"], factor=factor, value=value, seed=r["seed"],
                         val=r["val_rmse"], test=float(np.mean(r["daily_rmse"])), sec=r["seconds"]))
    tab = pd.DataFrame(rows)
    agg = tab.groupby(["scenario", "factor", "value"]).agg(
        val=("val", "mean"), test=("test", "mean"), test_sd=("test", "std"), sec=("sec", "mean")).reset_index()
    agg.to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)
    tab.to_csv(os.path.join(a.out, "sensitivity_runs.csv"), index=False)
    base = dict(SENS_DEFAULT, **base_hp)
    log("\n=== Sensitivity study (RSMix-uniform; one setting changed at a time) ===")
    log(f"Base settings: {base}")
    picks = []
    for sc in a.scenarios:
        log(f"\n--- Scenario {sc} ---")
        for factor in SENS_GRID:
            g = agg[(agg.scenario == sc) & (agg.factor == factor)].copy()
            g["order"] = [SENS_GRID[factor].index(type(SENS_GRID[factor][0])(v)) if factor != "act"
                          else SENS_GRID[factor].index(v) for v in g.value]
            g = g.sort_values("order")
            best_val = g.loc[g.val.idxmin()]
            base_v = str(base.get(factor))
            base_row = g[g.value == base_v]
            spread = 100 * (g.test.max() / g.test.min() - 1)
            log(f"  {factor:7s} " + "  ".join(f"{v}: val {vv:.4f} / test {tt:.4f}"
                                              for v, vv, tt in zip(g.value, g.val, g.test)))
            log(f"          chosen by validation: {best_val.value}  (test {best_val.test:.4f});  "
                f"test range across values: {spread:.1f}%")
            picks.append(dict(scenario=sc, factor=factor, chosen_by_validation=best_val.value,
                              test_at_choice=best_val.test,
                              test_at_base=float(base_row.test.iloc[0]) if len(base_row) else np.nan,
                              best_test_any_value=g.test.min(), test_spread_pct=spread))
    pk = pd.DataFrame(picks)
    pk.to_csv(os.path.join(a.out, "sensitivity_choices.csv"), index=False)
    gap = 100 * (pk.test_at_choice / pk.best_test_any_value - 1)
    log("\nHow much could someone gain by picking each setting with knowledge of the TEST set "
        "(unfair) instead of validation (fair)?")
    log(f"  median {gap.median():.1f}%, max {gap.max():.1f}%  (per factor and scenario)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(a.scenarios), len(SENS_GRID), figsize=(3.2 * len(SENS_GRID), 2.6 * len(a.scenarios)),
                                squeeze=False)
        for i, sc in enumerate(a.scenarios):
            for j, factor in enumerate(SENS_GRID):
                g = agg[(agg.scenario == sc) & (agg.factor == factor)]
                order = [str(v) for v in SENS_GRID[factor]]
                g = g.set_index("value").reindex(order)
                ax = axs[i][j]
                ax.plot(order, g.val, "o-", color="#9AA5B1", label="validation")
                ax.errorbar(order, g.test, yerr=g.test_sd.fillna(0), fmt="o-", color="#E4572E", capsize=3, label="test")
                ax.set_title(f"S{sc}: {factor}", fontsize=10)
                ax.tick_params(labelsize=8)
                if i == 0 and j == 0:
                    ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "sensitivity.png"), dpi=150)
        log(f"Wrote {a.out}/sensitivity.png")
    except Exception as e:
        log(f"(plot skipped: {e})")
    log(f"Wrote {a.out}/sensitivity.csv, sensitivity_choices.csv, sensitivity_runs.csv")


def select_kula(a, log, df, at, val_days, test_days, basic, ext, first_val, base_hp):
    """Two-stage, test-blind selection.
    Stage 1 (validation only): for each setting in SENS_GRID, every value is
      scored by walking through the validation days with daily retraining
      (early stopping on the 7 days BEFORE validation), averaged over
      --select_seeds. One curve per setting; the minimum is chosen.
      The combination of all chosen values is then checked against the
      defaults and the best single change, again on validation only.
    Stage 2 (test, once): the selected settings ('RSMix-tuned') and the
      defaults ('RSMix-uniform') are run on the test days with --seeds."""
    import json
    jobs_final = []
    for sc in a.scenarios:
        L, extended = KULA_SCEN[sc]
        cols = basic + (ext if extended else [])
        C = df[cols].to_numpy(np.float32)
        C = ((C - C[:first_val].mean(0)) / (C[:first_val].std(0) + 1e-8)).astype(np.float32)
        y = df["T_HC"].to_numpy(np.float32)
        idx_of = {"val": [at(d) for d in val_days], "test": [at(d) for d in test_days]}
        _, _, devs = plan_workers(1, a.max_workers)
        pack = (y, C, idx_of, L, 96, devs[0])
        base_opts = dict(cov_mode=a.cov_mode, retrain=a.retrain, epochs=a.epochs, patience=a.patience,
                         ft_epochs=a.ft_epochs, ft_frac=a.ft_frac, n_known=len(ext) if extended else 0)
        es_days = [at(d) for d in pd.date_range(val_days[0] - pd.Timedelta(days=7),
                                                val_days[0] - pd.Timedelta(days=1), freq="D")]
        vopts = dict(base_opts, val_only=True, val_walk=True, es_starts=es_days)
        base = dict(SENS_DEFAULT, **base_hp)
        log(f"\n=== Scenario {sc}: stage 1, validation-only curves (seeds {a.select_seeds}) ===")
        jobs, keys = [], []
        for factor, values in SENS_GRID.items():
            for i, v in enumerate(values):
                for sd in a.select_seeds:
                    jobs.append(("RSMix-uniform", sd, sc, pack, dict(vopts, hp=dict(base, **{factor: v}),
                                                                      tag=f"|{factor}={v}")))
                    keys.append((factor, i))
        res = parallel_map(run_kula_job, jobs, log, a.max_workers)
        tab = pd.DataFrame([dict(factor=k[0], pos=k[1], value=str(SENS_GRID[k[0]][k[1]]), val=r["val_rmse"])
                            for k, r in zip(keys, res)])

        curves = {f: tab[tab.factor == f].groupby("pos").val.mean() for f in SENS_GRID}
        chosen_pos = {f: int(curves[f].idxmin()) for f in SENS_GRID}
        chosen = {f: SENS_GRID[f][chosen_pos[f]] for f in SENS_GRID}
        log("Validation curves (lower is better):")
        for f in SENS_GRID:
            log(f"  {f:7s} " + "  ".join(f"{v}: {curves[f][i]:.4f}" for i, v in enumerate(SENS_GRID[f]))
                + f"   -> chosen {chosen[f]}")

        best_single_f = min(SENS_GRID, key=lambda f: curves[f][chosen_pos[f]])
        cands = {"defaults": dict(base), "combined": dict(base, **chosen),
                 f"single:{best_single_f}": dict(base, **{best_single_f: chosen[best_single_f]})}
        cjobs, ckeys = [], []
        for nm, hp in cands.items():
            if nm == "defaults":
                continue
            for sd in a.select_seeds:
                cjobs.append(("RSMix-uniform", sd, sc, pack, dict(vopts, hp=hp, tag=f"|cand={nm}")))
                ckeys.append(nm)
        cres = parallel_map(run_kula_job, cjobs, log, a.max_workers)
        cval = pd.DataFrame([dict(c=k, val=r["val_rmse"]) for k, r in zip(ckeys, cres)]).groupby("c").val.mean()
        base_pts = [curves[f][SENS_GRID[f].index(base[f])] for f in SENS_GRID if base[f] in SENS_GRID[f]]
        base_val = float(np.mean(base_pts)) if base_pts else float("inf")
        cval["defaults"] = base_val
        final_name = cval.idxmin()
        final = cands[final_name]
        log("Candidate check on validation: " + ", ".join(f"{k} {v:.4f}" for k, v in cval.items())
            + f"   -> using '{final_name}': {final}")
        with open(os.path.join(a.out, f"selected_s{sc}.json"), "w") as f:
            json.dump(dict(scenario=sc, chosen_per_setting=chosen,
                           final_name=final_name, final_settings=final,
                           validation={k: float(v) for k, v in cval.items()}), f, indent=2, default=str)
        tab.to_csv(os.path.join(a.out, f"selection_curves_s{sc}.csv"), index=False)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(1, len(SENS_GRID), figsize=(3.3 * len(SENS_GRID), 3.0))
            for ax, f in zip(axs, SENS_GRID):
                xs = [str(v) for v in SENS_GRID[f]]
                ys = [curves[f][i] for i in range(len(SENS_GRID[f]))]
                ax.plot(xs, ys, "o-", color="#1C7293")
                k = chosen_pos[f]
                ax.plot([xs[k]], [ys[k]], "o", color="#E4572E", markersize=10, label="chosen")
                ax.set_title(f"S{sc}: {f}", fontsize=10); ax.tick_params(labelsize=8)
                ax.set_ylabel("validation N-RMSE", fontsize=8)
            axs[0].legend(fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"selection_curves_s{sc}.png"), dpi=150)
            plt.close(fig)
        except Exception as e:
            log(f"(plot skipped: {e})")
        for sd in a.seeds:
            jobs_final.append(("RSMix", sd, sc, pack, dict(base_opts, hp=dict(final, router=False), tag="-tuned")))
            jobs_final.append(("RSMix-noPRS", sd, sc, pack, dict(base_opts, hp=dict(final), tag="-tuned")))
            jobs_final.append(("RSMix-uniform", sd, sc, pack, dict(base_opts, hp={})))
    log("\n=== Stage 2: test run with the selected settings (first time the test days are used) ===")
    return jobs_final


def plot_learning_curves(res, a, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for sc in a.scenarios:
            fig, ax = plt.subplots(figsize=(6, 3.4))
            for nm, col in (("RSMix-tuned", "#E4572E"), ("RSMix-uniform", "#9AA5B1")):
                hs = [r["hist"] for r in res if r["model"] == nm and r["scenario"] == sc and r.get("hist")]
                for i, h in enumerate(hs):
                    ax.plot(range(1, len(h) + 1), h, color=col, alpha=0.6, lw=1.2,
                            label=(nm.replace("RSMix-uniform", "defaults").replace("RSMix-tuned", "selected"))
                            if i == 0 else None)
            ax.set_xlabel("epoch"); ax.set_ylabel("validation N-RMSE")
            ax.set_title(f"Learning curves, scenario S{sc}")
            ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"learning_curve_s{sc}.png"), dpi=150)
            plt.close(fig)
        log(f"Wrote learning_curve_s*.png and selection_curves_s*.png in {a.out}")
    except Exception as e:
        log(f"(learning-curve plot skipped: {e})")


FG_LR = list(np.geomspace(1e-5, 1e-1, 100))
FG_DEPTH = [1, 2, 3, 4, 5]
FG_HID = [8, 11, 16, 22, 32, 45, 64, 91, 128, 181, 256, 362, 512]


def _smooth_argmin(xs, ys, win=5):
    """index of the minimum of a rolling-median-smoothed curve (robust to
    single lucky points when many values are tried)"""
    y = pd.Series(ys).rolling(win, center=True, min_periods=1).median().to_numpy()
    return int(np.argmin(y)), y


def finegrid_kula(a, log, df, at, val_days, test_days, basic, ext, first_val):
    """Stage 1: 100 learning rates (1e-5..1e-1, geometric), tanh, other settings default.
    Stage 2: layers 1-5 x neurons 8-512 (13 geometric steps) at the best learning rate.
    Stage 3: 21 learning rates between best/3 and best*3 with the best layers/neurons.
    Every point: validation only (14 days walked with daily retraining, early stopping
    on the 7 days before validation), averaged over --select_seeds.
    Then ONE test run: the chosen settings ('RSMix-tuned') vs. the defaults."""
    import json
    act = a.act or "tanh"
    lr_grid = FG_LR if not a.quick_grid else list(np.geomspace(1e-5, 1e-1, 6))
    depth_grid = FG_DEPTH if not a.quick_grid else [1, 2]
    hid_grid = FG_HID if not a.quick_grid else [16, 64]
    refine_n = 21 if not a.quick_grid else 3
    jobs_final = []
    for sc in a.scenarios:
        L, extended = KULA_SCEN[sc]
        cols = basic + (ext if extended else [])
        C = df[cols].to_numpy(np.float32)
        C = ((C - C[:first_val].mean(0)) / (C[:first_val].std(0) + 1e-8)).astype(np.float32)
        y = df["T_HC"].to_numpy(np.float32)
        idx_of = {"val": [at(d) for d in val_days], "test": [at(d) for d in test_days]}
        _, _, devs = plan_workers(1, a.max_workers)
        pack = (y, C, idx_of, L, 96, devs[0])
        base_opts = dict(cov_mode=a.cov_mode, retrain=a.retrain, epochs=a.epochs, patience=a.patience,
                         ft_epochs=a.ft_epochs, ft_frac=a.ft_frac, n_known=len(ext) if extended else 0)
        es_days = [at(d) for d in pd.date_range(val_days[0] - pd.Timedelta(days=7),
                                                val_days[0] - pd.Timedelta(days=1), freq="D")]
        vopts = dict(base_opts, val_only=True, val_walk=True, es_starts=es_days)

        def score(hps, tag):
            jobs = [("RSMix", sd, sc, pack, dict(vopts, hp=dict(h, router=False), tag=f"|{tag}{i}"))
                    for i, h in enumerate(hps) for sd in a.select_seeds]
            res = parallel_map(run_kula_job, jobs, log, a.max_workers)
            k = len(a.select_seeds)
            return [float(np.mean([r["val_rmse"] for r in res[i * k:(i + 1) * k]])) for i in range(len(hps))]


        log(f"\n=== Fine grid S{sc}, stage 1: {len(lr_grid)} learning rates, act={act} ===")
        v1 = score([dict(lr=lr, depth=1, hid=32, act=act) for lr in lr_grid], "lr")
        i1, sm1 = _smooth_argmin(np.log10(lr_grid), v1)
        lr1 = float(lr_grid[i1])
        log(f"  best learning rate (smoothed curve): {lr1:.2e}  (validation {sm1[i1]:.4f})")

        log(f"=== Fine grid S{sc}, stage 2: {len(depth_grid)} x {len(hid_grid)} layers x neurons at lr={lr1:.2e} ===")
        combos = [(d, h) for d in depth_grid for h in hid_grid]
        v2 = score([dict(lr=lr1, depth=d, hid=h, act=act) for d, h in combos], "dh")
        grid2 = np.array(v2).reshape(len(depth_grid), len(hid_grid))

        sm2 = np.zeros_like(grid2)
        for i in range(grid2.shape[0]):
            for j in range(grid2.shape[1]):
                sm2[i, j] = np.median(grid2[max(0, i - 1):i + 2, max(0, j - 1):j + 2])
        bi, bj = np.unravel_index(np.argmin(sm2), sm2.shape)
        d2, h2 = depth_grid[bi], hid_grid[bj]
        log(f"  best layers x neurons (smoothed surface): {d2} x {h2}  (validation {sm2[bi, bj]:.4f})")

        lr_ref = list(np.geomspace(lr1 / 3, lr1 * 3, refine_n))
        log(f"=== Fine grid S{sc}, stage 3: {refine_n} learning rates around {lr1:.2e} with {d2} x {h2} ===")
        v3 = score([dict(lr=lr, depth=d2, hid=h2, act=act) for lr in lr_ref], "ref")
        i3, sm3 = _smooth_argmin(np.log10(lr_ref), v3, win=3)
        lr3 = float(lr_ref[i3])


        cands = {"defaults": dict(lr=1e-3, depth=1, hid=32, act="gelu"),
                 "stage1": dict(lr=lr1, depth=1, hid=32, act=act),
                 "stage2": dict(lr=lr1, depth=int(d2), hid=int(h2), act=act),
                 "stage3": dict(lr=lr3, depth=int(d2), hid=int(h2), act=act)}
        cv = dict(zip(cands, score(list(cands.values()), "cand")))
        pick = min(cv, key=cv.get)


        if pick != "defaults" and cv[pick] > cv["defaults"] * (1 - a.grid_margin):
            log(f"  {pick} is within {100 * a.grid_margin:.0f}% of the defaults on validation -> keeping the defaults")
            pick = "defaults"
        final = cands[pick]
        log("  validation check: " + ", ".join(f"{k} {v:.4f}" for k, v in cv.items()))
        log(f"  FINAL settings S{sc} ({pick}): {final}")
        with open(os.path.join(a.out, f"finegrid_s{sc}.json"), "w") as f:
            json.dump(dict(scenario=sc, final=final, picked=pick, candidates_validation=cv, stage1=dict(lr=lr_grid, val=v1),
                           stage2=dict(depth=depth_grid, hid=hid_grid, val=grid2.tolist()),
                           stage3=dict(lr=lr_ref, val=v3)), f, indent=1, default=float)
        pd.DataFrame(dict(lr=lr_grid, val=v1, smoothed=sm1)).to_csv(os.path.join(a.out, f"finegrid_lr_s{sc}.csv"), index=False)
        pd.DataFrame(grid2, index=depth_grid, columns=hid_grid).to_csv(os.path.join(a.out, f"finegrid_layers_neurons_s{sc}.csv"))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
            ax = axs[0]
            ax.scatter(lr_grid, v1, s=12, color="#9AA5B1", label="each learning rate")
            ax.plot(lr_grid, sm1, color="#1C7293", lw=2, label="smoothed")
            ax.scatter([lr1], [sm1[i1]], s=90, color="#E4572E", zorder=5, label=f"chosen {lr1:.1e}")
            ax.set_xscale("log"); ax.set_xlabel("learning rate (log)"); ax.set_ylabel("validation N-RMSE")
            ax.set_title(f"S{sc} stage 1: {len(lr_grid)} learning rates ({act})"); ax.legend(fontsize=8)
            ax = axs[1]
            im = ax.imshow(grid2, cmap="viridis_r", aspect="auto")
            ax.set_xticks(range(len(hid_grid)), hid_grid, fontsize=7); ax.set_yticks(range(len(depth_grid)), depth_grid)
            ax.set_xlabel("neurons per layer"); ax.set_ylabel("layers")
            ax.scatter([bj], [bi], s=120, facecolors="none", edgecolors="#E4572E", linewidths=2)
            ax.set_title(f"S{sc} stage 2: layers x neurons (lr {lr1:.1e})"); fig.colorbar(im, ax=ax, label="validation N-RMSE (lower = better, yellow)")
            ax = axs[2]
            ax.plot(lr_ref, v3, "o-", color="#1C7293")
            ax.scatter([lr3], [v3[i3]], s=90, color="#E4572E", zorder=5)
            ax.set_xscale("log"); ax.set_xlabel("learning rate (log)"); ax.set_ylabel("validation N-RMSE")
            ax.set_title(f"S{sc} stage 3: refined learning rate ({d2} x {h2})")
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"finegrid_s{sc}.png"), dpi=150); plt.close(fig)
        except Exception as e:
            log(f"(plot skipped: {e})")
        for sd in a.seeds:
            jobs_final.append(("RSMix", sd, sc, pack, dict(base_opts, hp=dict(final, router=False), tag="-tuned")))
            jobs_final.append(("RSMix-uniform", sd, sc, pack, dict(base_opts, hp={})))
    log("\n=== Fine grid: test run of the chosen settings vs. the defaults (first use of the test days) ===")
    return jobs_final


def run_kula(a, log):
    from scipy import stats
    series = a.protocol == "series"
    if series:
        df, basic, val_days, test_days, at = load_series(a, log)
    else:
        df = load_kula(a.file)
        log(f"Kula protocol: {len(df)} rows from {df.index[0]} to {df.index[-1]}, cov_mode={a.cov_mode}, "
            f"retrain={a.retrain}")
        t = df.index
        def at(day):
            return int(np.searchsorted(t, pd.Timestamp(day)))
        val_days = pd.date_range(pd.Timestamp(KULA_VAL_END) - pd.Timedelta(days=a.val_days - 1), KULA_VAL_END, freq="D")
        test_days = [d for d in pd.date_range(KULA_TEST_START, KULA_TEST_END, freq="D") if at(d) + 96 <= len(df)]
        basic = list(KULA_BASIC.values())
    log(f"Validation {val_days[0].date()} -> {val_days[-1].date()} ({len(val_days)} days); "
        f"test {test_days[0].date()} -> {test_days[-1].date()} ({len(test_days)} days); "
        f"cov_mode={a.cov_mode}, retrain={a.retrain}")
    ext = ["DoW_sin", "DoW_cos", "WoH", "QoD_sin", "QoD_cos"]
    first_val = at(val_days[0])
    base_hp = {}
    if a.hp_json:
        with open(a.hp_json) as f:
            base_hp = dict(json.load(f).get("params", {}))
        base_hp.pop("subs", None); base_hp.pop("router", None)
        log(f"Base settings from {a.hp_json}: {base_hp}")
    base_hp.update({k: v for k, v in dict(act=a.act, depth=a.depth, hid=a.hid, lr=a.lr).items() if v is not None})
    jobs = []
    for sc in a.scenarios:
        L, extended = KULA_SCEN[sc]
        cols = basic + (ext if extended else [])
        C = df[cols].to_numpy(np.float32)
        C = (C - C[:first_val].mean(0)) / (C[:first_val].std(0) + 1e-8)
        y = df["T_HC"].to_numpy(np.float32)
        idx_of = {"val": [at(d) for d in val_days], "test": [at(d) for d in test_days]}
        pack = (y, C.astype(np.float32), idx_of, L, 96)
        n_w, _, devs = plan_workers(1, a.max_workers)
        base_opts = dict(cov_mode=a.cov_mode, retrain=a.retrain, epochs=a.epochs, patience=a.patience,
                         ft_epochs=a.ft_epochs, ft_frac=a.ft_frac, n_known=len(ext) if extended else 0,
                         valid=SERIES_INFO.get("valid") if series else None)
        if a.sensitivity:
            for factor, values in SENS_GRID.items():
                for v in values:
                    hp = dict(base_hp, **{factor: v})
                    for sd in a.seeds:
                        jobs.append(("RSMix-uniform", sd, sc, pack + (devs[0],),
                                     dict(base_opts, hp=hp, tag=f"|{factor}={v}")))
            continue
        for m in a.models:
            for sd in a.seeds:
                jobs.append((m, sd, sc, pack + (devs[0],), dict(base_opts, hp=dict(base_hp))))
    if a.tune:
        jobs = tune_kula(a, log, df, at, val_days, test_days, basic, ext, first_val)
    if a.select:
        jobs = select_kula(a, log, df, at, val_days, test_days, basic, ext, first_val, base_hp)
    if a.finegrid:
        jobs = finegrid_kula(a, log, df, at, val_days, test_days, basic, ext, first_val)
    res = parallel_map(run_kula_job, jobs, log, a.max_workers)
    if a.select:
        plot_learning_curves(res, a, log)
    if a.sensitivity:
        sensitivity_report(res, a, log, base_hp)
        return


    rows = []
    for r in res:
        rows.append(dict(scenario=r["scenario"], model=r["model"], seed=r["seed"],
                         val=r["val_rmse"], test=r["daily_rmse"].mean(), mae=r["daily_mae"].mean(),
                         params=r["params"], sec=r["seconds"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "kula_runs.csv"), index=False)
    pd.DataFrame([dict(scenario=r["scenario"], model=r["model"], seed=r["seed"], day=str(d.date()),
                       rmse=x, mae=m_) for r in res
                  for d, x, m_ in zip(test_days, r["daily_rmse"], r["daily_mae"])]) \
        .to_csv(os.path.join(a.out, "kula_daily.csv"), index=False)
    for sc in a.scenarios:
        L, extended = KULA_SCEN[sc]
        log(f"\n=== Scenario {sc}: {L}-step history, {'basic + ext' if extended else 'basic'} "
            f"(test N-RMSE = mean of {len(test_days)} daily RMSEs) ===")
        g = tab[tab.scenario == sc].groupby("model").agg(
            test=("test", "mean"), test_sd=("test", "std"), val=("val", "mean"),
            MAE=("mae", "mean"), params=("params", "first"), sec=("sec", "mean")).sort_values("test")
        log(g.round(4).to_string())
        if series:
            sd_ = SERIES_INFO["sd"]
            log(f"  (RMSE in original units = N-RMSE x {sd_:.3f};  MAE column also normalised)")
            best_base = g.drop([m for m in g.index if m.startswith(("RSMix", "PRS"))], errors="ignore")
            if len(best_base):
                bb, bv = best_base["test"].idxmin(), best_base["test"].min()
                for m in g.index:
                    v = g.loc[m, "test"]
                    log(f"  {m:14s} {v:.4f}  ({v * sd_:.3f} in original units)  vs best baseline {bb} {100 * (v / bv - 1):+.1f}%")
        else:
            pb = min(v for (m, s_), v in KULA_PAPER.items() if s_ == sc)
            tb = min(v for (m, s_), v in KULA_TUNED.items() if s_ == sc)
            log(f"  Benchmarks: paper best {pb:.4f} | our tuned TiDE/TSMixer/XGBoost best {tb:.4f}")
            for m in g.index:
                v = g.loc[m, "test"]
                log(f"  {m:14s} {v:.4f}  vs paper best {100 * (v / pb - 1):+.1f}%   vs tuned best {100 * (v / tb - 1):+.1f}%")
        main_m = next((m for m in ("RSMix-tuned", "RSMix-H", "RSMix-uniform", "RSMix") if m in g.index), None)
        if main_m:
            d_rs = np.mean([r["daily_rmse"] for r in res if r["model"] == main_m and r["scenario"] == sc], 0)
            log(f"  Paired tests on daily N-RMSE ({main_m} vs model): t-test p | Kula two-sample t-test p")
            for m in g.index:
                if m == main_m:
                    continue
                d_m = np.mean([r["daily_rmse"] for r in res if r["model"] == m and r["scenario"] == sc], 0)
                p_pair = stats.ttest_rel(d_rs, d_m).pvalue
                p_two = stats.ttest_ind(d_rs, d_m).pvalue
                better = f"{main_m} better" if d_rs.mean() < d_m.mean() else f"{main_m} worse"
                log(f"    vs {m:14s} paired p={p_pair:.3g} | two-sample p={p_two:.3g}  ({better}"
                    f"{', significant at 0.1' if p_pair < 0.1 else ''})")
            r0 = next((r for r in res if r["model"] == main_m and r["scenario"] == sc and "router" in r), None)
            if r0: log(f"  {main_m} expert weights: " + ", ".join(f"{n_}={w:.3f}" for n_, w in zip(r0["router_names"], r0["router"])))
    log("\nNote: the per-day results are in kula_daily.csv. For paired tests against the tuned\n"
        "TiDE/TSMixer/XGBoost, merge it with their daily_*.csv files on the 'day' column.")


IL_FREQ, IL_DAY = "10min", 144
IL_MEASURED = ["CPU_Load", "Power", "Network_RX", "Network_TX", "Ram_Used", "No_Of_Running_vms",
               "CPU_cores_used", "Fan_speed1", "Fan_speed2", "Fan_speed3", "Fan_speed4",
               "CPU1_Temperature", "CPU2_Temperature", "Inlet_Temperature"]
IL_CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "weekend"]
IL_SCEN = {1: (1008, False), 2: (1008, True), 3: (144, True)}


def load_ilager(path, target, max_servers, log):
    head = pd.read_csv(path, nrows=5).columns
    use = ["Series", "Time"] + [c for c in IL_MEASURED if c in head]
    df = pd.read_csv(path, usecols=use)
    df["Time"] = pd.to_datetime(df["Time"]).dt.floor(IL_FREQ)
    df = df.drop_duplicates(["Series", "Time"]).sort_values(["Series", "Time"])
    if target == "auto":
        target = "inlet" if "Inlet_Temperature" in head and df["Inlet_Temperature"].notna().mean() > 0.3 else "cpu"
    if target == "inlet":
        df["y"] = df["Inlet_Temperature"]
        covs = [c for c in IL_MEASURED if c in head and c != "Inlet_Temperature"]
    else:
        df["y"] = df[["CPU1_Temperature", "CPU2_Temperature"]].max(axis=1)
        covs = [c for c in IL_MEASURED if c in head and c not in ("CPU1_Temperature", "CPU2_Temperature")]
    covs = [c for c in covs if df[c].notna().mean() > 0.5]


    y = df["y"]
    bad = (y < -30) | (y > 150)
    med = y[~bad].median(); mad = (y[~bad] - med).abs().median() + 1e-6
    bad |= (y - med).abs() > 15 * 1.4826 * mad
    if bad.sum():
        log(f"Removed {int(bad.sum())} implausible target readings "
            f"(kept range {y[~bad].min():.1f} to {y[~bad].max():.1f})")
    df.loc[bad, "y"] = np.nan
    servers = []
    for sid, g in df.groupby("Series"):
        g = g.set_index("Time")[["y"] + covs]
        real = g["y"].dropna()
        if real.empty:
            continue
        g = g.loc[real.index.min(): real.index.max()].asfreq(IL_FREQ)
        mask = g["y"].notna().to_numpy()
        if mask.mean() < 0.5 or len(g) < 7 * IL_DAY:
            continue
        g = g.interpolate("time", limit_direction="both").ffill().bfill()
        servers.append((sid, g.astype(np.float32), mask))
    if max_servers:
        servers = servers[:max_servers]
    log(f"Ilager file '{os.path.basename(path)}': target = {'Inlet_Temperature' if target == 'inlet' else 'max(CPU1, CPU2) temperature'}, "
        f"{len(servers)} servers kept, drivers: {covs}")
    return servers, covs, target


def run_ilager_job(job):
    name, seed, scen, pack, opts = job
    (y_np, X_np, m_np, t_np, ranges, L, H, nk, cut, dev) = pack
    device = torch.device(dev)
    global DEVICE
    DEVICE = device
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    y = torch.tensor(y_np, device=device); X = torch.tensor(X_np, device=device)
    lag = H
    rng = np.random.default_rng(seed)

    def starts_before(end_time):
        out = []
        for (o, n) in ranges:
            s0, s1 = o + max(L, lag), o + n - H
            if s1 < s0:
                continue
            ss = np.arange(s0, s1 + 1)
            out.append(ss[t_np[ss + H - 1] < end_time])
        return np.concatenate(out) if out else np.zeros(0, int)
    def starts_at(day_time):
        out = []
        for (o, n) in ranges:
            i = o + np.searchsorted(t_np[o:o + n], day_time)
            if i < o + n and t_np[i] == day_time and i - max(L, lag) >= o and i + H <= o + n:
                out.append(i)
        return np.array(out, int)
    def sample(ss, k):
        return ss if len(ss) <= k else rng.choice(ss, k, replace=False)
    def day_scores(model, st):
        if len(st) == 0:
            return np.nan, np.nan
        ds = IdxWindows(y, X, nk, st, L, H, lag)
        q, yt = predict(model, ds)
        msk = m_np[st[:, None] + np.arange(H)]
        e = (q[..., 1] - yt)[msk]
        return float(np.sqrt((e ** 2).mean())), float(np.abs(e).mean())

    P = IL_DAY
    hp = opts.get("hp") or {}
    subs = [l for l in (144, 288, 576, 1008) if l <= L] or [L]
    model = build_model(name, L, H, P, X.shape[1], subs, hp).to(device)
    params = [p for p in model.parameters() if p.numel() > 1]
    val_days, test_days = opts["val_days"], opts["test_days"]
    val_sets = [starts_at(d) for d in val_days]
    def val_score():
        r = [day_scores(model, st)[0] for st in val_sets if len(st)]
        return float(np.mean(r)) if r else float("nan")
    if params:
        opt = torch.optim.AdamW(model.parameters(), lr=hp.get("lr", 1e-3), weight_decay=hp.get("wd", 1e-4))
        pool_tr = starts_before(val_days[0])
        best, bad, state = float("inf"), 0, None
        for ep in range(opts["epochs"]):
            _train_epochs(model, IdxWindows(y, X, nk, sample(pool_tr, opts["epoch_samples"]), L, H, lag), opt, 1, 256)
            v = val_score()
            if v < best - 1e-6:
                best, bad, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= opts["patience"]:
                    break
        model.load_state_dict(state)
        val_rmse = best
        ft = torch.optim.AdamW(model.parameters(), lr=hp.get("lr", 1e-3) * 0.3, weight_decay=hp.get("wd", 1e-4))
    else:
        val_rmse = val_score()
    rm, ma = [], []
    for i, d in enumerate(test_days):
        if params and i % opts["retrain_days"] == 0:
            _train_epochs(model, IdxWindows(y, X, nk, sample(starts_before(d), opts["ft_samples"]), L, H, lag),
                          ft, opts["ft_epochs"], 256)
        r, m_ = day_scores(model, starts_at(d))
        rm.append(r); ma.append(m_)
    out = dict(model=name, seed=seed, scenario=scen, val_rmse=val_rmse,
               daily_rmse=np.array(rm), daily_mae=np.array(ma), err=None,
               params=sum(p.numel() for p in params), seconds=time.time() - t0)
    return out


def run_ilager(a, log):
    from scipy import stats
    servers, covs, target = load_ilager(a.file, a.ilager_target, a.max_servers, log)
    if not servers:
        sys.exit("No usable servers found.")
    first = min(g.index.min() for _, g, _ in servers).ceil("D")
    last = max(g.index.max() for _, g, _ in servers).floor("D") - pd.Timedelta("1D")
    days = pd.date_range(first, last, freq="D")
    n_test = int(round(len(days) * 0.3))
    test_days, rest = days[-n_test:], days[:-n_test]
    val_days = rest[-a.val_days:]
    log(f"Days {days[0].date()} -> {days[-1].date()}: validation {val_days[0].date()} -> {val_days[-1].date()} "
        f"({len(val_days)} d), test {test_days[0].date()} -> {test_days[-1].date()} ({len(test_days)} d)")

    cut0 = val_days[0]
    Y, M, T, Xm, ranges, o = [], [], [], [], [], 0
    for _, g, mask in servers:
        Y.append(g["y"].to_numpy()); M.append(mask); T.append(g.index.values.astype("datetime64[ns]"))
        Xm.append(g[covs].to_numpy()); ranges.append((o, len(g))); o += len(g)
    Y, M, T, Xm = np.concatenate(Y), np.concatenate(M), np.concatenate(T), np.concatenate(Xm)
    pre = T < np.datetime64(cut0)
    mu, sig = float(Y[pre & M].mean()), float(Y[pre & M].std())
    log(f"sigma_pre of the target = {sig:.4f}, mean {mu:.2f} (used for N-RMSE; MAE is reported in original units)")
    yn = ((Y - mu) / sig).astype(np.float32)
    Xm = ((Xm - Xm[pre].mean(0)) / (Xm[pre].std(0) + 1e-8)).astype(np.float32)
    ti = pd.DatetimeIndex(T)
    hh = ti.hour + ti.minute / 60; dw = ti.dayofweek
    cal = np.stack([np.sin(2 * np.pi * hh / 24), np.cos(2 * np.pi * hh / 24),
                    np.sin(2 * np.pi * dw / 7), np.cos(2 * np.pi * dw / 7), (dw >= 5).astype(float)], 1).astype(np.float32)
    jobs = []
    _, _, devs = plan_workers(1, a.max_workers)
    for sc in a.scenarios:
        L, extended = IL_SCEN[sc]
        X = np.concatenate([Xm, cal], 1) if extended else Xm
        nk = cal.shape[1] if extended else 0
        pack = (yn, X, M, T, ranges, L, IL_DAY, nk, None, devs[0])
        for m in a.models:
            for sd in a.seeds:
                jobs.append((m, sd, sc, pack, dict(val_days=[np.datetime64(d) for d in val_days],
                                                   test_days=[np.datetime64(d) for d in test_days],
                                                   epochs=a.epochs, patience=a.patience,
                                                   epoch_samples=a.epoch_samples, ft_samples=a.ft_samples,
                                                   ft_epochs=a.ft_epochs, retrain_days=a.retrain_days,
                                                   hp={k: v for k, v in dict(act=a.act, depth=a.depth, hid=a.hid,
                                                                             lr=a.lr).items() if v is not None})))
    res = parallel_map(run_ilager_job, jobs, log, a.max_workers)
    rows = [dict(scenario=r["scenario"], model=r["model"], seed=r["seed"], val=r["val_rmse"],
                 test=np.nanmean(r["daily_rmse"]), mae=np.nanmean(r["daily_mae"]) * sig,
                 params=r["params"], sec=r["seconds"]) for r in res]
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "kula_runs.csv"), index=False)
    pd.DataFrame([dict(scenario=r["scenario"], model=r["model"], seed=r["seed"], day=str(pd.Timestamp(d).date()),
                       rmse=x, mae=m_ * sig) for r in res
                  for d, x, m_ in zip(test_days, r["daily_rmse"], r["daily_mae"])]) \
        .to_csv(os.path.join(a.out, "kula_daily.csv"), index=False)
    bench = {}
    if a.bench:
        import json
        bench = {int(k): v for k, v in json.load(open(a.bench)).items()}
    for sc in a.scenarios:
        L, extended = IL_SCEN[sc]
        log(f"\n=== Scenario {sc}: {L}-step history, {'basic + calendar' if extended else 'basic'} "
            f"(N-RMSE = mean daily RMSE / sigma_pre; MAE in original units) ===")
        g = tab[tab.scenario == sc].groupby("model").agg(
            test=("test", "mean"), test_sd=("test", "std"), val=("val", "mean"),
            MAE=("mae", "mean"), params=("params", "first"), sec=("sec", "mean")).sort_values("test")
        log(g.round(4).to_string())
        if sc in bench:
            for bm, bv in bench[sc].items():
                log(f"  earlier pipeline {bm:12s} {bv:.4f}")
            bb = min(bench[sc].values())
            for m in g.index:
                log(f"  {m:14s} {g.loc[m, 'test']:.4f}  vs earlier best {100 * (g.loc[m, 'test'] / bb - 1):+.1f}%")
        main_m = next((m for m in ("RSMix-uniform", "RSMix") if m in g.index), None)
        if main_m:
            d_rs = np.nanmean([r["daily_rmse"] for r in res if r["model"] == main_m and r["scenario"] == sc], 0)
            log(f"  Paired tests on daily N-RMSE ({main_m} vs model):")
            for m in g.index:
                if m == main_m:
                    continue
                d_m = np.nanmean([r["daily_rmse"] for r in res if r["model"] == m and r["scenario"] == sc], 0)
                ok = ~np.isnan(d_rs) & ~np.isnan(d_m)
                p = stats.ttest_rel(d_rs[ok], d_m[ok]).pvalue
                log(f"    vs {m:14s} p={p:.3g}  ({main_m} {'better' if d_rs[ok].mean() < d_m[ok].mean() else 'worse'}"
                    f"{', significant at 0.05' if p < 0.05 else ''}; wins {int((d_rs[ok] < d_m[ok]).sum())}/{ok.sum()} days)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--target"); ap.add_argument("--horizon", type=int); ap.add_argument("--lookback", type=int)
    ap.add_argument("--protocol", choices=["auto", "ett", "kula", "ilager", "series"], default="auto",
                    help="series = the Kula S1/S2/S3 evaluation on any 15-minute CSV (time first, --target)")
    ap.add_argument("--test_frac", type=float, default=0.2, help="series: share of complete days used as test")
    ap.add_argument("--drop", nargs="+", help="series: columns NOT to use as drivers")
    ap.add_argument("--ilager_target", choices=["auto", "inlet", "cpu"], default="auto",
                    help="ilager: auto = Inlet_Temperature if present (D1), else max CPU temperature (D2)")
    ap.add_argument("--max_servers", type=int, help="ilager: use only the first N servers (quick tests)")
    ap.add_argument("--retrain_days", type=int, default=7, help="ilager: retrain every N test days")
    ap.add_argument("--epoch_samples", type=int, default=20000, help="ilager: windows sampled per epoch")
    ap.add_argument("--ft_samples", type=int, default=10000, help="ilager: windows per retraining")
    ap.add_argument("--bench", help="ilager: JSON {scenario: {model: N-RMSE}} of the earlier pipeline")
    ap.add_argument("--scenarios", type=int, nargs="+", default=[1, 2, 3], help="kula protocol only")
    ap.add_argument("--cov_mode", choices=["future", "past"], default="future", help="kula protocol only")
    ap.add_argument("--retrain", choices=["daily", "weekly", "once"], default="daily", help="kula / series protocols")
    ap.add_argument("--val_days", type=int, default=14, help="kula protocol only")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--tune", type=int, default=0, help="kula: Optuna trials per scenario for RSMix (0 = no tuning)")
    ap.add_argument("--act", choices=["gelu", "tanh"], help="activation of the small networks (default gelu)")
    ap.add_argument("--depth", type=int, help="hidden layers in the small networks (default 1)")
    ap.add_argument("--hid", type=int, help="neurons per hidden layer (default 32)")
    ap.add_argument("--lr", type=float, help="learning rate (default 0.001)")
    ap.add_argument("--hp_json", help="kula: start from settings saved by tuning (best_*.json)")
    ap.add_argument("--select", action="store_true",
                    help="kula: two-stage test-blind selection - validation-only curves for lr, depth, hid, "
                         "epochs, act, n_grid; choose by validation; then ONE test run of the chosen settings")
    ap.add_argument("--finegrid", action="store_true",
                    help="kula: dense staged search - 100 learning rates (1e-5..1e-1, geometric), then layers 1-5 x "
                         "neurons 8-512, then refined learning rate; tanh by default; validation only; then one test run")
    ap.add_argument("--quick_grid", action="store_true", help="tiny version of --finegrid for testing")
    ap.add_argument("--grid_margin", type=float, default=0.01,
                    help="--finegrid: required validation improvement over the defaults (default 0.01 = 1%%)")
    ap.add_argument("--select_seeds", type=int, nargs="+", default=[0, 1],
                    help="kula --select: seeds averaged per point of the validation curves")
    ap.add_argument("--sensitivity", action="store_true",
                    help="kula: one-factor-at-a-time study around the base settings (lr, depth, hid, "
                         "epochs, act, n_grid), validation and test reported for every value")
    ap.add_argument("--tune_robust", action="store_true",
                    help="kula: robust tuning - early stopping on the 7 days before validation, trials scored by "
                         "walking through the validation days with daily retraining, 2 seeds per trial, smaller search space")
    ap.add_argument("--ft_epochs", type=int, default=1, help="kula: fine-tune epochs per day")
    ap.add_argument("--ft_frac", type=float, default=0.25, help="kula: share of windows per fine-tune epoch")
    ap.add_argument("--univariate", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--sheet", default=0); ap.add_argument("--out", default="rsmix_out")
    ap.add_argument("--max_workers", type=int); ap.add_argument("--max_threads", type=int)
    ap.add_argument("--gpu_workers", type=int, default=1,
                    help="worker processes sharing each GPU (default 1); 2-4 speeds up many small jobs")
    ap.add_argument("--profile_only", action="store_true")
    a = ap.parse_args()
    global _THREADS, GPU_WORKERS
    GPU_WORKERS = max(1, a.gpu_workers)
    if a.max_threads:
        _THREADS = min(_THREADS, a.max_threads); torch.set_num_threads(_THREADS)
    os.makedirs(a.out, exist_ok=True)
    lines = []
    def log(msg):
        print(msg, flush=True); lines.append(msg)

    log(f"Hardware: {_THREADS} usable core(s), device={DEVICE}")
    if a.protocol == "ilager":
        a.models = a.models or ["SeasonalNaive", "RLinear", "DLinear", "RSMix-uniform", "RSMix-noPRS", "PRS-only"]
        a.epochs = min(a.epochs, 40)
        run_ilager(a, log)
        with open(os.path.join(a.out, "report.txt"), "w") as f:
            f.write("\n".join(lines))
        log(f"Wrote {a.out}/report.txt, kula_runs.csv, kula_daily.csv")
        return
    if a.protocol in ("kula", "series"):
        a.models = a.models or ["SeasonalNaive", "RLinear", "DLinear", "RSMix", "RSMix-noPRS",
                                "RSMix-uniform", "PRS-only"] + (["RSMix-H"] if a.protocol == "series" else [])
        run_kula(a, log)
        with open(os.path.join(a.out, "report.txt"), "w") as f:
            f.write("\n".join(lines))
        return
    a.models = a.models or ALL_MODELS
    sheet = int(a.sheet) if str(a.sheet).isdigit() else a.sheet
    df = load_table(a.file, sheet)
    log(f"Loaded '{a.file}': {df.shape[0]} rows x {df.shape[1]} columns")
    kind, c0, parsed = inspect_first_column(df, log)
    step = None
    if kind == "time":
        df[c0] = parsed; df = df.dropna(subset=[c0]); df, step = regularise_time(df, c0, log)
    elif kind == "step":
        df = df.sort_values(c0)
    df = df.reset_index(drop=True)
    X = profile_columns(df, skip={c0} if kind != "none" else set(), log=log)
    if X.shape[1] == 0:
        sys.exit("No varying numeric parameters found.")
    target = a.target or X.columns[-1]
    if target not in X.columns:
        sys.exit(f"Target '{target}' not among varying parameters: {list(X.columns)}")
    covs = [] if a.univariate else [c for c in X.columns if c != target]
    log(f"Target: '{target}'   Drivers ({len(covs)}): {covs}")

    n = len(X)
    if a.protocol == "ett":
        per_day = int(round(pd.Timedelta("1D") / step)) if step is not None else 24
        mth = 30 * per_day
        a_tr, a_va, n = 12 * mth, 16 * mth, min(n, 20 * mth)
        X, df = X.iloc[:n], df.iloc[:n]
        log(f"ETT protocol: train {a_tr}, val {a_va - a_tr}, test {n - a_va} rows")
    else:
        a_tr, a_va = int(n * 0.7), int(n * 0.8)
    y_raw = X[target].to_numpy(np.float32)
    P = detect_period(y_raw[:a_tr], max_period=min(1000, a_tr // 4), log=log, step=step)
    H = a.horizon or (P if P > 1 else 24)
    L = a.lookback or max(2 * H, min(4 * max(P, 1) if P > 1 else 4 * H, a_tr // 5))
    subs = sorted({min(L, m) for m in [max(P, H // 2), 2 * max(P, H // 2), L]})
    log(f"Horizon {H}, lookback {L}, linear experts on lookbacks {subs}")
    if a.profile_only:
        return

    mu_y, sd_y = y_raw[:a_tr].mean(), y_raw[:a_tr].std() + 1e-8
    y = ((y_raw - mu_y) / sd_y).astype(np.float32)
    C = X[covs].to_numpy(np.float32) if covs else np.zeros((n, 0), np.float32)
    if kind == "time" and not a.univariate:
        C = np.concatenate([C, calendar_features(df[c0]).to_numpy(np.float32)], 1)
    if C.shape[1]:
        C = ((C - C[:a_tr].mean(0)) / (C[:a_tr].std(0) + 1e-8)).astype(np.float32)

    pack = (y, C, (a_tr, a_va, n), L, H, P, subs)
    jobs = [(m, s) for m in a.models for s in a.seeds]
    res = run_all(jobs, pack, a.epochs, a.max_workers, log)


    tab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("err", "router", "time_constants", "model_obj")}
                        for r in res])
    agg = tab.groupby("model").agg(MAE=("MAE", "mean"), MAE_sd=("MAE", "std"),
                                   MSE=("MSE", "mean"), MSE_sd=("MSE", "std"),
                                   cov80=("cov80", "mean"), covP90_ACI=("covP90_ACI", "mean"),
                                   params=("params", "first"), sec=("seconds", "mean")).sort_values("MAE")
    log("\n=== Test results (normalised units; mean and std over seeds) ===")
    log(agg.round(4).to_string())
    log(f"(original units: multiply MAE by {sd_y:.4f})")
    tab.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    agg.to_csv(os.path.join(a.out, "summary.csv"))

    if "RSMix" in a.models:
        log("\n=== Diebold-Mariano test: RSMix vs. each model (seed-averaged errors) ===")
        err = {}
        for r in res:
            err.setdefault(r["model"], []).append(r["err"])
        e_rs = np.mean(err["RSMix"], 0)
        for mname, es in err.items():
            if mname == "RSMix":
                continue
            st, p = diebold_mariano(e_rs, np.mean(es, 0), H)
            verdict = "RSMix better" if st < 0 and p < 0.05 else ("RSMix worse" if st > 0 and p < 0.05 else "no significant difference")
            log(f"  vs {mname:14s} DM = {st:+.2f}, p = {p:.3g}  -> {verdict}")
        r0 = next(r for r in res if r["model"] == "RSMix")
        names = [f"linear-{l}" for l in subs] + ["seasonal-naive", "PRS-physics"]
        log("\nRSMix mean router weights: " + ", ".join(f"{n_}={w:.3f}" for n_, w in zip(names, r0["router"])))
        log("Dominant relaxation time constants: " + ", ".join(
            f"{tc:.1f} steps (weight {w:.3f})" for tc, w in r0["time_constants"]))


        m = build_model("RSMix", L, H, P, C.shape[1], subs)
        m.load_state_dict(r0["model_obj"]); m.eval()
        with torch.inference_mode():
            lag = P if P >= H else max(P, 1) * math.ceil(H / max(P, 1))
            q = m(torch.tensor(y[-L:]).unsqueeze(0), torch.tensor(C[-L:]).unsqueeze(0),
                  torch.tensor(C[n - lag:n - lag + H]).unsqueeze(0))[0].numpy() * sd_y + mu_y
        idx = pd.date_range(df[c0].iloc[-1] + step, periods=H, freq=step) \
            if kind == "time" and step is not None else np.arange(n, n + H)
        pd.DataFrame({"time": idx, "P10": q[:, 0], "P50": q[:, 1], "P90": q[:, 2]}) \
            .to_csv(os.path.join(a.out, "forecast.csv"), index=False)
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(lines))
    log(f"\nWrote {a.out}/summary.csv, runs.csv, forecast.csv, report.txt")


if __name__ == "__main__":
    main()
