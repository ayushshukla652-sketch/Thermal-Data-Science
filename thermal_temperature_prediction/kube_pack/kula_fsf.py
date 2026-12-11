"""FSF on the Kula et al. (Energies 2025) dataset, in their protocol, against their published numbers (20 Nov).
    python kula_fsf.py [cores=18-19]          (CPU, 1 BLAS thread)
Data: C:\\Projects\\ayush.s\\prob1.csv (their standardised data, 15-min). Target: hot-corridor temperature (TLHC).
Split as in rsmix_final.run_kula: stable data from 2023-03-07, 14 validation days ending 2023-04-29,
test 2023-04-30 .. 2023-06-22. Metric: N-RMSE = mean over test days of the daily RMSE on the standardised target,
the number reported in the paper (TiDE best: 0.127).
CORRECTION (22 Nov): Kula et al. do NOT state whether the forecast-day drivers were measured values; giving the model
the measured forecast-day drivers was OUR choice in September. So FSF is run in two information settings:
  * measured forecast-day drivers (our September choice; an upper bound, not necessarily like-for-like with the paper)
  * FSF-0: NO forecast-day driver values at all (past data + calendar only) - strictly realistic, so any win over the
    published numbers holds whatever the paper did.
Two FSF test protocols: trained once (as the paper) and refitted every 14 test days (as our benchmark).
Out: fliess_exp/kula_fsf.csv"""
import os, sys, time
for a in sys.argv[1:]:
    if a.startswith("cores="):
        os.environ["FSF_CORES"] = a.split("=", 1)[1]
os.environ.setdefault("FSF_CORES", "18-19")
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F
import fsf_bench as FB
R = F.B.R
H = 96


class KulaData:
    """the small part of benchmark_all.Data that FSF uses, for the Kula dataset"""
    def __init__(self, path, val_days=14):
        df = R.load_kula(path)
        self.df, t = df, df.index
        at = lambda d: int(np.searchsorted(t, pd.Timestamp(d)))
        vd = pd.date_range(pd.Timestamp(R.KULA_VAL_END) - pd.Timedelta(days=val_days - 1), R.KULA_VAL_END, freq="D")
        td = [d for d in pd.date_range(R.KULA_TEST_START, R.KULA_TEST_END, freq="D") if at(d) + H <= len(df)]
        self.val_idx, self.test_idx = np.array([at(d) for d in vd]), np.array([at(d) for d in td])
        self.first_val, self.first_test = int(self.val_idx[0]), int(self.test_idx[0])
        self.y = df["T_HC"].to_numpy(np.float64)
        self.drivers = list(R.KULA_BASIC.values())
        self.ext = ["DoW_sin", "DoW_cos", "WoH", "QoD_sin", "QoD_cos"]
        self.sd, self.mu = 1.0, 0.0                      # already standardised by the authors
        self.valid = np.isfinite(self.y)

    def scenario(self, sc):
        L, ext = R.KULA_SCEN[sc]
        cols = self.drivers + (self.ext if ext else [])
        C = self.df[cols].to_numpy(np.float64)
        C = (C - C[:self.first_val].mean(0)) / (C[:self.first_val].std(0) + 1e-8)
        return L, ext, C, (len(self.ext) if ext else 0)

    def train_starts(self, end, L, stride=1):
        r = np.arange(L, end - H + 1)
        return r[self.valid[r]][::stride]


def main():
    D = KulaData(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "prob1.csv"))
    print(f"Kula data: {len(D.y)} rows {D.df.index[0]} -> {D.df.index[-1]}; val {len(D.val_idx)} d, test {len(D.test_idx)} d",
          flush=True)
    truth = D.y[D.test_idx[:, None] + np.arange(H)]
    nr = lambda e: float(np.sqrt((e ** 2).mean(1)).mean())
    rows = []
    for sc in (1, 2, 3):
        L, ext, C, nk = D.scenario(sc)
        Dn = C.shape[1] - nk
        t0 = time.time()
        (v, M, al, npar), _ = FB.select(D, C, L, Dn, nk, 0, "full", (1, 2, 3), 4)
        t_sel = time.time() - t0
        t1 = time.time()                                  # trained once, like the paper
        m = F.FSF(M, [al], L, Dn, nk, 0).fit(D, C, D.train_starts(D.first_test, L, 4))
        e_once = m.predict(D, C, D.test_idx, al) - truth
        t_once = time.time() - t1
        e_ref, t_ref, _, npar = FB.test(D, C, L, Dn, nk, 0, "full", M, al, 4)
        sn = D.y[D.test_idx[:, None] - H + np.arange(H)] - truth
        pe = D.y[D.test_idx - 1][:, None] - truth
        t2 = time.time()                                  # FSF-0: no forecast-day driver values (strictly realistic)
        (v0, M0, al0, _), _ = FB.select(D, C, L, Dn, nk, 0, "time_path", (1, 2, 3), 4)
        e_0, _, _, _ = FB.test(D, C, L, Dn, nk, 0, "time_path", M0, al0, 4)
        t_0 = time.time() - t2
        for model, e, secs in (("FSF (trained once)", e_once, t_sel + t_once), ("FSF (refit 14 d)", e_ref, t_sel + t_ref),
                               ("FSF-0 past data only (refit 14 d)", e_0, t_0),
                               ("SeasonalNaive", sn, 0.0), ("Persistence", pe, 0.0)):
            rows.append(dict(scenario=sc, model=model, nrmse=nr(e), nmae=float(np.abs(e).mean(1).mean()),
                             daily_sd=float(np.sqrt((e ** 2).mean(1)).std()), depth=M, alpha=al, params=npar,
                             cpu_seconds=round(secs, 1)))
        for mdl in ("TiDE", "TSMixer", "XGBoost"):
            rows.append(dict(scenario=sc, model=f"{mdl} (Kula et al. published)", nrmse=R.KULA_PAPER[(mdl, sc)]))
            rows.append(dict(scenario=sc, model=f"{mdl} (our tuned reproduction)", nrmse=R.KULA_TUNED[(mdl, sc)]))
        print(f"S{sc}: FSF once {nr(e_once):.4f} | refit {nr(e_ref):.4f} | depth {M} alpha {al:g} {npar} params "
              f"{t_sel + t_once:.0f}s | published best {min(R.KULA_PAPER[(m_, sc)] for m_ in ('TiDE', 'TSMixer', 'XGBoost')):.3f}"
              f" | SeasonalNaive {nr(sn):.4f} Persistence {nr(pe):.4f}", flush=True)
    out = pd.DataFrame(rows)
    out.round(5).to_csv(os.path.join(HERE, "fliess_exp", "kula_fsf.csv"), index=False)
    print(out.pivot_table(index="model", columns="scenario", values="nrmse").round(4).sort_values(1).to_string())


if __name__ == "__main__":
    main()
