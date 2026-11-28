"""Expected-signature FSF (ES-FSF), prototype 21 Nov 2026.
Idea: FSF writes the next-day temperature as sum_w sum_j theta_wj z_j S^w(U), linear in the signature S of the
forecast-day input path, with state-dependent weights (Chen-Fliess). When the forecast-day inputs are NOT known (the
realistic setting), the mean-square-optimal forecast is therefore the same functional applied to the CONDITIONAL
EXPECTED SIGNATURE E[S^w(U) | past] (z is known at the origin). So the realistic forecaster only needs a forecast of
the expected signature of tomorrow's input path, learned here by multi-output ridge regression from past features.
  stage 1  E[S | past] ~ ridge( z, yesterday's full-day signature, calendar )          (beta)
  stage 2  A: theta fitted on TRUE signatures (physical weights), applied to the expected signature
           B: theta fitted directly on the expected-signature features (two-stage least squares)
  depth M, beta, alpha and A/B are chosen on the validation days only; test refit every 14 days (benchmark protocol).
    python es_fsf.py <a2|m100>      -> fliess_exp/es_fsf_<ds>.csv, fliess_exp/err_es_fsf_<ds>_S<sc>.npy"""
import os, sys, time, argparse
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
import numpy as np, pandas as pd
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fliess_forecaster as F
psutil.Process().cpu_affinity(list(range(psutil.cpu_count())))
B = F.B
H = 96
DS = {"m100": ("m100_racks_15min.csv", "T_inlet", 14), "a2": ("a2_outlet_15min.csv", "T_outlet", 60)}
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
BETAS = [0.1, 1.0, 10.0, 100.0]


def log(m):
    print(time.strftime("[%H:%M:%S] ") + m, flush=True)


class ESFSF:
    def __init__(self, M, L, Dn, nk):
        self.M, self.L, self.Dn, self.nk = M, L, Dn, nk

    def parts(self, D, C, S):
        S = np.asarray(S)
        sig_true = F.sig_features(D, C, self.Dn, S, self.M, 0)              # (n, H, k) forecast-day path (truth)
        sig_y = F.sig_features(D, C, self.Dn, S, self.M, H)[:, -1, :]       # yesterday's full-day signature
        z, last = F.state_features(D.y, C, self.Dn, S, self.L)
        P = [z, sig_y]
        if self.nk:
            P.append(C[S, -self.nk:].astype(np.float64))
        return sig_true, np.concatenate(P, 1), z, last, F.daily_features(D, C, self.nk, S)

    def fit(self, D, C, S, betas, alphas, chunk=500):
        """accumulate the normal equations of both stages over chunks of training origins"""
        S = np.asarray(S)
        # pass 1: stage-1 normal equations  P -> sig_true (all horizons and words at once)
        PP = PS = Ps = None; n = 0
        for i in range(0, len(S), chunk):
            st, Pm, *_ = self.parts(D, C, S[i:i + chunk])
            Y = st.reshape(len(Pm), -1)
            if PP is None:
                PP, PS, Ps, Ys = np.zeros((Pm.shape[1],) * 2), np.zeros((Pm.shape[1], Y.shape[1])), np.zeros(Pm.shape[1]), np.zeros(Y.shape[1])
            PP += Pm.T @ Pm; PS += Pm.T @ Y; Ps += Pm.sum(0); Ys += Y.sum(0); n += len(Pm)
        pm, ym = Ps / n, Ys / n
        Pc = PP / n - np.outer(pm, pm)
        sd = np.sqrt(np.clip(np.diag(Pc), 1e-12, None)); keep = np.diag(Pc) > 1e-10
        Cs = (PS / n - np.outer(pm, ym))
        self.st1 = {}
        for b in betas:
            G = Pc[np.ix_(keep, keep)] / np.outer(sd[keep], sd[keep])
            W = np.linalg.solve(G + b * np.eye(keep.sum()), Cs[keep] / sd[keep, None])
            Wf = np.zeros((len(pm), Y.shape[1])); Wf[keep] = W / sd[keep, None]
            self.st1[b] = (Wf, ym - pm @ Wf)
        # pass 2: stage-2 normal equations, for A (true signature) and B (expected signature, per beta)
        acc = {}
        for i in range(0, len(S), chunk):
            s = S[i:i + chunk]
            st, Pm, z, last, dly = self.parts(D, C, s)
            Y = (D.y[s[:, None] + np.arange(H)] - last[:, None]).reshape(-1)
            feats = {"A": st}
            for b, (Wf, c) in self.st1.items():
                feats[("B", b)] = (Pm @ Wf + c).reshape(st.shape)
            for key, sg in feats.items():
                X = np.concatenate([(sg[:, :, :, None] * z[:, None, None, :]).reshape(len(s), H, -1), dly], 2)
                X = X.reshape(-1, X.shape[2])
                a = acc.setdefault(key, [np.zeros((X.shape[1],) * 2), np.zeros(X.shape[1]), np.zeros(X.shape[1]), 0.0, 0])
                a[0] += X.T @ X; a[1] += X.sum(0); a[2] += X.T @ Y; a[3] += Y.sum(); a[4] += len(Y)
        self.st2 = {}
        for key, (G, xs, xy, ys, m) in acc.items():
            mx, my = xs / m, ys / m
            Gc = G / m - np.outer(mx, mx); cy = xy / m - mx * my
            sd2 = np.sqrt(np.clip(np.diag(Gc), 1e-12, None)); kp = np.diag(Gc) > 1e-10
            Gs = Gc[np.ix_(kp, kp)] / np.outer(sd2[kp], sd2[kp])
            for al in alphas:
                th = np.linalg.solve(Gs + al * np.eye(kp.sum()), cy[kp] / sd2[kp])
                w = np.zeros(len(mx)); w[kp] = th / sd2[kp]
                self.st2[(key, al)] = (w, my - mx @ w)
        self.n_params = int(len(mx)) + 1 + int(self.st1[betas[0]][0].size)
        return self

    def predict(self, D, C, S, opt, beta, al):
        st, Pm, z, last, dly = self.parts(D, C, np.asarray(S))
        Wf, c = self.st1[beta]
        sg = (Pm @ Wf + c).reshape(st.shape)                                  # expected signature (never the truth)
        X = np.concatenate([(sg[:, :, :, None] * z[:, None, None, :]).reshape(len(S), H, -1), dly], 2)
        w, b = self.st2[("A", al) if opt == "A" else (("B", beta), al)]
        return X @ w + b + last[:, None]


def main():
    key = sys.argv[1]
    csv, target, vd = DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="past", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    D = B.Data(B.A)
    rows = []
    for sc in (1, 2, 3):
        L, ext, C, nk = D.scenario(sc)
        C = np.nan_to_num(C); Dn = C.shape[1] - nk
        t0 = time.time(); best = None
        for M in (1, 2, 3):
            m = ESFSF(M, L, Dn, nk).fit(D, C, D.train_starts(D.first_val, L, 4), BETAS, ALPHAS)
            for opt in ("A", "B"):
                for b in BETAS:
                    for al in ALPHAS:
                        v = F.nrmse(m.predict(D, C, D.val_idx, opt, b, al) - D.y[D.val_idx[:, None] + np.arange(H)])
                        if best is None or v < best[0]:
                            best = (v, M, opt, b, al)
        v, M, opt, b, al = best
        sel_s = time.time() - t0
        t0 = time.time()
        m = ESFSF(M, L, Dn, nk).fit(D, C, D.train_starts(D.first_test, L, 4), [b], [al])
        preds = []
        for k, s in enumerate(D.test_idx):
            if k and k % 14 == 0:
                m = ESFSF(M, L, Dn, nk).fit(D, C, D.train_starts(int(s), L, 4), [b], [al])
            preds.append(m.predict(D, C, [int(s)], opt, b, al)[0])
        err = np.array(preds) - D.y[D.test_idx[:, None] + np.arange(H)]
        np.save(os.path.join(HERE, "fliess_exp", f"err_es_fsf_{key}_S{sc}.npy"), err)
        rm = F.nrmse(err) * D.sd
        rows.append(dict(dataset=key, scenario=sc, depth=M, option=opt, beta=b, alpha=al, val_rmse_C=v * D.sd,
                         test_rmse_C=rm, select_s=sel_s, test_s=time.time() - t0))
        log(f"{key} S{sc}: ES-FSF depth {M} option {opt} beta {b:g} alpha {al:g} | val {v * D.sd:.3f} C | "
            f"TEST {rm:.3f} C  (select {sel_s:.0f}s, test {time.time() - t0:.0f}s)")
        pd.DataFrame(rows).round(5).to_csv(os.path.join(HERE, "fliess_exp", f"es_fsf_{key}.csv"), index=False)


if __name__ == "__main__":
    main()
