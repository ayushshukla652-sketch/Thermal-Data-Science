"""builds ra13_fsf.py (v13 = v10 + pooled prior from the other data sets) from ra10_fsf.py"""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra13').replace('RA10', 'RA13')

helpers = r'''POOL = None
ALLK = ("a2", "m100", "frontier", "dc1", "dc2", "kula")


def pool_feats(y, s):
    last = y[s - 1]; hist = y[s[:, None] + np.arange(-96, 0)] - last[:, None]
    f = [np.nanmean(hist.reshape(len(s), 24, 4), 2)] + [np.nanmean(hist[:, -w:], 1)[:, None] for w in (4, 24, 96)]
    return np.concatenate(f, 1), y[s[:, None] + np.arange(H)].mean(1) - last


def load_ds(key):
    if key == "kula":
        from kula_fsf import KulaData
        return KulaData(r"C:\Projects\ayush.s\prob1.csv")
    csv, target, vd = FB.DS[key]
    B.A = argparse.Namespace(file=os.path.join(HERE, csv), target=None, drop=[], test_frac=0.2, val_days=vd,
                             cov_mode="past", stride=4, refit_days=14, out=os.path.join(HERE, "fliess_exp"))
    B.A.target = B.resolve_target(B.A.file, target)
    return B.Data(B.A)


def build_pool(key, D):
    """rows of the OTHER data sets whose next day ended before this data set's first test day (no future leakage)"""
    T0 = D.df.index[D.first_test]; PX, PY = [], []
    for k in ALLK:
        if k == key:
            continue
        Ds = load_ds(k); y = Ds.y.astype(np.float64); idx = Ds.df.index
        s = np.arange(96, len(y) - 96, 8); s = s[idx[s + 95] < T0]
        if len(s) < 50:
            continue
        s = s[np.isfinite(y[s[:, None] + np.arange(-96, 96)]).all(1)]
        if len(s):
            a, b = pool_feats(y, s); PX.append(a); PY.append(b)
    return (np.concatenate(PX), np.concatenate(PY)) if PX else None


class RA:'''
s = s.replace('class RA:', helpers, 1)

s = s.replace("        self.X = rel_feats(D, C, Dn, nk, S, L)\n", r'''        self.X = rel_feats(D, C, Dn, nk, S, L)
        off = L // 4 + min(RAW, L) + 48
        self.zi = list(range(L // 4 - 24, L // 4)) + list(range(off, off + 3))
        self.mp = None
        if POOL is not None and len(POOL[0]) > 300:
            PX, PY = POOL; self.pmx = PX.mean(0); self.psd = PX.std(0) + 1e-9; Z = (PX - self.pmx) / self.psd
            self.pmy = PY.mean(); self.pcoef = np.linalg.solve(Z.T @ Z + 0.1 * len(Z) * np.eye(Z.shape[1]), Z.T @ (PY - self.pmy)); self.mp = True
''', 1)

i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = r'''    def mpred(self, Z):
        return ((Z - self.pmx) / self.psd) @ self.pcoef + self.pmy

    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = ridge on top of the pooled prior (other data sets)"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y0 = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
        G = Xc.T @ (Xc * wt[:, None]); out = {}
        for pooled in (False, True):
            al = [a for a in alphas if (a < 0) == pooled]
            if not al:
                continue
            Y, oq = Y0, 0.0
            if pooled and self.mp is not None:
                Y = Y0.copy(); Y[:, 0] -= self.mpred(X[:, self.zi]); oq = np.zeros((len(Xq), 1 + H)); oq[:, 0] = self.mpred(Xq[:, self.zi])
            my = (wt[:, None] * Y).sum(0) / sw; b = Xc.T @ (wt[:, None] * (Y - my))
            for a in al:
                out[a] = ((Xq - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my + oq
        return out


'''
s = s[:i] + new + s[j:]

# run(): load through load_ds, build the pool, reload the target (load_ds resets the global args)
i = s.index("def run(key):"); j = s.index("    D.y = D.y.astype(np.float64)")
s = s[:i] + '''def run(key):
    global POOL
    D = load_ds(key)
    POOL = None if os.environ.get('RA_NOPOOL') else build_pool(key, D)
    print(key, 'pool rows:', 0 if POOL is None else len(POOL[0]), flush=True)
    D = load_ds(key)
''' + s[j:]

s = s.replace("al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]", "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]")
open('ra13_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
