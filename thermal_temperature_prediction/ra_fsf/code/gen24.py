"""builds ra24_fsf.py (v24 = v10 + absolute driver levels, selectable by validation).
v10 only sees drivers relative to their own last-day mean (robust to drift). LS-FSF / FSF-Cell, which lead on DC1 and
Frontier S3, also see the drivers' absolute recent level (e.g. power draw -> heat load). Negative alpha = the same weighted
ridge plus the last-1-h and last-24-h driver means (absolute)."""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra24').replace('RA10', 'RA24')
a = "        self.X = rel_feats(D, C, Dn, nk, S, L)\n"
assert s.count(a) == 1
s = s.replace(a, a + "        self.Xa = np.concatenate([C[S[:, None] + np.arange(-k, 0), :Dn].mean(1) for k in (4, 96)], 1) if Dn else np.zeros((len(S), 0))\n", 1)
i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = r'''    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = plus absolute driver levels"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        Y = np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(m.sum()) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); out = {}
        nx = self.X.shape[1]
        for neg in sorted({a < 0 for a in alphas}):
            X = np.concatenate([self.X[m], self.Xa[m]], 1) if neg else self.X[m]
            Xq_ = Xq if neg else Xq[:, :nx]
            mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
            Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
            G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
            for a in alphas:
                if (a < 0) == neg:
                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
        return out


'''
s = s[:i] + new + s[j:]
a = "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]"
assert s.count(a) == 1
s = s.replace(a, a + " + [-1e3, -1e4, -1e5]")
open('ra24_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
