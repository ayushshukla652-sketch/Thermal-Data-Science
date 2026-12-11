"""builds ra22_fsf.py (v22 = v10 + piecewise-linear (hinge) level inputs, selectable by validation).
Negative alpha = same weighted ridge, plus hinge features max(0, x - q_k) of the key level inputs (recent means of the target
relative to the last reading, driver changes c4-c96 and c24-c96) at their 25/50/75 % quantiles over the training rows.
Gives the closed-form ridge a tree-like bent response (where LightGBM wins: dc2 S3, frontier S2/S3) without any tree."""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra22').replace('RA10', 'RA22')
a = "        self.X = rel_feats(D, C, Dn, nk, S, L)\n"
assert s.count(a) == 1
s = s.replace(a, a + "        o = L // 4 + min(RAW, L) + 48\n        self.ki = list(range(o, o + 3 + 2 * Dn))                 # recent means + driver changes\n", 1)
i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = r'''    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = with hinge features"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X0, Y = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X0)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); out = {}
        q = np.quantile(X0[:, self.ki], [0.25, 0.5, 0.75], axis=0)
        hg = lambda Z: np.concatenate([np.maximum(0, Z[:, self.ki] - q[k]) for k in range(3)], 1)
        for neg in sorted({a < 0 for a in alphas}):
            X = np.concatenate([X0, hg(X0)], 1) if neg else X0
            Xq_ = np.concatenate([Xq, hg(Xq)], 1) if neg else Xq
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
open('ra22_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
