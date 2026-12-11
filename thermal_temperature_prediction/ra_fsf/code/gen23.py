"""builds ra23_fsf.py (v23 = v10 + robust (Huber) level head, selectable by validation).
Negative alpha = the same weighted ridge refitted 3 times with Huber weights min(1, c / |r|) on each row's level residual
(c = 1.345 x robust scale of the residuals), so a few abnormal days (outages, sensor jumps) do not bend the level fit."""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra23').replace('RA10', 'RA23')
i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = r'''    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = Huber IRLS (3 passes)"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        w0 = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        def fit(wt, a):
            sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
            Xc = (X - mx); sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc = Xc / sd
            G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
            Bm = np.linalg.solve(G + abs(a) * w0.sum() / 1000 * np.eye(len(G)), b)
            return Bm, mx, sd, my, Xc @ Bm + my
        out = {}
        for a in alphas:
            Bm, mx, sd, my, F_ = fit(w0, a)
            if a < 0:
                for _ in range(3):
                    r = np.sqrt(((Y - F_) ** 2).mean(1))
                    c = 1.345 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
                    Bm, mx, sd, my, F_ = fit(w0 * np.minimum(1.0, c / (r + 1e-12)), a)
            out[a] = ((Xq - mx) / sd) @ Bm + my
        return out


'''
s = s[:i] + new + s[j:]
a = "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]"
assert s.count(a) == 1
s = s.replace(a, a + " + [-1e3, -1e4, -1e5]")
open('ra23_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
