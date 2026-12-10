"""ra21_fsf.py = v10 + smooth nonlinear level head option: negative alpha = the same weighted ridge on [features, 64 random Fourier features
of the key level inputs (recent means, driver levels)] (kernel-like, no trees). Chosen only if the validation gate likes it (negative-alpha trick)."""
s = open('ra10_fsf.py', encoding='utf-8').read().replace('ra10', 'ra21').replace('RA10', 'RA21')
s = s.replace("        self.X = rel_feats(D, C, Dn, nk, S, L)\n", """        self.X = rel_feats(D, C, Dn, nk, S, L)
        off = L // 4 + min(RAW, L) + 48
        self.zi = list(range(off, off + 3 + 2 * Dn))
        rg = np.random.RandomState(0); self.Wr = rg.randn(len(self.zi), 64); self.br = rg.uniform(0, 2 * np.pi, 64)
""", 1)
i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = '''    def level(self, d, half, alphas, Xq):
        """weighted ridge; negative alpha = ridge on [X, random Fourier features of the key inputs]"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
        Xqc = (Xq - mx) / sd
        out = {}
        for neg in (False, True):
            al = [a for a in alphas if (a < 0) == neg]
            if not al:
                continue
            if neg:
                rf = lambda Z: np.sqrt(2.0 / 64) * np.cos(Z[:, self.zi] @ self.Wr + self.br)
                A, Aq = np.concatenate([Xc, rf(Xc)], 1), np.concatenate([Xqc, rf(Xqc)], 1)
                A = A - (wt[:, None] * A).sum(0) / sw; Aq = Aq - (np.concatenate([Xc, rf(Xc)], 1) * wt[:, None]).sum(0) / sw
            else:
                A, Aq = Xc, Xqc
            G = A.T @ (A * wt[:, None]); b = A.T @ (wt[:, None] * (Y - my))
            for a in al:
                out[a] = Aq @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
        return out


'''
s = s[:i] + new + s[j:]
s = s.replace("al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]", "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]")
open('ra21_fsf.py', 'w', encoding='utf-8').write(s); print('ok')
