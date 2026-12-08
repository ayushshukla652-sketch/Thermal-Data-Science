"""builds ra14_fsf.py (v14 = v10 + analog-days residual correction, selectable by validation) from ra10_fsf.py"""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra14').replace('RA10', 'RA14')

s = s.replace("        self.X = rel_feats(D, C, Dn, nk, S, L)\n", r'''        self.X = rel_feats(D, C, Dn, nk, S, L)
        off = L // 4 + min(RAW, L) + 48
        self.zi = list(range(L // 4 - 24, L // 4)) + list(range(off, off + 3))      # last-day profile + recent means
''', 1)

i = s.index("    def level(self, d, half, alphas, Xq):"); j = s.index("def blocks_pred")
new = r'''    def level(self, d, half, alphas, Xq):
        """weighted ridge on rows known before midnight index d; negative alpha = the same ridge plus an analog-days correction:
        the mean ridge miss of the K most similar past days (same time of day +-1 h), Gaussian-weighted, shrunk by GAMMA"""
        m = self.end <= d
        if MAXD:
            m &= self.end > d - MAXD * 96
        if m.sum() < 200:
            return {a: np.zeros((len(Xq), 1 + H)) for a in alphas}
        X, Y = self.X[m], np.concatenate([self.Y[m][:, None], self.Rsh[m]], 1)
        wt = np.ones(len(X)) if half is None else 0.5 ** ((d - self.end[m]) / 96.0 / half)
        sw = wt.sum(); mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
        Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
        G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
        out = {}
        ph = (self.S[m] - d) % 96; near = np.where((ph <= 4) | (ph >= 92))[0]
        Zt = X[near][:, self.zi]; zm = Zt.mean(0); zs = Zt.std(0) + 1e-9; Zt = (Zt - zm) / zs
        Zq = (Xq[:, self.zi] - zm) / zs
        for a in alphas:
            Bm = np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b)
            P = ((Xq - mx) / sd) @ Bm + my
            if a < 0 and len(near) >= 3 * KNN:
                R = Y[near] - (Xc[near] @ Bm + my); wn = wt[near]
                for q in range(len(Xq)):
                    d2 = ((Zt - Zq[q]) ** 2).sum(1); idx = np.argpartition(d2, KNN)[:KNN]
                    kw = np.exp(-d2[idx] / (d2[idx].max() + 1e-9)) * wn[idx]
                    P[q] += GAMMA * (kw[:, None] * R[idx]).sum(0) / kw.sum()
            out[a] = P
        return out


'''
s = s[:i] + new + s[j:]
s = s.replace("GATE = 0.01\n", "GATE = 0.01\nKNN = int(os.environ.get('RA_KNN', '40'))\nGAMMA = float(os.environ.get('RA_GAMMA', '0.5'))\n", 1)
s = s.replace("al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]", "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]")
open('ra14_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
