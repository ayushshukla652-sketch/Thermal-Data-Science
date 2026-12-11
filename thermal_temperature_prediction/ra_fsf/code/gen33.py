"""builds ra33_fsf.py (v33 = v32 + analog-days memory option, as in SigMem / KAF / FSF-Cell).
alpha codes: |alpha| = ridge strength, alpha < 0 = extra inputs (absolute driver levels + observer), fractional part .25 = analog
correction: the ridge's mean miss (level and shape-fix outputs) on the K = 40 most similar past days (same time of day +-1 h;
similarity = last-day hourly profile and recent means, relative to the last reading), Gaussian-weighted, shrunk by 0.5.
Only rows whose 24-h target ended before the forecast midnight are used. The validation (gate, near-tie averaging, rolling
re-selection) decides where it enters."""
s = open('ra32_fsf.py', encoding='utf-8').read().replace('ra32', 'ra33').replace('RA32', 'RA33')
a = "        self.Xa = self.absf(S)\n"
assert s.count(a) == 1
s = s.replace(a, a + "        o = L // 4 + min(RAW, L) + 48\n        self.zi = list(range(L // 4 - 24, L // 4)) + list(range(o, o + 3))\n")
old = """            for a in alphas:
                if (a < 0) == neg:
                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
"""
assert s.count(old) == 1
new = """            for a in alphas:
                if (a < 0) != neg:
                    continue
                r_ = float(int(abs(a))); ana = abs(a) - r_ > 0.1
                Bm = np.linalg.solve(G + r_ * sw / 1000 * np.eye(len(G)), b)
                P = ((Xq_ - mx) / sd) @ Bm + my
                if ana:
                    ph = (self.S[m] - d) % 96; near = np.where((ph <= 4) | (ph >= 92))[0]
                    if len(near) >= 3 * 40:
                        Z = self.X[m][near][:, self.zi]; zm = Z.mean(0); zs = Z.std(0) + 1e-9; Z = (Z - zm) / zs
                        Zq = (Xq[:, self.zi] - zm) / zs
                        R = Y[near] - (Xc[near] @ Bm + my); wn = wt[near]
                        for q in range(len(Xq)):
                            d2 = ((Z - Zq[q]) ** 2).sum(1); idx = np.argpartition(d2, 40)[:40]
                            kw = np.exp(-d2[idx] / (d2[idx].max() + 1e-9)) * wn[idx]
                            P[q] += 0.5 * (kw[:, None] * R[idx]).sum(0) / kw.sum()
                out[a] = P
"""
s = s.replace(old, new)
a = "        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]"
assert s.count(a) == 1
s = s.replace(a, "        al_grid = ([100, 100.25] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5] + [1e3 + .25, 1e4 + .25, -1e3 - .25, -1e4 - .25]")
open('ra33_fsf.py', 'w', encoding='utf-8').write(s); print('ok')
