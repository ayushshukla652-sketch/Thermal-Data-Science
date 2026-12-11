"""builds ra28_fsf.py (v28 = v27 + Huber option).
alpha codes: |alpha| = ridge strength; alpha < 0 = with absolute driver levels (v24); a fractional part .5 = Huber IRLS level fit
(v23: 3 reweighting passes, weights min(1, c/|r|), c = 1.345 x robust scale of the row residuals). Near-tie averaging as in v27."""
s = open('ra27_fsf.py', encoding='utf-8').read()
s = s.replace('ra27', 'ra28').replace('RA27', 'RA28')
old = """            mx = (wt[:, None] * X).sum(0) / sw; my = (wt[:, None] * Y).sum(0) / sw
            Xc = X - mx; sd = np.sqrt((wt[:, None] * Xc ** 2).sum(0) / sw) + 1e-9; Xc /= sd
            G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
            for a in alphas:
                if (a < 0) == neg:
                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
"""
assert s.count(old) == 1
new = """            def fit(w_, ra_):
                sw_ = w_.sum(); mx = (w_[:, None] * X).sum(0) / sw_; my = (w_[:, None] * Y).sum(0) / sw_
                Xc = (X - mx); sd = np.sqrt((w_[:, None] * Xc ** 2).sum(0) / sw_) + 1e-9; Xc = Xc / sd
                G = Xc.T @ (Xc * w_[:, None]); b = Xc.T @ (w_[:, None] * (Y - my))
                Bm = np.linalg.solve(G + ra_ * sw / 1000 * np.eye(len(G)), b)
                return Bm, mx, sd, my, Xc @ Bm + my
            for a in alphas:
                if (a < 0) != neg:
                    continue
                ra_ = float(int(abs(a))); hub = abs(a) - ra_ > 0.25
                Bm, mx, sd, my, F_ = fit(wt, ra_)
                if hub:
                    for _ in range(3):
                        r = np.sqrt(((Y - F_) ** 2).mean(1))
                        c = 1.345 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
                        Bm, mx, sd, my, F_ = fit(wt * np.minimum(1.0, c / (r + 1e-12)), ra_)
                out[a] = ((Xq_ - mx) / sd) @ Bm + my
"""
s = s.replace(old, new)
a = "        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]"
assert s.count(a) == 1
s = s.replace(a, "        al_grid = ([100, 100.5] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5] + [1e3 + .5, 1e4 + .5, -1e3 - .5, -1e4 - .5]")
open('ra28_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
