"""builds ra37_fsf.py (v37 = v29 + a daily-mean anchor option for the level head).
Diagnosis (diag/level_shape_gap.py, 12 Dec): where LightGBM leads (Frontier S2/S3, DC2 S3) its whole lead is in the DAILY LEVEL, not
the within-day shape. LightGBM predicts relative to yesterday's mean; the RA level head predicts the day-mean change relative to the
LAST READING, so its ridge shrinkage pulls the forecast towards "the last reading persists" - a noisy anchor on noisy series.
v37 adds the anchored option: the same ridge predicts the day-mean change relative to the mean of the last 96 steps (one day), so the
shrinkage pulls towards "tomorrow's mean = yesterday's mean"; the prediction is converted back to the last-reading scale. Same inputs
(the change of anchor is linear in them), only the shrinkage target moves. Coded in the RA option grid as alpha + 0.75 (sign kept);
the gate, near-tie averaging and rolling re-selection of v29 decide where it is used. The shape head and shape fix are unchanged."""
s = open('ra29_fsf.py', encoding='utf-8').read().replace('ra29', 'ra37').replace('RA29', 'RA37')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("class RA:\n", '''ANC = lambda a: abs(abs(a) % 1 - 0.75) < 1e-9     # option code: level relative to the last day's mean


class RA:
''')
rep('''        sw = wt.sum(); out = {}
        nx = self.X.shape[1]
''', '''        sw = wt.sum(); out = {}
        nx = self.X.shape[1]
        IA = self.L // 4 + min(RAW, self.L) + 48 + 2                # column of (mean of last 96 steps - last reading)
        anc = any(ANC(a) for a in alphas)
        if anc:
            Ya = Y[:, :1] - self.X[m][:, IA:IA + 1]                 # day-mean change relative to the last day's mean
''')
rep('''            G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
            for a in alphas:
                if (a < 0) == neg:
                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my''',
    '''            G = Xc.T @ (Xc * wt[:, None]); b = Xc.T @ (wt[:, None] * (Y - my))
            if anc:
                mya = (wt[:, None] * Ya).sum(0) / sw; ba = Xc.T @ (wt[:, None] * (Ya - mya))
            for a in alphas:
                if (a < 0) == neg:
                    if ANC(a):
                        W = np.linalg.solve(G + (abs(a) - 0.75) * sw / 1000 * np.eye(len(G)), np.concatenate([b, ba], 1))
                        o = ((Xq_ - mx) / sd) @ W[:, :-1] + my
                        o[:, :1] = ((Xq_ - mx) / sd) @ W[:, -1:] + mya + Xq[:, IA:IA + 1]
                        out[a] = o
                    else:
                        out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my''')
a = "        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]\n"
rep(a, a + "        al_grid = al_grid + [float(np.sign(x) * (abs(x) + 0.75)) for x in al_grid]     # v37: anchored level options\n")
rep('''                                if mu == 0 and as_ != al_grid[0]:''', '''                                if ANC(as_):            # the anchor changes the level only
                                    continue
                                if mu == 0 and as_ != al_grid[0]:''')
open('ra37_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra37_fsf.py')
