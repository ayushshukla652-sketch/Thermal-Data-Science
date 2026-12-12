"""builds ra34_fsf.py (v34 = v29 + near-tie averaging of the FSF base).
v29 picks ONE (depth, ridge) for the FSF base from the validation days; the pick is noisy when several settings score almost the same.
v34 averages every (depth M, ridge alpha) whose validation N-RMSE is within RA_FTIE (default 1%) of the best one, the same idea that
helped the RA settings in v27. Still one model: a depth-M signature contains all levels <= M, so the average of the near-tied FSF
fits is one linear model on the depth-max(M) signature with averaged coefficients. Everything else (cross-fitted shape residuals,
level head, gate, near-tie averaging and rolling re-selection of the RA settings) is v29, applied on top of the averaged base."""
s = open('ra29_fsf.py', encoding='utf-8').read().replace('ra29', 'ra34').replace('RA29', 'RA34')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("class RA:\n", '''FTIE = float(os.environ.get("RA_FTIE", "0.01"))


class AvgFSF:
    """mean of FSF fits for the near-tied (depth, alpha) settings MA; one fit per depth (all its alphas share it)"""
    def __init__(self, MA, L, Dn, nk, D, C, starts):
        self.MA = MA
        self.ms = {M: F.FSF(M, sorted({a for m_, a in MA if m_ == M}), L, Dn, nk, H, "time_path").fit(D, C, starts) for M in sorted({m_ for m_, _ in MA})}

    def predict(self, D, C, S, a=None):
        return np.mean([self.ms[M].predict(D, C, S, al) for M, al in self.MA], 0)


class RA:
''')
rep('''        self.fsf = F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, D.train_starts(end, self.L, 4))''',
    '''        self.fsf = AvgFSF(self.MA, self.L, self.Dn, self.nk, D, self.C, D.train_starts(end, self.L, 4))''')
rep('''            mk = lambda st: F.FSF(self.M, [self.al], self.L, self.Dn, self.nk, H, "time_path").fit(D, self.C, st)''',
    '''            mk = lambda st: AvgFSF(self.MA, self.L, self.Dn, self.nk, D, self.C, st)''')
rep('''        (v0, M, al, _), _ = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        ra = RA(D, C, Dn, nk, L, M, al)
''', '''        (v0, M, al, _), sel = FB.select(D, C, L, Dn, nk, H, "time_path", (1, 2, 3), 4)
        ra = RA(D, C, Dn, nk, L, M, al)
        ra.MA = [(int(r.depth), float(r.alpha)) for r in sel.itertuples() if r.val_nrmse <= v0 * (1 + FTIE)]
        print(f"{key} S{sc}: FSF base = mean of {len(ra.MA)} near-tied (depth, alpha): {ra.MA}", flush=True)
''')
open('ra34_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra34_fsf.py')
