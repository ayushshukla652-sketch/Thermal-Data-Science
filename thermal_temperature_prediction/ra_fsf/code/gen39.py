"""builds ra39_fsf.py (v39 = v38 + the boosted-tree level option of v36: the trees now also see the absolute target level of v38).
Why: in S3 (1-day history + calendar) LightGBM leads on DC2 and Frontier and FSF-GB leads on M100 although they use the same inputs
as RA-FSF; the difference is non-linearity. v36 adds ONE extra level-head option: small LightGBM trees that predict the day's mean
change (relative to the last reading) from the same relative inputs + absolute driver levels, fitted once at each block start on the
rows whose 24-h target is over (past data only). It is coded as level alpha GBA = 7 in the RA option grid, so the same validation
(1% gate on >= 55% of weighted weeks, near-tie averaging, rolling re-selection every 14 test days) decides where it is used; the
shape head and shape fix stay linear. Fixed tree settings (chosen before the run, not tuned): 200 trees, 7 leaves, rate 0.05,
>= 50 rows per leaf, 80% row / column sampling, L2 = 1, seed 0, 2 threads."""
s = open('ra38_fsf.py', encoding='utf-8').read().replace('ra38', 'ra39').replace('RA38', 'RA39')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("class RA:\n", '''GBA = 7.0                                  # option code for the boosted-tree level head


class RA:
''')
rep('''    def level(self, d, half, alphas, Xq):''', '''    def fit_gb(self, d0):
        """small boosted trees for the day's mean change, rows known before d0 (fitted once per block)"""
        import lightgbm as lgb
        m = self.end <= d0
        if MAXD:
            m &= self.end > d0 - MAXD * 96
        self.gb = None
        if m.sum() >= 200:
            X = np.concatenate([self.X[m], self.Xa[m]], 1)
            self.gb = lgb.LGBMRegressor(n_estimators=200, num_leaves=7, learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                        colsample_bytree=0.8, reg_lambda=1.0, random_state=0, n_jobs=2, verbose=-1).fit(X, self.Y[m])

    def level(self, d, half, alphas, Xq):''')
rep('''            for a in alphas:
                if (a < 0) == neg:''', '''            for a in alphas:
                if a == GBA:
                    continue
                if (a < 0) == neg:''')
rep('''                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
        return out''', '''                    out[a] = ((Xq_ - mx) / sd) @ np.linalg.solve(G + abs(a) * sw / 1000 * np.eye(len(G)), b) + my
        if GBA in alphas:
            o = np.zeros((len(Xq), 1 + H))
            if getattr(self, "gb", None) is not None:
                o[:, 0] = self.gb.predict(Xq)
            out[GBA] = o
        return out''')
rep('''        ra.set_resid(int(blk[-1]), int(blk[0]) if fit_at is None else int(fit_at))
''', '''        ra.set_resid(int(blk[-1]), int(blk[0]) if fit_at is None else int(fit_at))
        if GBA in alphas:
            ra.fit_gb(int(blk[0]) if fit_at is None else int(fit_at))
''')
rep("        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]\n",
    "        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5] + [GBA]\n")
rep('''                                if mu == 0 and as_ != al_grid[0]:''', '''                                if as_ == GBA:          # trees give the level only; the shape fix stays linear
                                    continue
                                if mu == 0 and as_ != al_grid[0]:''')
open('ra39_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra39_fsf.py')
