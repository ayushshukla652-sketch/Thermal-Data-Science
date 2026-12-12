"""builds ra40_fsf.py (v40 = v30 [v28 Huber option + rolling re-selection] + the absolute target level of v38 in the extra-input set).
Diagnosis (diag/level_shape_gap.py, diag/level_anchor.py, 12 Dec): on Frontier S2/S3, DC2 S3 and M100 S3 the leaders' advantage is
in the daily level. Simple anchors do not explain it (Frontier: yesterday's mean 0.137 > RA 0.122 > LightGBM 0.102 level MSE).
LightGBM has the absolute level (mean of the last day) among its inputs; every RA input is relative to the last reading, so the level
head cannot express mean reversion ("high now -> falls back towards the set-point"). v38 adds the last reading and the mean of the last
96 steps (absolute, standardised units) to the absolute driver levels that form the negative-alpha extra-input set (v24). As before,
the 1% gate, near-tie averaging and rolling re-selection decide where the extra inputs are used, so drifting data (Kula) can keep
relative inputs only. Also available when a dataset has no drivers."""
s = open('ra30_fsf.py', encoding='utf-8').read().replace('ra30', 'ra40').replace('RA30', 'RA40')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep('''    def absf(self, S):
        S = np.asarray(S); C, Dn = self.C, self.Dn
        return np.concatenate([C[S[:, None] + np.arange(-k, 0), :Dn].mean(1) for k in (4, 96)], 1) if Dn else np.zeros((len(S), 0))''',
    '''    def absf(self, S):
        S = np.asarray(S); C, Dn, y = self.C, self.Dn, self.D.y
        drv = np.concatenate([C[S[:, None] + np.arange(-k, 0), :Dn].mean(1) for k in (4, 96)], 1) if Dn else np.zeros((len(S), 0))
        lv = np.stack([y[S - 1], np.nanmean(y[S[:, None] + np.arange(-96, 0)], 1)], 1)       # v38: absolute target level
        return np.nan_to_num(np.concatenate([drv, lv], 1))''')
open('ra40_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra40_fsf.py')
