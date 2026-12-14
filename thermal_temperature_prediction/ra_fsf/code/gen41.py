"""builds ra41_fsf.py (v41 = v38 + the level inputs that FSF-Cell / LS-FSF have and RA-FSF lacked).
FSF-Cell and LS-FSF (our models that lead on DC1) feed their level ridge (a) the FSF state summary and (b, Cell) FSF's own predicted
change of the daily level. Most of (a) is already in RA (recent means relative to the last reading, driver levels); new are:
  - fdl : FSF's own forecast of the day-mean change, mean(FSF forecast) - last reading. For training rows it is the same cross-fitted
          (out-of-sample) FSF forecast used for the shape residuals; for a forecast day it is the shape head refitted at the block start.
  - w672: mean of the last 7 days relative to the last reading (only when the look-back covers 7 days, S1/S2).
Both join the gated extra-input set (negative alpha, with the absolute driver and target levels of v24/v38), so the 1% gate,
near-tie averaging and rolling re-selection decide where they are used."""
s = open('ra38_fsf.py', encoding='utf-8').read().replace('ra38', 'ra41').replace('RA38', 'RA41')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep('''        lv = np.stack([y[S - 1], np.nanmean(y[S[:, None] + np.arange(-96, 0)], 1)], 1)       # v38: absolute target level
''', '''        lv = np.stack([y[S - 1], np.nanmean(y[S[:, None] + np.arange(-96, 0)], 1)], 1)       # v38: absolute target level
        if self.L >= 672:                                                                      # v41: 7-day mean relative to the last reading
            lv = np.concatenate([lv, (np.nanmean(y[S[:, None] + np.arange(-672, 0)], 1) - y[S - 1])[:, None]], 1)
''')
a = """        if len(m_new):
            Pn = pred(self.fsf, m_new)                         # out of sample for the shape head fitted at the block start
            self.Rsh[m_new] = self.Ysh[m_new] - (Pn - Pn.mean(1, keepdims=True))
"""
rep(a, a + """        self.fdl = np.zeros(len(self.S))                       # v41: FSF's own (out-of-sample) day-mean change
        self.fdl[m] = P.mean(1) - self.last[m]
        if len(m_new):
            self.fdl[m_new] = Pn.mean(1) - self.last[m_new]
""")
rep("            X = np.concatenate([self.X[m], self.Xa[m]], 1) if neg else self.X[m]\n",
    "            X = np.concatenate([self.X[m], self.Xa[m], self.fdl[m][:, None]], 1) if neg else self.X[m]\n")
rep("        Xq = np.concatenate([rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L), ra.absf(blk)], 1)\n",
    "        Xq = np.concatenate([rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L), ra.absf(blk), (p.mean(1) - ra.D.y[blk - 1])[:, None]], 1)\n")
open('ra41_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra41_fsf.py')
