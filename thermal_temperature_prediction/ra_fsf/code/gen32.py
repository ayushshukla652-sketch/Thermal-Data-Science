"""builds ra32_fsf.py (v32 = v29 + observer input in the optional extra-input set).
Observer (as in FSF-Obs): how much the base FSF forecast issued one day earlier missed the day that has just ended,
obs(t0) = mean(FSF forecast made at t0-96 for [t0-96, t0)) - mean(y[t0-96 .. t0-1]).
For training rows the FSF forecasts are the same cross-fitted (out-of-sample) ones used for the shape residuals; for a forecast day
the base model refitted at the block start predicts the previous day. Joins the absolute driver levels in the negative-alpha
input set, so the validation (gate + near-tie averaging + rolling re-selection) decides where it is used."""
s = open('ra29_fsf.py', encoding='utf-8').read().replace('ra29', 'ra32').replace('RA29', 'RA32')
a = """        if len(m_new):
            Pn = pred(self.fsf, m_new)                         # out of sample for the shape head fitted at the block start
            self.Rsh[m_new] = self.Ysh[m_new] - (Pn - Pn.mean(1, keepdims=True))
"""
assert s.count(a) == 1
s = s.replace(a, a + """        Plev = np.full(len(self.S), np.nan); Plev[m] = P.mean(1)
        if len(m_new):
            Plev[m_new] = Pn.mean(1)
        prev = np.clip(np.searchsorted(self.S, self.S - 96), 0, len(self.S) - 1)
        okp = (self.S[prev] == self.S - 96) & np.isfinite(Plev[prev])
        self.obs = np.where(okp, Plev[prev] - (self.Y[prev] + self.last[prev]), 0.0)
""")
a = "            X = np.concatenate([self.X[m], self.Xa[m]], 1) if neg else self.X[m]\n"
assert s.count(a) == 1
s = s.replace(a, "            X = np.concatenate([self.X[m], self.Xa[m], self.obs[m][:, None]], 1) if neg else self.X[m]\n")
a = "        Xq = np.concatenate([rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L), ra.absf(blk)], 1)\n"
assert s.count(a) == 1
s = s.replace(a, """        pp, _ = ra.shape(blk - 96)
        oq = np.nan_to_num(pp.mean(1) - np.nanmean(ra.D.y[(blk - 96)[:, None] + np.arange(96)], 1))
        Xq = np.concatenate([rel_feats(ra.D, ra.C, ra.Dn, ra.nk, blk, ra.L), ra.absf(blk), oq[:, None]], 1)
""")
open('ra32_fsf.py', 'w', encoding='utf-8').write(s); print('ok')
