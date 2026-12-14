"""builds ra42_fsf.py (v42 = v41 + error-feedback inputs).
New input (never used by any earlier version): how far FSF's own forecast of the daily mean level missed on each of the last 3 days.
  - e1 : actual mean - forecast mean for the day that ended at the issue time (known at midnight)
  - e3 : mean of those misses over the last 3 days (zeros where unavailable)
The forecast for a past day is the same out-of-sample FSF forecast (2-fold cross-fit / block-start fit) already used for the shape
residuals, and a past day's row must END at or before the issue time, so no future data is used. Both join the gated extra-input
set (negative alpha); the 1 % gate, near-tie averaging and rolling re-selection decide where they are used."""
s = open('ra41_fsf.py', encoding='utf-8').read().replace('ra41', 'ra42').replace('RA41', 'RA42')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("""            self.fdl[m_new] = Pn.mean(1) - self.last[m_new]
""", """            self.fdl[m_new] = Pn.mean(1) - self.last[m_new]
        fm = np.full(len(self.S), np.nan); fm[m] = P.mean(1)       # v42: out-of-sample forecast of every known day's mean level
        if len(m_new):
            fm[m_new] = Pn.mean(1)
        self.fday = (self.Y + self.last) - fm                      # actual mean minus forecast mean (nan where unknown)
        self.fe2 = self.efeat(self.S)
""")
rep("""    def shape(self, S):
""", """    def efeat(self, Sq):
        \"\"\"v42: misses of FSF's day-mean forecast on the 3 days before each issue time (row must end at or before the issue time)\"\"\"
        Sq = np.asarray(Sq); es = []
        for k in (1, 2, 3):
            q = Sq - 96 * k; j = np.searchsorted(self.S, q, side='right') - 1; jj = np.clip(j, 0, len(self.S) - 1)
            es.append(np.where((j >= 0) & (q - self.S[jj] <= 2), self.fday[jj], np.nan))
        es = np.stack(es, 1); cnt = np.isfinite(es).sum(1)
        return np.stack([np.nan_to_num(es[:, 0]), np.where(cnt > 0, np.nansum(es, 1) / np.maximum(cnt, 1), 0.0)], 1)

    def shape(self, S):
""")
rep("self.Xa[m], self.fdl[m][:, None]], 1) if neg", "self.Xa[m], self.fdl[m][:, None], self.fe2[m]], 1) if neg")
rep("(p.mean(1) - ra.D.y[blk - 1])[:, None]], 1)", "(p.mean(1) - ra.D.y[blk - 1])[:, None], ra.efeat(blk)], 1)")
open('ra42_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra42_fsf.py')
