"""Horizon version of an RA-FSF file, strictly past data only.  python gen_hor.py ra29 -> ra29hc_fsf.py (hc = horizon, clean) (run with RA_HOR=192|672, RA_TAG=H192|H672)
Compared with ra10h_fsf.py (8 Dec) this also fixes two look-aheads that appear only when the horizon is longer than 24 h:
  1. the validation days of the FSF depth/alpha selection are cut so that their H-step targets end before the test starts;
  2. the RA validation blocks are moved back by (H - 96) steps so that the targets of their last day end before the test starts;
  3. (rolling versions) a test block becomes a validation block only once the targets of its last day are over."""
import sys
v = sys.argv[1]
s = open(f'{v}_fsf.py', encoding='utf-8').read().replace(v, v + 'hc').replace(v.upper(), v.upper() + 'HC')
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
rep("H = 96\n", "H = int(os.environ.get('RA_HOR', '96'))\nFB.H = H; B.H = H; F.H = H\n")
rep("""    if MAXD:
        _o = D.train_starts
        D.train_starts = lambda end, L, stride=1: (lambda r: r[r >= end - MAXD * 96])(_o(end, L, 1))[::stride]
""", """    _o = D.train_starts
    D.train_starts = lambda end, L, stride=1: (lambda r: r[(r + H <= end) & ((r >= end - MAXD * 96) if MAXD else True)])(_o(end, L, 1))[::stride]
    D.test_idx = D.test_idx[D.test_idx + H <= len(D.y)]
    D.val_idx = D.val_idx[D.val_idx + H <= D.first_test]
""")
rep("ft - 96 * BLEN * k for k", "ft - (H - 96) - 96 * BLEN * k for k")
rep("ft - 96 * SPACING * k for k", "ft - (H - 96) - 96 * SPACING * k for k")
if "def add_block" in s:
    rep("""        preds, nsel = [], []
""", """        preds, nsel, pend = [], [], []
""")
    rep("""            if k:
                near, avg, tau, _, _, _ = choose(int(blk[0]))
""", """            ready = [p_ for p_ in pend if p_[0] + 96 * (BLEN - 1) + H <= blk[0]]
            pend = [p_ for p_ in pend if p_[0] + 96 * (BLEN - 1) + H > blk[0]]
            for p_ in ready:
                add_block(*p_)
            if k:
                near, avg, tau, _, _, _ = choose(int(blk[0]))
""")
    rep("""                    add_block(int(blk[j0]), Pf[sl], lev[sl], last[sl], {q: w[sl] for q, w in Lv.items()}, Yb[sl])
""", """                    pend.append((int(blk[j0]), Pf[sl], lev[sl], last[sl], {q: w[sl] for q, w in Lv.items()}, Yb[sl]))
""")
# 4. short data + long horizon (Kula at 7 d): no validation week has 30 clean training days -> keep the FSF base (what the gate does when nothing is confirmed)
import re
if "def add_block" in s:
    m = re.search(r"\n        al_grid = [^\n]*\n", s)
    s = s[:m.end()] + """        cand = {(h, al_, as_, lam, mu): [] for h in HALVES for al_ in al_grid for as_ in al_grid for lam in LAMS for mu in MUS
                if not (mu == 0 and as_ != al_grid[0]) and not (lam == 0 and al_ != al_grid[0])}   # same keys/order as before; also exists with no validation week
""" + s[m.end():]
    rep("""        def choose(t):
""", """        def choose(t):
            if not starts:   # no clean validation week yet (short data + long horizon): keep the FSF base until test weeks are over
                avg = lambda Pf_, lev_, last_, Lv_: combine(Pf_, lev_, last_, Lv_[(BASE[0], BASE[1])], Lv_[(BASE[0], BASE[2])], BASE[3], BASE[4])
                return [BASE], avg, 0, float('nan'), float('nan'), BASE
""")
else:
    rep("""        age = np.array([(ft - b) / 96.0 for b in b0s])""", """        if not b0s:      # no clean validation week (short data + long horizon): keep the FSF base, as the gate does when nothing is confirmed
            b0s = [ft]; cand = {(None, al_grid[0], al_grid[0], 0.0, 0.0): [np.nan]}
        age = np.array([(ft - b) / 96.0 for b in b0s])""")
    rep("""for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS}""", """for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS} if store else {0: np.nan}""")
open(f'{v}hc_fsf.py', 'w', encoding='utf-8').write(s)
print('ok', f'{v}hc_fsf.py')
