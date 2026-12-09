"""builds ra17_fsf.py (v17 = v10 with window-wise selection: 0-6 h, 6-12 h and 12-24 h each pick their own settings
(half-life, ridge strengths, level/shape weights) on the validation blocks with the same gate; the three pieces are stitched)."""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra17').replace('RA10', 'RA17')

# 1. windows
a = "SPACING, MINWIN = 28, 0.55\n"
assert a in s
s = s.replace(a, a + "WIN = [(0, 24), (24, 48), (48, 96)]\nnrw = lambda e, a, b: float(np.sqrt(np.nanmean(e[:, a:b] ** 2, 1)).mean())\n", 1)

# 2. per-window candidate scores
a = "        cand = {}\n"
assert s.count(a) == 1
s = s.replace(a, a + "        candw = [dict() for _ in WIN]\n", 1)
old = """                                cand.setdefault((h, al_, as_, lam, mu), []).append(
                                    nr(combine(Pf, lev, last, Lv[(h, al_)], Lv[(h, as_)], lam, mu) - Yb))
"""
assert old in s
new = """                                E_ = combine(Pf, lev, last, Lv[(h, al_)], Lv[(h, as_)], lam, mu) - Yb
                                for wi_, (a_w, b_w) in enumerate(WIN):
                                    candw[wi_].setdefault((h, al_, as_, lam, mu), []).append(nrw(E_, a_w, b_w))
"""
s = s.replace(old, new, 1)

# 3. selection per window, stitched tau stage and test stage
i = s.index("        score = {c: float(np.dot(wb, v)) for c, v in cand.items()}")
j_marker = "        pred = anchor(combine(Pf, lev, last, Lv[(half, a_l)], Lv[(half, a_s)], lam, mu), last, tau)\n"
j = s.index(j_marker) + len(j_marker)
new_sel = '''        BASE = (None, al_grid[0], al_grid[0], 0.0, 0.0)
        bcs = []
        for wi_ in range(len(WIN)):
            cw = candw[wi_]
            score = {c: float(np.dot(wb, v)) for c, v in cw.items()}
            base_blk = np.array(cw[BASE])
            wins = {c: float(np.dot(wb, np.array(v) < base_blk)) for c, v in cw.items()}
            ok = {c: v * (1 + 0.004 * ((c[3] > 0) + (c[4] > 0))) for c, v in score.items() if wins[c] >= MINWIN}
            bc = BASE
            if ok:
                c0 = min(ok, key=ok.get)
                if ok[c0] <= score[BASE] * (1 - GATE):
                    near = [c for c in ok if ok[c] <= ok[c0] * (1.003 if short else 1.015)]
                    bc = max(near, key=lambda c: (c[1] + c[2], c[0] is None))      # most shrinkage among near-ties
            bcs.append(bc)
        stitch = lambda Pf_, lev_, last_, Lv_: np.concatenate(
            [combine(Pf_, lev_, last_, Lv_[(c[0], c[1])], Lv_[(c[0], c[2])], c[3], c[4])[:, a_w:b_w] for c, (a_w, b_w) in zip(bcs, WIN)], 1)
        st = {tau: float(np.dot(wb, [nr(anchor(stitch(Pf_, lev_, last_, Lv_), last_, tau) - Yb_) for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS}
        tau = min(st, key=st.get)
        if st[tau] > st[0] * 0.999:
            tau = 0
        (half, a_l, a_s, lam, mu) = bcs[-1]
        v = st[tau]; v_lam0 = float(np.dot(wb, [nr(Pf_ - Yb_) for (Pf_, lev_, last_, Lv_, Yb_) in store])); a = a_l
        alph = sorted({x for c in bcs for x in (c[1], c[2])}); hal = sorted({c[0] for c in bcs}, key=lambda h: (h is not None, h or 0))
        Pf, lev, Lv, last = blocks_pred(ra, D.test_idx, alph, hal, 14, None)
        pred = anchor(stitch(Pf, lev, last, Lv), last, tau)
'''
s = s[:i] + new_sel + s[j:]
s = s.replace("rows.append(dict(dataset=key,", "rows.append(dict(cfg=str([(c[0], c[1], c[2], c[3], c[4]) for c in bcs]), dataset=key,", 1)
open('ra17_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
