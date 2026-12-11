"""builds ra30_fsf.py (v30 = v28 (Huber + absolute drivers + near-tie averaging) + rolling re-selection inside the test period).
v6-v28 chose all settings once, before the test, and kept them for the whole test (M100: 147 days). v29 re-chooses them every
14 test days (same gate, same near-tie averaging, same anchor search). At the start of test block k the test days that are
already over (their 24-h targets ended before that midnight) are added as extra 7-day validation blocks, so the choice follows
drift. Past data only: block k never sees its own days or later ones."""
s = open('ra28_fsf.py', encoding='utf-8').read()
s = s.replace('ra28', 'ra30').replace('RA28', 'RA30')
i = s.index("        age = np.array([(ft - b) / 96.0 for b in b0s])")
j = s.index("        err = pred - D.y[D.test_idx[:, None] + np.arange(H)]\n")
new = '''        hl = max(len(D.test_idx) / 2.0, 7.0)
        BASE = (None, al_grid[0], al_grid[0], 0.0, 0.0)
        starts = list(b0s)

        def choose(t):
            age = np.array([(t - b) / 96.0 for b in starts]); wb = 0.5 ** (age / hl); wb /= wb.sum()
            score = {c: float(np.dot(wb, v)) for c, v in cand.items()}
            base_blk = np.array(cand[BASE])
            wins = {c: float(np.dot(wb, np.array(v) < base_blk)) for c, v in cand.items()}
            ok = {c: v * (1 + 0.004 * ((c[3] > 0) + (c[4] > 0))) for c, v in score.items() if wins[c] >= MINWIN}
            near = [BASE]
            if ok:
                c0 = min(ok, key=ok.get)
                if ok[c0] <= score[BASE] * (1 - GATE):
                    near = [c for c in ok if ok[c] <= ok[c0] * (1.003 if short else 1.015)]
            avg = lambda Pf_, lev_, last_, Lv_: np.mean([combine(Pf_, lev_, last_, Lv_[(c[0], c[1])], Lv_[(c[0], c[2])], c[3], c[4]) for c in near], 0)
            st = {tau: float(np.dot(wb, [nr(anchor(avg(Pf_, lev_, last_, Lv_), last_, tau) - Yb_) for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS}
            tau = min(st, key=st.get)
            if st[tau] > st[0] * 0.999:
                tau = 0
            return near, avg, tau, st[tau], score[BASE], min(near, key=score.get)

        def add_block(b0, Pf, lev, last, Lv, Yb):
            starts.append(b0); store.append((Pf, lev, last, Lv, Yb))
            for c in cand:
                cand[c].append(nr(combine(Pf, lev, last, Lv[(c[0], c[1])], Lv[(c[0], c[2])], c[3], c[4]) - Yb))

        near, avg, tau, v, v_lam0, bc = choose(ft)
        (half, a_l, a_s, lam, mu) = bc; a = a_l
        # test: re-choose every 14 days from all blocks that are over; level head refit every day, shape head every 14 days
        preds, nsel = [], []
        T = D.test_idx
        for k in range(0, len(T), 14):
            blk = T[k:k + 14]
            if k:
                near, avg, tau, _, _, _ = choose(int(blk[0]))
            nsel.append(len(near))
            Pf, lev, Lv, last = blocks_pred(ra, blk, al_grid, HALVES, 14, None)
            preds.append(anchor(avg(Pf, lev, last, Lv), last, tau))
            Yb = D.y[blk[:, None] + np.arange(H)]
            for j0 in range(0, len(blk), BLEN):                 # becomes validation data for the NEXT test blocks only
                sl = slice(j0, j0 + BLEN)
                if len(blk[sl]) == BLEN:
                    add_block(int(blk[j0]), Pf[sl], lev[sl], last[sl], {q: w[sl] for q, w in Lv.items()}, Yb[sl])
        pred = np.concatenate(preds)
        near = [None] * int(np.mean(nsel))
'''
s = s[:i] + new + s[j:]
open('ra30_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
