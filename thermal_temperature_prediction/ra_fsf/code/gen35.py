"""builds ra35_fsf.py (v35 = v34, but the near-tied FSF-base settings are chosen on the RA validation weeks).
v34 picks the near-tied (depth, alpha) of the FSF base on the last validation days only (fsf_bench.select). v35 scores every
(depth, alpha) on the same 6-11 weekly validation blocks that choose the RA settings (recent + spread over months; each block uses an
FSF refitted at its own start, past data only), weighted by closeness to the test (half-life = half the test length), and averages
every setting within RA_FTIE (1%) of the lowest weighted score. Falls back to the v34 choice when there is no validation block."""
s = open('ra34_fsf.py', encoding='utf-8').read().replace('ra34', 'ra35').replace('RA34', 'RA35')


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


a = "        al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6] + [-1e3, -1e4, -1e5]\n"
rep(a, a + '''        if b0s:                                   # v35: FSF-base near-ties chosen on the weighted validation weeks
            wsel = 0.5 ** (np.array([(ft - b) / 96.0 for b in b0s]) / max(len(D.test_idx) / 2.0, 7.0)); wsel /= wsel.sum()
            fsc = {}
            for M_ in (1, 2, 3):
                for j, b0 in enumerate(b0s):
                    days = np.array([b0 + 96 * q for q in range(BLEN)])
                    fm = F.FSF(M_, FB.ALPHAS, L, Dn, nk, H, "time_path").fit(D, C, D.train_starts(b0, L, 4))
                    Yb = D.y[days[:, None] + np.arange(H)]
                    for a_ in FB.ALPHAS:
                        fsc.setdefault((M_, float(a_)), np.zeros(len(b0s)))[j] = nr(fm.predict(D, C, days, a_) - Yb)
            fsw = {k: float(np.dot(wsel, v)) for k, v in fsc.items()}
            lo = min(fsw.values())
            ra.MA = [k for k in fsw if fsw[k] <= lo * (1 + FTIE)]
            print(f"{key} S{sc}: v35 FSF base on {len(b0s)} validation weeks = mean of {len(ra.MA)}: {ra.MA}", flush=True)
''')
open('ra35_fsf.py', 'w', encoding='utf-8').write(s)
print('ok ra35_fsf.py')
