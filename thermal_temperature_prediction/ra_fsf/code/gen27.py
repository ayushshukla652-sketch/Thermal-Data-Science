"""builds ra27_fsf.py (v27 = v24 options + near-tie averaging instead of near-tie picking).
All settings that pass the gate and lie within the near-tie band of the validation-best setting (0.3 % short data, 1.5 % long)
are averaged with equal weight. Every part of the forecast (FSF base, ridge level, ridge shape fix, blend weights) is linear in
the ridge outputs, so the average is ONE linear forecaster whose coefficients are the mean of the near-tie coefficients
(a spectral-shrinkage ridge), not an ensemble of different models. Removes the noisy single pick that made v6-v26 swing."""
s = open('ra24_fsf.py', encoding='utf-8').read()
s = s.replace('ra24', 'ra27').replace('RA24', 'RA27')
i = s.index("        bc = BASE\n        if ok:")
j = s.index("        err = pred - D.y[D.test_idx[:, None] + np.arange(H)]\n")
new = '''        near = [BASE]
        if ok:
            c0 = min(ok, key=ok.get)
            if ok[c0] <= score[BASE] * (1 - GATE):
                near = [c for c in ok if ok[c] <= ok[c0] * (1.003 if short else 1.015)]
        bc = near[0] if len(near) == 1 else min(near, key=score.get)
        avg = lambda Pf_, lev_, last_, Lv_: np.mean([combine(Pf_, lev_, last_, Lv_[(c[0], c[1])], Lv_[(c[0], c[2])], c[3], c[4]) for c in near], 0)
        base = score[BASE]
        st = {tau: float(np.dot(wb, [nr(anchor(avg(Pf_, lev_, last_, Lv_), last_, tau) - Yb_) for (Pf_, lev_, last_, Lv_, Yb_) in store])) for tau in TAUS}
        tau = min(st, key=st.get)
        if st[tau] > st[0] * 0.999:
            tau = 0
        (half, a_l, a_s, lam, mu) = bc
        v = st[tau]; v_lam0 = base; a = a_l
        # test: shape head refit every 14 days, level head every day
        alph = sorted({x for c in near for x in (c[1], c[2])}); hal = sorted({c[0] for c in near}, key=lambda h: (h is not None, h or 0))
        Pf, lev, Lv, last = blocks_pred(ra, D.test_idx, alph, hal, 14, None)
        pred = anchor(avg(Pf, lev, last, Lv), last, tau)
'''
s = s[:i] + new + s[j:]
s = s.replace("rows.append(dict(dataset=key,", "rows.append(dict(n_avg=len(near), dataset=key,", 1)
s = s.replace('print(f"{key} S{sc}: half', 'print(f"{key} S{sc}: avg {len(near)} half', 1)
open('ra27_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
