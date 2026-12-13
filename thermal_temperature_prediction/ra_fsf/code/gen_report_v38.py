"""builds make_weekly_report_14dec_v38.py: the 14 Dec report with Section 6 using RA-FSF v38 against all three tree models (LightGBM, XGBoost, RF)
at 48 h and 7 days. The original report script and PDF stay untouched. python gen_report_v38.py"""
s = open('make_weekly_report_14dec.py', encoding='utf-8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
rep('PDF_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-14.pdf")', 'PDF_OUT = os.path.join(OUTD, "Weekly_Report_2026-12-14_v38.pdf")')
rep('os.path.join(OUTD, "Weekly_Report_2026-12-14.html")', 'os.path.join(OUTD, "Weekly_Report_2026-12-14_v38.html")')
rep('"Weekly_Report_2026-12-14.pdf", "This report"', '"Weekly_Report_2026-12-14_v38.pdf", "This report"')
i0 = s.index('HZC = ("v10_clean"'); i1 = s.index('# ---------------------------------------------------------------- compute')
s = s[:i0] + '''TREES = ["LightGBM", "XGBoost", "RF"]
HZ["best_tree"] = HZ[TREES].min(axis=1)
hz_rows = []
for ds in DSS + ("kula",):
    row = [SHORT[ds]]
    for h in ("48h", "7d"):
        for _, r in HZ[(HZ.horizon == h) & (HZ.dataset == ds)].sort_values("scenario").iterrows():
            a, b = r.v38_clean, r.best_tree
            if pd.isna(b):
                row.append(f"{a:.3f} / –")
            else:
                row.append(f"<b>{a:.3f}</b> / {b:.3f}" if a < b else f"{a:.3f} / <b>{b:.3f}</b>")
    hz_rows.append(row)
HZL = HZ[HZ.best_tree.notna()]
def cnt(h, c, k):
    g = HZL[HZL.horizon == h]
    return int((g[c] < g.best_tree).sum()) if k == "ahead" else int((g[TREES].lt(g[c], axis=0).sum(1) <= 1).sum())
hz_n = {(h, c, k): cnt(h, c, k) for h in ("48h", "7d") for c in ("v10_clean", "v29_clean", "v38_clean") for k in ("ahead", "top2")}
hz_win = [f"{SHORT[r.dataset]} S{r.scenario} {r.horizon.replace('h', ' h').replace('7d', '7 d')}" for _, r in HZL.iterrows() if r.best_tree < r.v38_clean]

''' + s[i1:]
rep('''    f"<li><b>Longer lead time</b> (rerun after fixing a look-ahead): RA-FSF v29 is ahead of LightGBM in {hz_n[('48h', 'v29_clean')]} of 15 settings at 48 h "
    f"and {hz_n[('7d', 'v29_clean')]} of 15 at 7 days (v10: {hz_n[('48h', 'v10_clean')]} and {hz_n[('7d', 'v10_clean')]}).</li>"''',
    '''    f"<li><b>Longer lead time</b> (rerun after fixing a look-ahead): RA-FSF v38 is top 2 among itself and LightGBM, XGBoost and RF in {hz_n[('48h', 'v38_clean', 'top2')]} of 15 settings at 48 h "
    f"and {hz_n[('7d', 'v38_clean', 'top2')]} of 15 at 7 days, and ahead of all three in {hz_n[('48h', 'v38_clean', 'ahead')]} and {hz_n[('7d', 'v38_clean', 'ahead')]}.</li>"''')
rep('RA-FSF v10 and v29 at the same lead times, with a look-ahead fix", "lgb_hor.py, gen_hor.py → hor_compare_clean.csv', 'XGBoost, RF and RA-FSF v10/v29/v38 at the same lead times, with a look-ahead fix", "lgb_hor.py, tree_hor.py, gen_hor.py → hor_compare_clean.csv')
a = s.index('add("<p>LightGBM retrained to forecast 48 h'); b = s.index("add(\"<h2>7. Ranking")
s = s[:a] + '''add("<p>LightGBM, XGBoost and RF retrained to forecast 48 h and 7 days ahead (same tuned settings as at 24 h, one seed); RA-FSF v10, v29 and v38 run at the same lead times. "
    "<b>Look-ahead fixed:</b> in the first v10 run (8 Dec) the targets of the last validation days reached up to 1 day (48 h) or 6 days (7 d) into the test period. "
    "Now the validation days are moved back so that every target ends before the test starts, and the rolling versions re-use a test week for re-selection only after its targets are over (gen_hor.py). "
    "Cells: RA-FSF v38 / lowest of the three tree models, N-RMSE; bold = lower.</p>")
add(table(["Dataset", "48 h · S1", "48 h · S2", "48 h · S3", "7 d · S1", "7 d · S2", "7 d · S3"], hz_rows, [10, 15, 15, 15, 15, 15, 15], cls="sym"))
add(f'<p class="note">Ahead of all three tree models / top 2 among RA-FSF and the three: v38 {hz_n[("48h", "v38_clean", "ahead")]} / {hz_n[("48h", "v38_clean", "top2")]} at 48 h, {hz_n[("7d", "v38_clean", "ahead")]} / {hz_n[("7d", "v38_clean", "top2")]} at 7 days; '
    f'v29 {hz_n[("48h", "v29_clean", "ahead")]} / {hz_n[("48h", "v29_clean", "top2")]} and {hz_n[("7d", "v29_clean", "ahead")]} / {hz_n[("7d", "v29_clean", "top2")]}. '
    f'Tree model lower than v38 in {len(hz_win)} of 30 settings (DC2 at 7 days has only 16 test days). No tree-model run for Kula; at 7 days Kula S1–S2 had no clean validation week, so RA-FSF keeps the plain FSF base. '
    'All values: hor_compare_clean.csv.</p>')

''' + s[b:]
rep('"<li><b>Longer lead time:</b> RF and XGBoost at 48 h and 7 days, and RA-FSF v30 at those lead times, are still to run.</li></ul>")', '"<li><b>Longer lead time:</b> RA-FSF v30 and v40 at 48 h and 7 days are still to run.</li></ul>")')
rep('["lgb_hor.py, gen_hor.py, hor_compare.py", "48 h / 7-day LightGBM and RA-FSF (clean)",', '["lgb_hor.py, tree_hor.py, gen_hor.py, hor_compare.py", "48 h / 7-day tree models and RA-FSF (clean)",')
open('make_weekly_report_14dec_v38.py', 'w', encoding='utf-8').write(s)
print('ok')
