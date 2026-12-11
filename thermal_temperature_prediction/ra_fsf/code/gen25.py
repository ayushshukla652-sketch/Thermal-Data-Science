"""builds ra25_fsf.py (v25 = v10 with the weak ridge strengths (10, 100) allowed on every data set, not only on short ones).
LS-FSF, which leads on DC1 S2 and Frontier S3, uses alphas down to 0.1; v4 had restricted weak ridges to < 120 training days.
The same validation gate (>= 1 % better than FSF-0 on >= 55 % of blocks, near-ties to the strongest shrinkage) decides."""
s = open('ra10_fsf.py', encoding='utf-8').read()
s = s.replace('ra10', 'ra25').replace('RA10', 'RA25')
a = "al_grid = ([100] if short else []) + [1e3, 1e4, 1e5, 1e6]"
assert s.count(a) == 1
s = s.replace(a, "al_grid = [10, 100, 1e3, 1e4, 1e5, 1e6]")
open('ra25_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
