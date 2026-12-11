"""builds ra26_fsf.py (v26 = v24 + paired near-tie rule).
v6-v25 broke near-ties (within 1.5 % on validation, long data) by always taking the most strongly shrunk setting, judged by the
signed alpha, so a setting with extra inputs (negative alpha) could never win a tie. v26: start from the validation-best
setting c0; a near-tie c replaces it only if c is at least as good as c0 on >= 50 % of the (weighted) validation blocks
(paired comparison, block by block). Among such c the most strongly shrunk (|alpha|) is taken, as before."""
s = open('ra24_fsf.py', encoding='utf-8').read()
s = s.replace('ra24', 'ra26').replace('RA24', 'RA26')
old = "                bc = max(near, key=lambda c: (c[1] + c[2], c[0] is None))      # most shrinkage among near-ties\n"
assert s.count(old) == 1
new = """                c0b = np.array(cand[c0])
                near = [c for c in near if c == c0 or float(np.dot(wb, np.array(cand[c]) <= c0b)) >= 0.5]   # paired: c holds up block by block
                bc = max(near, key=lambda c: (abs(c[1]) + abs(c[2]), c[0] is None))      # most shrinkage among the paired near-ties
"""
s = s.replace(old, new)
open('ra26_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
