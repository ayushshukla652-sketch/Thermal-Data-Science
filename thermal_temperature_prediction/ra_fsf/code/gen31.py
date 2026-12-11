"""builds ra31_fsf.py (v31 = v29 with recency-weighted re-selection: once the test has started, validation blocks are weighted
with a 28-day half-life from the current origin (v29: half the test length, e.g. 73 days on M100), so the rolling choice follows
the most recent weeks). The first choice, before the test, is unchanged."""
s = open('ra29_fsf.py', encoding='utf-8').read().replace('ra29', 'ra31').replace('RA29', 'RA31')
a = "            age = np.array([(t - b) / 96.0 for b in starts]); wb = 0.5 ** (age / hl); wb /= wb.sum()\n"
assert s.count(a) == 1
s = s.replace(a, "            age = np.array([(t - b) / 96.0 for b in starts]); wb = 0.5 ** (age / (hl if t == ft else min(hl, 28.0))); wb /= wb.sum()\n")
open('ra31_fsf.py', 'w', encoding='utf-8').write(s); print('ok')
