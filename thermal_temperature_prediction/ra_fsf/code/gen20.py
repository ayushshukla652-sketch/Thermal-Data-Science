"""ra20_fsf.py = v10 + weekly-lag driver profile: for scenarios with a 7-day history, the drivers' 6-block (4 h) profile of the
same day one week before the forecast day (relative to the last-day driver mean) joins the relative features. Information already inside the
allowed 7-day look-back, but the v10 features only used the last day of drivers."""
s = open('ra10_fsf.py', encoding='utf-8').read().replace('ra10', 'ra20').replace('RA10', 'RA20')
old = "            f.append((blk - c96[:, None, :]).reshape(len(s), -1))                     # driver profile of the last day\n"
assert old in s
new = old + """            if L >= 672:
                wk = np.stack([C[s[:, None] + np.arange(-672 + 16 * j, -672 + 16 * (j + 1)), :Dn].mean(1) for j in range(6)], 1)
                f.append((wk - c96[:, None, :]).reshape(len(s), -1))                  # same day one week earlier (weekly lag)
"""
s = s.replace(old, new, 1)
open('ra20_fsf.py', 'w', encoding='utf-8').write(s); print('ok')
