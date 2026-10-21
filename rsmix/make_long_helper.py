"""
make_long_helper.py - makes rsmix_long.py, a copy of rsmix_final.py with a 5th linear helper that looks back further.

  scenario 4 = 10 days of history + calendar  (helpers look back 1, 2, 4, 7 and 10 days)
  scenario 5 = 14 days of history + calendar  (helpers look back 1, 2, 4, 7 and 14 days)

Nothing else changes. Scenario 2 (7 days + calendar) is the fair comparison, so run 2, 4 and 5 together.

Steps (in the folder that holds rsmix_final.py and prob1.csv):
    python make_long_helper.py
    python rsmix_long.py prob1.csv --protocol kula --models RSMix-H RSMix-uniform --scenarios 2 4 5 --seeds 0 1 2 --out long_history_results
"""
import sys

src = open("rsmix_final.py", encoding="utf-8").read()


def sub(old, new):
    global src
    if old not in src:
        sys.exit("Could not find this expected code in rsmix_final.py, so nothing was changed:\n" + old)
    src = src.replace(old, new, 1)


sub('KULA_SCEN = {1: (672, False), 2: (672, True), 3: (96, True)}',
    'KULA_SCEN = {1: (672, False), 2: (672, True), 3: (96, True), 4: (960, True), 5: (1344, True)}   # 4 = 10 days, 5 = 14 days')
sub('def load_kula(path):',
    '# scenarios 4 and 5 are compared with scenario 2 (7 days + calendar) in the printed benchmark lines\n'
    'for _d in (KULA_PAPER, KULA_TUNED):\n'
    '    for (_m, _s), _v in list(_d.items()):\n'
    '        if _s == 2:\n'
    '            _d[(_m, 4)] = _v\n'
    '            _d[(_m, 5)] = _v\n\n\n'
    'def load_kula(path):')
sub('subs = [l for l in hp.get("subs", (96, 192, 384, 672)) if l <= L] or [L]',
    'subs = [l for l in hp.get("subs", (96, 192, 384, 672) + ((L,) if L > 672 else ())) if l <= L] or [L]')
sub('"all": (96, 192, 384, 672), "long": (384, 672)} if L > 96 else',
    '"all": (96, 192, 384, 672) + ((L,) if L > 672 else ()), "long": (384, 672)} if L > 96 else')
open("rsmix_long.py", "w", encoding="utf-8").write(src)
print("Written rsmix_long.py (scenario 4 = 10 days, scenario 5 = 14 days of history)")
