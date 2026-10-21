import numpy as np, pandas as pd, cuda_opt_code_val as b
df = b.load_data(b.find_file("prob1.csv")); y = df[b.TARGET]
H, D, S = 96, pd.Timedelta(days=1), pd.Timedelta(minutes=15)

def curve(day, back):                      # same clock times, 'back' days earlier
    return y.reindex(pd.date_range(day, periods=H, freq="15min") - back * D).to_numpy()

def forecast(day):
    f1 = curve(day, 1)                                              # voice 1: same time yesterday
    f2 = np.mean([curve(day, 7 * k) for k in (1, 2, 3, 4)], axis=0)  # voice 2: same weekday, last 4 weeks
    now = y.reindex(pd.date_range(day - 16 * S, periods=16, freq="15min")).to_numpy()
    before = y.reindex(pd.date_range(day - D - 16 * S, periods=16, freq="15min")).to_numpy()
    f3 = f1 + np.nanmean(now - before)                              # voice 3: yesterday moved to today's level
    comb = (f1 + f2 + f3) / 3                                       # equal weights, nobody dominates
    week = np.array([curve(day, k) for k in range(1, 8)])
    lo, hi = np.nanmin(week, 0), np.nanmax(week, 0); pad = 0.1 * (hi - lo)
    safe = np.clip(comb, lo - pad, hi + pad)                        # guard: stay near last week's range
    return f1, f2, f3, comb, safe

days = pd.date_range(b.TEST_START, b.TEST_END, freq="D")
names = ["Same time yesterday", "Same weekday, last 4 weeks", "Yesterday at today's level", "Equal-weight mix", "Mix + guard"]
err = {n: [] for n in names}; allact = []; allpred = {n: [] for n in names}; clipped, total, cover = 0, 0, []
for d in days:
    act = curve(d, 0)
    if np.isnan(act).any(): continue
    fc = forecast(d)
    if any(np.isnan(f).any() for f in fc): continue
    for n, f in zip(names, fc):
        err[n].append(np.sqrt(np.mean((f - act) ** 2))); allpred[n].append(f)
    allact.append(act)
    clipped += int((fc[3] != fc[4]).sum()); total += H
    past = [forecast(d - k * D) for k in range(1, 15)]                # safety margin from last 14 days' errors
    res = np.concatenate([curve(d - k * D, 0) - p[4] for k, p in zip(range(1, 15), past)])
    res = res[~np.isnan(res)]
    if len(res): cover.append(np.mean(act <= fc[4] + np.quantile(res, 0.9)))
print(f"days scored: {len(err[names[0]])}")
A = np.concatenate(allact); top = A >= np.quantile(A, 0.9)          # hottest 10% over ALL test days
for n in names: print(f"{n:30s} N-RMSE {np.mean(err[n]):.4f}   hottest-10% bias {np.mean(np.concatenate(allpred[n])[top] - A[top]):+.3f}")
print(f"guard changed {100 * clipped / max(total, 1):.1f}% of forecast points")
print(f"safety upper bound held on {100 * np.mean(cover):.0f}% of points (target 90%)")
