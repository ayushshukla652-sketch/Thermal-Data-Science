"""builds ra18_fsf.py (K=6) and ra19_fsf.py (K=12): v10 + reduced-rank shape fix. The multi-output ridge's 96 shape-residual
predictions are projected on the top-K principal directions of the (recency-weighted) training shape residuals (denoises the 96 outputs)."""
for ver, K in (("18", 6), ("19", 12)):
    s = open('ra10_fsf.py', encoding='utf-8').read()
    s = s.replace('ra10', 'ra' + ver).replace('RA10', 'RA' + ver)
    old = "        return {a: ((Xq - mx) / sd) @ (np.linalg.solve(G + a * sw / 1000 * np.eye(len(G)), b)) + my for a in alphas}\n"
    assert old in s
    new = f'''        Yc = (Y[:, 1:] - my[1:]) * np.sqrt(wt)[:, None]
        Vk = np.linalg.svd(Yc, full_matrices=False)[2][:{K}].T
        out = {{}}
        for a in alphas:
            P = ((Xq - mx) / sd) @ (np.linalg.solve(G + a * sw / 1000 * np.eye(len(G)), b)) + my
            P[:, 1:] = my[1:] + (P[:, 1:] - my[1:]) @ Vk @ Vk.T
            out[a] = P
        return out
'''
    s = s.replace(old, new, 1)
    open(f'ra{ver}_fsf.py', 'w', encoding='utf-8').write(s)
print('ok')
