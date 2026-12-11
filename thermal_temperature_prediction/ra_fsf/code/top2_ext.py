"""top-2 count of a RA version vs outside baselines only and vs all models. python top2_ext.py ra26"""
import sys, pandas as pd
sg = {'a2': 2.105, 'm100': 2.817, 'frontier': 4.448, 'dc1': 0.546, 'dc2': 6.534}
ext = ['LightGBM', 'XGBoost', 'RF', 'TiDE', 'TSMixer', 'KAF (literature)', 'LFM (literature)', "FSF (yesterday's inputs)"]
a = pd.read_csv('fliess_exp/accuracy_nrmse_all.csv'); a = a[~a.model.isin(['LSA', 'TOP'])]
for v in sys.argv[1:]:
    r = pd.read_csv(f'fliess_exp/{v}_fsf.csv'); r = r[r.dataset != 'kula']
    ce = ca = 0; miss = []
    for _, x in r.iterrows():
        g = a[(a.dataset == x.dataset) & (a.scenario == x.scenario)]; n = x.test_C / sg[x.dataset]
        ke = 1 + (g[g.model.isin(ext)].nrmse < n).sum(); ka = 1 + (g.nrmse < n).sum()
        ce += ke <= 2; ca += ka <= 2
        if ke > 2: miss.append(f'{x.dataset} S{x.scenario}')
    print(f'{v}: top-2 vs outside baselines {ce}/15 (miss {miss}) | top-2 vs all models {ca}/15')
