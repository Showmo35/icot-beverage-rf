"""T2 (unseen combination) inside LOCO: the 12 cells of the milk 3 x 4 fat x sucrose design.

Holding out one cell leaves both its fat regime and its sucrose level in training, so these
12 LOCO folds are unseen-combination tests (Sec. VI-A). Paired Wilcoxon over the 12 cells.
Inputs : results/ens_per_class.csv (table_main.py), results/e3_calib1_loco_per_class.csv
Output : results/t2_milk_cells.csv
"""
import pandas as pd
from scipy.stats import wilcoxon

import paths

R = paths.RESULTS
pc = pd.read_csv(R / 'ens_per_class.csv', index_col=0)
cells = [f'milk_{i}{s}' for i in (1, 2, 3) for s in ['', '_Sugar_1Cup', '_Sugar_2Cup', '_Sugar_3Cup']]
e3 = pd.read_csv(R / 'e3_calib1_loco_per_class.csv')
M = {'ICOT-ens': pc.loc[cells, 'mae'], 'phys-GBM': pc.loc[cells, 'gbm']}
if pc.loc[cells, 'single'].notna().all():   # single ICOT network, only if it was trained (not in the paper)
    M['ICOT single'] = pc.loc[cells, 'single']
for m in ['nearest1', 'nearest3', 'gbm_pca', 'phys_ridge', 'ridge', 'pls']:
    M[m] = e3[e3.model == m].set_index('class').loc[cells, 'mae']
n = pc.loc[cells, 'n']
rows = []
for k, v in M.items():
    r = {'model': k, 'per_sample': float((v * n).sum() / n.sum()), 'macro': float(v.mean())}
    if k != 'ICOT-ens':
        r['p'] = wilcoxon(M['ICOT-ens'], v).pvalue
        r['ens_wins'] = int((M['ICOT-ens'] < v).sum())
    rows.append(r)
d = pd.DataFrame(rows).sort_values('per_sample')
d.to_csv(R / 't2_milk_cells.csv', index=False)
print(d.round(4).to_string(index=False))
