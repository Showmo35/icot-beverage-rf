"""Intervention statistics for the single ICOT network (not used in the paper; single network
removed in the revision): per-sample and macro MAE of each
replacement, paired Wilcoxon on per-class MAE against the original embedding.
Input : results/e2_single_network_per_class.csv (interventions.py --merge)
Output: results/e2_single_network_stats.csv
"""
import pandas as pd
from scipy.stats import wilcoxon

import paths

run = 'single_network'
d = pd.read_csv(paths.RESULTS / f'e2_{run}_per_class.csv')
w = d.n / d.n.sum()
rows = []
for k in ('orig', 'shuffle_in', 'shuffle_x', 'constant', 'oracle'):
    r = {'intervention': k, 'mae_per_sample': (d[f'mae_{k}'] * w).sum(), 'mae_macro': d[f'mae_{k}'].mean(),
         'carb_per_sample': (d[f'mae_carb_{k}'] * w).sum()}
    if k != 'orig':
        r['p_vs_orig'] = wilcoxon(d[f'mae_{k}'], d.mae_orig).pvalue
        r['classes_worse'] = int((d[f'mae_{k}'] > d.mae_orig).sum())
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(paths.RESULTS / f'e2_{run}_stats.csv', index=False)
print(df.to_string(index=False, float_format='%.4f'))
