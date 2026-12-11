"""Table III, other splits: ICOT-ens, ICOT-RF, phys-GBM and the baselines on block ID, T3
and T4; per-sample and macro MAE, paired Wilcoxon on per-class MAE (ICOT-ens vs. each).
Inputs : results/icot_ens_splits (icot_ens_splits.py --summarize),
         results/e3_calib1_<split>_* (baselines.py --split <split>)
Output : results/table_splits.csv
"""
import json

import paths
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from icot_rf import SKIP
rows = []
for split in ('idblock', 't3', 't4'):
    S = pd.read_csv(f'{paths.RESULTS}/icot_ens_splits/summary.csv'); S = S[S.split == split].set_index('model')
    ens = pd.read_csv(f'{paths.RESULTS}/icot_ens_splits/{split}_ens_per_class.csv', index_col=0)['mae']
    models = {f'ICOT-{k}': (S.loc[k, 'mae_per_sample'], pd.read_csv(f'{paths.RESULTS}/icot_ens_splits/{split}_{k}_per_class.csv', index_col=0)['mae'])
              for k in ('ens', 'rf', 'gbm')}
    e3s = json.load(open(f'{paths.RESULTS}/e3_calib1_{split}_summary.json'))
    e3 = pd.read_csv(f'{paths.RESULTS}/e3_calib1_{split}_per_class.csv')
    for m, v in e3s.items():
        pc = e3[e3.model == m].set_index('class')['mae']
        models[m] = (v['mae_per_sample'], pc[~pc.index.isin(SKIP)])
    for k, (ps, pc) in models.items():
        c = ens.index.intersection(pc.index)
        r = {'split': split, 'model': k, 'mae_per_sample': ps, 'mae_macro': pc.mean(), 'classes': len(c)}
        if k != 'ICOT-ens' and len(c) >= 6:
            r['p_ens_vs'] = wilcoxon(ens[c], pc[c]).pvalue; r['ens_better_on'] = int((ens[c] < pc[c]).sum())
        rows.append(r)
df = pd.DataFrame(rows).sort_values(['split', 'mae_per_sample'])
df.to_csv(f'{paths.RESULTS}/table_splits.csv', index=False)
print(df.to_string(index=False, float_format='%.4f'))
