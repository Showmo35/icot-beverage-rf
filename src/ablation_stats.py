"""Ablation statistics (Sec. VI-B, Fig. 6b; Table S-X for reference): per-class MAE averaged over seeds, paired Wilcoxon tests.

Pairs: canonical pathway A1/A2/A3 vs. A0; A2 vs. A1; parameter-matched A8; flat label A5;
permuted tuples A6; MLP and 2D CNN regressors.
Input : results/e1/<variant>/<split>/fold_*_s*.npz (ablation.py)
Output: results/e1/e1_wilcoxon.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import glob

import paths

R = paths.RESULTS / 'e1'


def per_class(var, split):
    fs = sorted(glob.glob(f'{R}/{var}/{split}/fold_*_s*.npz'))
    if not fs:
        return None
    seeds = sorted({int(f.rsplit('_s', 1)[1][:-4]) for f in fs})
    out = []
    for s in seeds:
        d = [np.load(f, allow_pickle=True) for f in fs if f.endswith(f'_s{s}.npz')]
        nm = np.concatenate([z['names'] for z in d]).astype(str)
        e = np.concatenate([np.abs(z['pred'] - z['y']).mean(1) for z in d])
        out.append(pd.Series(e).groupby(nm).mean())
    return pd.concat(out, axis=1).mean(1)


pairs = [('A1', 'A0'), ('A2', 'A0'), ('A3', 'A0'), ('A8', 'A0'), ('A2', 'A1'), ('A2', 'A6'), ('A2', 'A5'),
         ('A2', 'A8'), ('A1', 'A8'), ('A3', 'A2'), ('D_mlp', 'A0'), ('D_mlp', 'A2'), ('D_cnn', 'A0'),
         ('D_cnn', 'A2'), ('A5', 'A0')]
rows = []
for split in ('loco', 'idblock', 't3', 't4'):
    cache = {}
    for a, b in pairs:
        for v in (a, b):
            if v not in cache:
                cache[v] = per_class(v, split)
        A, B = cache[a], cache[b]
        if A is None or B is None:
            continue
        c = A.index.intersection(B.index)
        rows.append({'split': split, 'a': a, 'b': b, 'classes': len(c), 'macro_a': A[c].mean(),
                     'macro_b': B[c].mean(), 'a_better_on': int((A[c] < B[c]).sum()),
                     'p': wilcoxon(A[c], B[c]).pvalue if len(c) >= 6 else np.nan})
df = pd.DataFrame(rows)
df.to_csv(R / 'e1_wilcoxon.csv', index=False)
print(df.to_string(index=False, float_format='%.4f'))
