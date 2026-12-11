"""Main LOCO table (Table III, OOD-LOCO columns) and the ICOT-ens statistics in Sec. VI-A.

ICOT-ens = 0.5 phys-GBM + 0.5 ICOT-RF (same seed). The table reports seeds 4-6, which were
not used to choose the pairing or the weights; per-class MAE is averaged over seeds.
phys-GBM is deterministic (taken from the seed-1 run of phys_models.py).

Inputs : results/icot_rf/full_cal_s{1..6}, results/phys_models/v21_cal_s1 (fold .npz files),
         results/e3_calib1_loco_per_class.csv (baselines.py), and runs/single_network/loco (single ICOT
         network; optional, not in the paper: its row is added only if those runs exist).
Outputs: results/table_main.csv (one row per model), results/ens_per_class.csv,
         printed: ICOT-ens vs. phys-GBM on seeds 4-6 and on all six seeds.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import paths
from seed_results import load
import loco_stats
from icot_rf import SKIP

NUTR = ['carb', 'fat', 'protein']
RES = str(paths.RESULTS)
gbm = load('phys_models/v21_cal_s1', 'pred_gbm')
C = sorted(c for c in gbm if c not in SKIP)   # 56 classes
n = pd.Series({c: len(gbm[c][0]) for c in C})
w = n.values
B = np.random.default_rng(0).integers(0, len(C), (10000, len(C)))   # class bootstrap


def pcn(p):
    """Per-class, per-nutrient MAE (index class, columns carb fat protein)."""
    return pd.DataFrame({c: np.abs(p[c][1] - p[c][0]).mean(0) for c in C}, index=NUTR).T


def per_sample(m):
    return float((m * n).sum() / n.sum())


def ens_runs(seeds):
    out = {'ICOT-ens': [], 'ICOT-RF': []}
    for s in seeds:
        rf = load(f'icot_rf/full_cal_s{s}', 'pred')
        assert len(rf) == 56, f'seed {s}: {len(rf)} folds'
        out['ICOT-ens'].append(pcn({c: (gbm[c][0], .5 * gbm[c][1] + .5 * rf[c][1]) for c in C}))
        out['ICOT-RF'].append(pcn(rf))
    return out


per = ens_runs((4, 5, 6))
models = {k: sum(v) / len(v) for k, v in per.items()}
seed_ps = {k: [per_sample(d.mean(1)) for d in v] for k, v in per.items()}
models['phys-GBM'] = pcn(gbm)
e3 = pd.read_csv(f'{RES}/e3_calib1_loco_per_class.csv')
for m in ['nearest1', 'gbm_pca', 'nearest3', 'phys_ridge', 'ridge', 'pls']:
    d = e3[e3.model == m].set_index('class').loc[C]
    models[m] = d[[f'mae_{t}' for t in NUTR]].set_axis(NUTR, axis=1)
d = loco_stats.icot_per_class('single_network')
if len(d):   # single ICOT network (train_icot_loco.py): optional, not reported in the paper
    d = d.set_index('class').loc[C]
    models['ICOT, single network'] = d[[f'mae_{t}' for t in NUTR]].set_axis(NUTR, axis=1)

ens = models['ICOT-ens'].mean(1)
rows = []
for k, d in models.items():
    m = d.mean(1)
    boot = (m.values[B] * w[B]).sum(1) / w[B].sum(1)
    r = {'model': k, 'mae_per_sample': per_sample(m),
         'ci_lo': np.percentile(boot, 2.5), 'ci_hi': np.percentile(boot, 97.5), 'mae_macro': m.mean(),
         **{f'{t}_per_sample': per_sample(d[t]) for t in NUTR},
         'seed_sd': np.std(seed_ps[k], ddof=1) if k in seed_ps else np.nan}
    if k != 'ICOT-ens':
        r['p_ens_vs'] = wilcoxon(ens, m).pvalue
        r['ens_better_on'] = int((ens < m).sum())
    rows.append(r)
df = pd.DataFrame(rows).sort_values('mae_per_sample')
df.to_csv(f'{RES}/table_main.csv', index=False)
pd.set_option('display.width', 250)
print(df.to_string(index=False, float_format='%.4f'))

pc = models['ICOT-ens'].assign(mae=ens, n=n, gbm=models['phys-GBM'].mean(1),
                                single=models['ICOT, single network'].mean(1) if 'ICOT, single network' in models else np.nan)
pc.to_csv(f'{RES}/ens_per_class.csv')
print('\nworst ICOT-ens classes:\n', pc.sort_values('mae', ascending=False).head(6).round(3).to_string())


def vs_gbm(label, m):
    g = models['phys-GBM'].mean(1)
    gap = ((m - g).values[B] * w[B]).sum(1) / w[B].sum(1)
    print(f'{label}: {per_sample(m):.3f} vs. phys-GBM {per_sample(g):.3f}, Wilcoxon p = '
          f'{wilcoxon(m, g).pvalue:.4f}, lower on {(m < g).sum()}/{len(C)} classes, '
          f'class-bootstrap 95% CI of the per-sample difference [{np.percentile(gap, 2.5):+.3f}, '
          f'{np.percentile(gap, 97.5):+.3f}]')


print()
vs_gbm('ICOT-ens, seeds 4-6', ens)
all6 = ens_runs((1, 2, 3, 4, 5, 6))['ICOT-ens']
vs_gbm('ICOT-ens, seeds 1-6', (sum(all6) / 6).mean(1))
