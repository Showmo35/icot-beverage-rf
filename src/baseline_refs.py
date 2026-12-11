"""Review round 3 (2026-12-10): extra LOCO references from saved predictions, no training.
  - constant predictor: training-capture mean (and median) of each nutrient, per LOCO fold
  - phys-GBM averaged 50/50 with each other baseline (is any GBM pair as good as ICOT-ens?)
  - per-nutrient MAE, relative MAE (MAE / mean true value) and pooled R^2
ICOT-ens / ICOT-RF = seeds 4-6 (icot_rf/full_cal_s*), phys-GBM = in-fold refit (phys_models.py).
Output: results/review3_baselines.csv  (needs baselines.py LOCO predictions)"""
import paths
import os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from seed_results import load as load_pred
RES = os.path.join(str(paths.WORK), 'results')
d = np.load(f'{paths.CACHE}/arrays_calib1.npz')
names, y = d['names'].astype(str), d['y'].astype(float)
e3 = np.load(f'{RES}/e3_calib1_loco_preds.npz')
gbm = load_pred('phys_models/v21_cal_s1', 'pred_gbm')
rf = [load_pred(f'icot_rf/full_cal_s{s}', 'pred') for s in (4, 5, 6)]
P = {k: np.zeros_like(y) for k in ['phys-GBM', 'const-mean', 'const-median'] + list(e3.files)}
RFp = np.zeros((3,) + y.shape)
for c in np.unique(names):
    te = names == c
    assert np.allclose(gbm[c][0], y[te])
    P['phys-GBM'][te] = gbm[c][1]
    P['const-mean'][te] = y[~te].mean(0); P['const-median'][te] = np.median(y[~te], 0)
    for i in range(3): RFp[i][te] = rf[i][c][1]
for k in e3.files: P[k] = e3[k]
P['ICOT-RF'] = RFp.mean(0)          # for per-nutrient/R2 tables (seed-mean prediction)
for k in e3.files: P[f'phys-GBM + {k}'] = .5 * P['phys-GBM'] + .5 * e3[k]
cls = np.unique(names)
def per_class(p): return pd.Series({c: np.abs(p[names == c] - y[names == c]).mean() for c in cls})
ens_pc = pd.concat([per_class(.5 * P['phys-GBM'] + .5 * RFp[i]) for i in range(3)], axis=1).mean(1)
ens_ps = np.mean([np.abs(.5 * P['phys-GBM'] + .5 * RFp[i] - y).mean() for i in range(3)])
ens_nut = np.mean([np.abs(.5 * P['phys-GBM'] + .5 * RFp[i] - y).mean(0) for i in range(3)], 0)
ens_r2 = np.mean([1 - ((.5 * P['phys-GBM'] + .5 * RFp[i] - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0) for i in range(3)], 0)
rows = [{'model': 'ICOT-ens', 'mae': ens_ps, 'macro': ens_pc.mean(), **{f'mae_{n}': v for n, v in zip('cfp', ens_nut)},
         **{f'rel_{n}': v / y[:, j].mean() for j, (n, v) in enumerate(zip('cfp', ens_nut))},
         **{f'r2_{n}': v for n, v in zip('cfp', ens_r2)}, 'p_vs_ens': np.nan, 'lower_than_ens': np.nan}]
for k, p in P.items():
    e = np.abs(p - y); pc = per_class(p)
    r2 = 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    rows.append({'model': k, 'mae': e.mean(), 'macro': pc.mean(), **{f'mae_{n}': v for n, v in zip('cfp', e.mean(0))},
                 **{f'rel_{n}': v / y[:, j].mean() for j, (n, v) in enumerate(zip('cfp', e.mean(0)))},
                 **{f'r2_{n}': v for n, v in zip('cfp', r2)},
                 'p_vs_ens': wilcoxon(pc, ens_pc).pvalue, 'lower_than_ens': int((pc < ens_pc).sum())})
t = pd.DataFrame(rows).set_index('model'); t.to_csv(f'{RES}/review3_baselines.csv')
pd.set_option('display.width', 250); print(t.round(3).to_string())
print('mean true value (c, f, p):', y.mean(0).round(3))
