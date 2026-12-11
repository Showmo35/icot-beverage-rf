"""LOCO error of ICOT-ens by ground-truth source (Sec. VI-A) and the per-serving numbers.

Groups (by how the nutrient labels were obtained):
  computed : water, sucrose and NaCl solutions (truth from ingredient masses and volumes)
  additive : weighed sucrose or measured milk added to a labelled base
  label    : manufacturer label values (brewed coffee and tea taken as zero)
Input : results/ens_per_class.csv (table_main.py)
Output: results/ground_truth_groups.csv; prints the per-serving carbohydrate error.
"""
import pandas as pd

import paths

R = paths.RESULTS
SERV = 2.4   # 240 ml serving / 100 ml
pc = pd.read_csv(R / 'ens_per_class.csv', index_col=0)


def group(c):
    if c == 'Water' or c.startswith('Sugar_') or c.startswith('Water_Salt'):
        return 'computed'
    if 'Sugar' in c or 'Milk_' in c:
        return 'additive'
    return 'label'


def ps(d, col):
    return float((d[col] * d.n).sum() / d.n.sum())


pc['group'] = [group(c) for c in pc.index]
rows = []
for g, d in list(pc.groupby('group')) + [('all', pc)]:
    rows.append({'group': g, 'classes': len(d), 'captures': int(d.n.sum()),
                 'ens_per_sample': ps(d, 'mae'), 'ens_macro': d.mae.mean(),
                 'ens_carb_per_sample': ps(d, 'carb'), 'gbm_per_sample': ps(d, 'gbm'),
                 'single_per_sample': ps(d, 'single') if d['single'].notna().all() else float('nan'), 'carb_g_per_serving': ps(d, 'carb') * SERV})
summ = pd.DataFrame(rows)
summ.to_csv(R / 'ground_truth_groups.csv', index=False)
pd.set_option('display.width', 220)
print(summ.round(3).to_string(index=False))
print('\nICOT-ens carbohydrate per 240 ml serving: %.2f g (per sample)' % (ps(pc, 'carb') * SERV))
