"""Numbers for the single ICOT network (not used in the paper; single network removed in the
revision): ID and LOCO MAE per
nutrient, canonical accuracy, the five lowest-accuracy classes, and the mixture-progression
and polar-additive values of the single network (the paper's Fig. 7 is drawn from ICOT-ens, fig_mixtures.py).
Inputs : runs/single_network/{id,loco} (train_icot_id.py, train_icot_loco.py)
Output : printed, and results/single_network_numbers.json, results/single_network_per_class.csv
"""
import paths
import glob, json, os
import numpy as np, pandas as pd
R = str(paths.RUNS / 'single_network')
N = ['carb', 'fat', 'protein']; out = {}
SK = None   # all 56 classes reported
idf = pd.read_csv(f'{R}/id/predictions_id.csv'); idf = idf[idf.class_name != SK]
e = np.stack([np.abs(idf[f'pred_{t}'] - idf[f'true_{t}']) for t in N], 1)
out['id_mae'] = e.mean(); out.update({f'id_mae_{t}': e[:, j].mean() for j, t in enumerate(N)})
out.update({f'id_p90_{t}': np.percentile(e[:, j], 90) for j, t in enumerate(N)})
out['id_carb_median'] = np.median(e[:, 0]); out['id_overall_p90'] = np.percentile(e.mean(1), 90)
for L in range(4): out[f'id_acc_l{L}'] = (idf[f'pred_l{L}'] == idf[f'true_l{L}']).mean()
allc = np.all([idf[f'pred_l{L}'] == idf[f'true_l{L}'] for L in range(4)], 0)
pc_acc = pd.Series(allc).groupby(idf.class_name.values).mean()
out['id_comb_acc_min5'] = pc_acc.nsmallest(5).round(3).to_dict()
rows, lo = [], []
for p in sorted(glob.glob(f'{R}/loco/*/predictions.csv')):
    c = os.path.basename(os.path.dirname(p))
    if c == SK: continue
    d = pd.read_csv(p); lo.append(d)
    ee = np.stack([np.abs(d[f'pred_{t}'] - d[f'true_{t}']) for t in N], 1)
    rows.append({'class': c, 'n': len(d), 'mae': ee.mean(), **{t: ee[:, j].mean() for j, t in enumerate(N)},
                 **{f'pred_{t}': d[f'pred_{t}'].mean() for t in N}, **{f'true_{t}': d[f'true_{t}'].iloc[0] for t in N}})
pcl = pd.DataFrame(rows).set_index('class'); lo = pd.concat(lo)
out['ood_per_sample'] = float((pcl.mae * pcl.n).sum() / pcl.n.sum()); out['ood_macro'] = pcl.mae.mean()
out.update({f'ood_median_{t}': pcl[t].median() for t in N}); out['ood_median_overall'] = pcl.mae.median()
out.update({f'ood_p90_{t}': np.percentile(pcl[t], 90) for t in N})
out['ood_worst_carb'] = pcl.carb.nlargest(4).round(3).to_dict(); out['ood_worst_overall'] = pcl.mae.nlargest(5).round(3).to_dict()
out['ood_best'] = pcl.mae.nsmallest(5).round(3).to_dict()
for L in range(4): out[f'ood_acc_l{L}'] = (lo[f'pred_l{L}'] == lo[f'true_l{L}']).mean()
for c in ['milk_1', 'Coffee_8sp', 'Tea_6Bags', 'milk_2_Sugar_3Cup', 'Tea_6Bags_Milk_400_Sugar_1Cup']:
    if c in pcl.index: out[f'cls_{c}'] = pcl.loc[c, ['mae', 'carb', 'fat', 'protein', 'pred_carb', 'pred_fat', 'pred_protein', 'true_carb', 'true_fat', 'true_protein']].round(3).to_dict()
pcl.to_csv(paths.RESULTS / 'single_network_per_class.csv')
json.dump(out, open(paths.RESULTS / 'single_network_numbers.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, v if isinstance(v, dict) else round(float(v), 4))

# --- mixture numbers (single network): same class lists and step rules as fig_mixtures.py
import re
N3 = [f'{a}_{t}' for a in ('true', 'pred') for t in N]
prog = {'coffee': ['Coffee_8sp', 'Coffee_8sp_Milk_800', 'Coffee_8sp_Milk_800_Sugar_2Cup'],
        'tea': ['Tea_6Bags', 'Tea_6Bags_Milk_400', 'Tea_6Bags_Milk_400_Sugar_1Cup'], 'milk': ['milk_2', 'milk_2_Sugar_2Cup']}
print('\nprogressions (true / ID pred / OOD pred, carb fat protein):')
for p, cl in prog.items():
    for c in cl:
        i, o = idf[idf.class_name == c], lo[lo.class_name == c]
        print(f'  {c:34s} true {i[[f"true_{t}" for t in N]].mean().round(2).tolist()}  ID {i[[f"pred_{t}" for t in N]].mean().round(2).tolist()}  OOD {o[[f"pred_{t}" for t in N]].mean().round(2).tolist()}')
def step(s):
    s = s.lower()
    if 'genelectrolyte' in s:
        m = re.search(r'sugar[_-]?(\d+)cup', s); return f'Electrolyte+{m.group(1)}cup' if m else 'Electrolyte'
    if 'water' in s and 'salt' in s and 'sugar' in s: return 'Water+Salt+Sugar'
    if 'water' in s and 'salt' in s: return 'Water+Salt'
    return None
print('polar additives (mean per-capture overall MAE):')
for nm, df in (('ID', idf), ('OOD', lo)):
    df = df.copy(); df['step'] = df.class_name.astype(str).map(step); df = df[df.step.notna()]
    df['m'] = np.mean(np.abs(df[[f'true_{t}' for t in N]].to_numpy() - df[[f'pred_{t}' for t in N]].to_numpy()), 1)
    print(' ', nm, df.groupby('step').m.mean().round(3).to_dict())
