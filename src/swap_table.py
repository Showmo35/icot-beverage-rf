"""Recipe variants (Fig. 6a, fig_ablation.py): other networks in the ICOT-RF slot of ICOT-ens (LOCO).

ICOT-ens = 0.5 phys-GBM + 0.5 ICOT-RF (three members). Each control puts another network
(A0, A1, A8, D_mlp: parameter-matched ablation networks, icot_rf.py --backbone) into the same
recipe, or drops mixing from ICOT-RF (icot_rf.py --config nomix), and is fused with the same
in-fold phys-GBM. The single-member rows use each saved member of ICOT-RF on its own.
LOCO, 56 classes, per-class MAE averaged over seeds 4-6, paired Wilcoxon on per-class MAE;
Holm correction over the primary comparisons (ICOT-ens vs. phys-GBM + {A0, A8, D_mlp}).

Inputs : results/icot_rf/{full,nomix,<backbone>_mix}_cal_s{4,5,6}, results/phys_models/v21_cal_s1
Outputs: results/swap_table.csv, results/swap_per_class.csv
Usage  : python swap_table.py [--seeds 4,5,6]
"""
import paths
import argparse, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from icot_rf import SKIP

RES = str(paths.RESULTS)
PRIMARY = ['A0', 'A8', 'D_mlp']


def load(run, key='pred'):
    out = {}
    for f in sorted(glob.glob(f'{RES}/{run}/fold_*.npz')):
        z = np.load(f, allow_pickle=True)
        c = str(z['cls'])
        if c not in SKIP:
            out[c] = (z['y'], z[key], z['member_preds'] if 'member_preds' in z else None)
    return out


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', default='4,5,6'); a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    gbm = load('phys_models/v21_cal_s1', 'pred_gbm')
    C = sorted(gbm); n = pd.Series({c: len(gbm[c][0]) for c in C})
    G = {c: gbm[c][1] for c in C}
    pc = lambda P: pd.Series({c: np.abs(P[c] - gbm[c][0]).mean() for c in C})
    nets = {'ICOT-RF': 'icot_rf/full_cal_s{s}', 'ICOT-RF no mixing': 'icot_rf/nomix_cal_s{s}',
            **{b: f'icot_rf/{b}_mix_cal_s{{s}}' for b in ['A0', 'A1', 'A8', 'D_mlp']}}
    per, missing = {}, []
    for name, pat in nets.items():
        for s in seeds:
            d = load(pat.format(s=s))
            if len(d) < len(C):
                missing.append(f'{pat.format(s=s)} ({len(d)}/{len(C)})'); continue
            P = {c: d[c][1] for c in C}
            per.setdefault(f'{name} alone', []).append(pc(P))
            per.setdefault(f'phys-GBM + {name}', []).append(pc({c: .5 * G[c] + .5 * P[c] for c in C}))
            if name == 'ICOT-RF':
                for m in range(d[C[0]][2].shape[0]):
                    M = {c: d[c][2][m] for c in C}
                    per.setdefault('ICOT-RF 1 member alone', []).append(pc(M))
                    per.setdefault('phys-GBM + ICOT-RF 1 member', []).append(pc({c: .5 * G[c] + .5 * M[c] for c in C}))
    if missing:
        print('incomplete (skipped):', *missing, sep='\n  ')
    models = {k: sum(v) / len(v) for k, v in per.items()}
    models['phys-GBM'] = pc(G)
    ens = models['phys-GBM + ICOT-RF']
    rows = []
    for k, m in models.items():
        r = {'model': k, 'per_sample': float((m * n).sum() / n.sum()), 'macro': float(m.mean()),
             'n_runs': len(per.get(k, [1]))}
        if k != 'phys-GBM':
            r['p_vs_physgbm'] = wilcoxon(m, models['phys-GBM']).pvalue
            r['better_than_physgbm'] = int((m < models['phys-GBM']).sum())
        if k != 'phys-GBM + ICOT-RF':
            r['p_vs_icot_ens'] = wilcoxon(ens, m).pvalue
            r['icot_ens_better_on'] = int((ens < m).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    prim = [f'phys-GBM + {b}' for b in PRIMARY if f'phys-GBM + {b}' in models]
    if len(prim) == len(PRIMARY):
        idx = df.model.isin(prim)
        df.loc[idx, 'p_holm_primary'] = holm(df.loc[idx, 'p_vs_icot_ens'].values)
        sub = df[idx]
        ref = df.set_index('model').loc['phys-GBM + ICOT-RF', 'per_sample']
        wins = ((sub.p_holm_primary < .05) & (sub.per_sample > ref)).all()
        loses = ((sub.p_holm_primary < .05) & (sub.per_sample < ref)).any()
        print('\nICOT-RF vs. the primary swaps (Holm, alpha 0.05):',
              'ICOT-RF significantly better than every swap' if wins else
              'a swap is significantly better than ICOT-RF' if loses else 'no significant difference for at least one swap')
    pd.set_option('display.width', 200)
    print(df.round(4).to_string(index=False))
    df.to_csv(f'{RES}/swap_table.csv', index=False)
    pd.DataFrame(models).to_csv(f'{RES}/swap_per_class.csv')


if __name__ == '__main__':
    main()
