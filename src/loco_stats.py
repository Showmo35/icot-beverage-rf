"""LOCO statistics helpers: per-class MAE of single-ICOT-network runs, class-bootstrap CIs,
and paired Wilcoxon tests on per-class MAE.

Sources: runs/<run>/loco/<class>/predictions.csv (train_icot_loco.py),
         results/e3_calib<c>_loco_per_class.csv (baselines.py)
Usage: python loco_stats.py --icot single_network --e3 1
Output: results/e8_table.csv, results/e8_wilcoxon.csv
"""
import paths
import argparse, glob, itertools, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = str(paths.RESULTS)
RUNS = str(paths.RUNS)
SKIP = {'chocolate_milk'}   # in the training data of every model, never reported (as in the paper)
NUTR = ['carb', 'fat', 'protein']


def icot_per_class(run):
    rows = []
    for p in sorted(glob.glob(f'{RUNS}/{run}/loco/*/predictions.csv')):
        c = os.path.basename(os.path.dirname(p))
        d = pd.read_csv(p)
        e = np.stack([np.abs(d[f'pred_{t}'] - d[f'true_{t}']) for t in NUTR], 1)
        rows.append({'model': f'ICOT[{run}]', 'class': c, 'n': len(d), 'mae': e.mean(),
                     **{f'mae_{t}': e[:, j].mean() for j, t in enumerate(NUTR)}})
    return pd.DataFrame(rows)


def boot_ci(v, n, B=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), (B, len(v)))
    ps = (v[idx] * n[idx]).sum(1) / n[idx].sum(1)
    mc = v[idx].mean(1)
    return np.percentile(ps, [2.5, 97.5]), np.percentile(mc, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--icot', action='append', default=[])
    ap.add_argument('--e3', action='append', default=[])
    ap.add_argument('--v2', action='append', default=[])
    ap.add_argument('--v21', action='append', default=[])
    a = ap.parse_args()
    frames = [icot_per_class(r) for r in a.icot]
    for c in a.e3:
        f = pd.read_csv(f'{RES}/e3_calib{c}_loco_per_class.csv')
        f['model'] = f['model'] + f'[calib{c}]'
        frames.append(f)
    for r in a.v2:
        f = pd.read_csv(f'{RES}/icot_rf/{r}/per_class.csv')
        f['model'] = f'icot_rf[{r}]'
        frames.append(f)
    for r in a.v21:
        for kind in ('nn', 'gbm', 'avg'):
            p = f'{RES}/phys_models/{r}/per_class_{kind}.csv'
            if os.path.exists(p):
                f = pd.read_csv(p)
                f['model'] = f'icot_v21_{kind}[{r}]'
                frames.append(f)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df = df[~df['class'].isin(SKIP)]
    table = []
    for m, g in df.groupby('model', sort=False):
        v, n = g['mae'].to_numpy(), g['n'].to_numpy(float)
        (pl, ph), (ml, mh) = boot_ci(v, n)
        table.append({'model': m, 'n_classes': len(g),
                      'mae_per_sample': (v * n).sum() / n.sum(), 'ps_ci_lo': pl, 'ps_ci_hi': ph,
                      'mae_macro': v.mean(), 'macro_ci_lo': ml, 'macro_ci_hi': mh,
                      **{f'mae_{t}_per_sample': (g[f'mae_{t}'] * n).sum() / n.sum() for t in NUTR}})
    t = pd.DataFrame(table).sort_values('mae_per_sample')
    t.to_csv(f'{RES}/e8_table.csv', index=False)
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))
    wide = df.pivot_table(index='class', columns='model', values='mae')
    tests = []
    for m1, m2 in itertools.combinations(wide.columns, 2):
        pair = wide[[m1, m2]].dropna()
        if len(pair) >= 10:
            s, p = wilcoxon(pair[m1], pair[m2])
            tests.append({'a': m1, 'b': m2, 'n': len(pair), 'median_diff': float((pair[m1] - pair[m2]).median()), 'p': p})
    pd.DataFrame(tests).to_csv(f'{RES}/e8_wilcoxon.csv', index=False)


if __name__ == '__main__':
    main()
