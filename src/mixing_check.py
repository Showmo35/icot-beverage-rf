"""Table I and Table S-II: does linear mixing in dB hold for the real mixtures in the dataset?

The logarithmic (Lichtenecker) mixing rule is linear in log-permittivity, and the dB response
only to first order. For triples (a, b, m) where class m is physically a volume mixture
lam*a + (1-lam)*b (lam from the nutrient labels, which mix linearly by volume), the class-mean
dB spectrum of m (11 channels x 52 active bins, calibrated) is compared with lam*A + (1-lam)*B
(linear in dB, the mixing augmentation of icot_rf.py) and with 20 log10(lam*|A| + (1-lam)*|B|)
(linear in magnitude). Residuals are RMS over bins, also relative to RMS(A - B), the size of the
blend.

Table I reports group medians of these 18 mixtures; Win = dB blend nearer to the measured
mixture than either end-member.

Usage : python mixing_check.py              (or --groups: Table I from a saved mixing_check.csv)
Output: results/mixing_check.csv (Table S-II), results/mixing_check_groups.csv (Table I)
"""
import sys
import paths
import numpy as np, pandas as pd
from icot_rf import load

T = [('Coffee_8sp_Milk_400', 'milk_1', 'Coffee_8sp', .23 / 1.04), ('Coffee_8sp_Milk_800', 'milk_1', 'Coffee_8sp', .46 / 1.04),
     ('Tea_6Bags_Milk_400', 'milk_1', 'Tea_6Bags', .23 / 1.04), ('milk_2', 'milk_1', 'milk_3', .5),
     ('Water_Salt_1ts', 'Water_Salt_2ts', 'Water', .5),
     ('Coffee_8sp_Milk_800_Sugar_1Cup', 'Coffee_8sp_Milk_800_Sugar_2Cup', 'Coffee_8sp_Milk_800', .5),
     ('almond_milk_Sugar_1Cup', 'almond_milk_Sugar_2Cup', 'almond_milk', .5)]
T += [(f'Sugar_{k}Cup', 'Sugar_3Cup', 'Water', float(k) / 3) for k in ('0.5', '1', '1.5', '2', '2.5')]
T += [(f'milk_{f}_Sugar_{k}Cup', f'milk_{f}_Sugar_3Cup', f'milk_{f}', k / 3) for f in (1, 2, 3) for k in (1, 2)]


def group(m):
    if 'Milk' in m and 'Sugar' not in m: return 'Milk into coffee or tea'
    if m == 'milk_2': return 'Milk fat (1% + whole)'
    if m.startswith('Water_Salt'): return 'NaCl in water'
    if m.startswith('Sugar_'): return 'Sucrose in water'
    if m.startswith('milk_'): return 'Sucrose in milk'
    return 'Sucrose in coffee, almond'


def group_table(d):
    """Table I: per group, median end-member difference and residuals (dB), and wins."""
    d = d.assign(group=d.mixture.map(group), win=d.resid_lin_db < d.resid_nearest_end)
    cols = ['blend_db', 'resid_lin_db', 'resid_lin_mag', 'resid_nearest_end']
    order = ['Milk into coffee or tea', 'Milk fat (1% + whole)', 'NaCl in water', 'Sucrose in water',
             'Sucrose in milk', 'Sucrose in coffee, almond']
    g = d.groupby('group').agg(n=('mixture', 'size'), **{k: (k, 'median') for k in cols}, win=('win', 'sum')).loc[order]
    g.loc['All (relative to A-B)'] = [len(d), 1.0] + [d[k + '_rel'].median() for k in cols[1:]] + [d.win.sum()]
    g[['n', 'win']] = g[['n', 'win']].astype(int)
    g.to_csv(paths.RESULTS / 'mixing_check_groups.csv')
    print(g.round(2).to_string())


def main():
    if '--groups' in sys.argv:
        return group_table(pd.read_csv(paths.RESULTS / 'mixing_check.csv'))
    X, names, y, C = load('cal')
    mean = {c: X[names == c].mean(0) for c in np.unique(names)}
    within = np.sqrt(np.mean([((X[names == c] - mean[c]) ** 2).mean() for c in mean]))
    rms = lambda d: float(np.sqrt((d ** 2).mean()))
    rows = []
    for m, a, b, lam in T:
        A, B, M = mean[a], mean[b], mean[m]
        lin_db = lam * A + (1 - lam) * B
        lin_mag = 20 * np.log10(lam * 10 ** (A / 20) + (1 - lam) * 10 ** (B / 20))
        rows.append({'mixture': m, 'a': a, 'b': b, 'lam_a': round(lam, 3), 'blend_db': rms(A - B),
                     'resid_lin_db': rms(M - lin_db), 'resid_lin_mag': rms(M - lin_mag),
                     'resid_nearest_end': min(rms(M - A), rms(M - B))})
    d = pd.DataFrame(rows)
    for k in ('resid_lin_db', 'resid_lin_mag', 'resid_nearest_end'):
        d[k + '_rel'] = d[k] / d['blend_db']
    d.to_csv(paths.RESULTS / 'mixing_check.csv', index=False)
    pd.set_option('display.width', 220); print(d.round(3).to_string(index=False))
    print(f'within-class capture RMS around class mean: {within:.3f} dB')
    print('median relative residual: lin-dB %.2f, lin-mag %.2f, nearest endpoint %.2f' %
          tuple(d[k + '_rel'].median() for k in ('resid_lin_db', 'resid_lin_mag', 'resid_nearest_end')))
    group_table(d)


if __name__ == '__main__':
    main()
