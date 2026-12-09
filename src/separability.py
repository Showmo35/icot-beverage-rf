"""Class separability (Sec. VII): composition signal against within-class variation.

dB magnitudes on the 52 active bins (paper preprocessing). For every class pair: RMS
difference of the class-mean spectra (dB over 11 x 52 bins) and d' = RMS mean difference /
pooled within-class RMS s.d. Reports the hardest pairs, adjacent sucrose steps in water,
adjacent milk fat regimes and adjacent sucrose steps in milk.
Output: results/separability.csv (all pairs), results/separability_summary.json
"""
import itertools
import json

import numpy as np
import pandas as pd

import paths

R = paths.RESULTS
d = np.load(paths.CACHE / 'arrays_calib1.npz')
ACTIVE = np.r_[6:32, 33:59]
X = 20 * np.log10(np.clip(d['X'][:, :, ACTIVE], 1e-6, None)).reshape(len(d['X']), -1)
names = d['names'].astype(str)
C = sorted(c for c in np.unique(names) if c != 'chocolate_milk')   # 55 reported classes
mu = {c: X[names == c].mean(0) for c in C}
sd = {c: np.sqrt(X[names == c].var(0).mean()) for c in C}     # RMS within-class s.d. (dB)
rows = []
for a, b in itertools.combinations(C, 2):
    dm = np.sqrt(((mu[a] - mu[b]) ** 2).mean())
    pooled = np.sqrt((sd[a] ** 2 + sd[b] ** 2) / 2)
    rows.append({'a': a, 'b': b, 'rms_mean_diff_db': dm, 'pooled_sd_db': pooled, 'dprime': dm / pooled})
P = pd.DataFrame(rows).sort_values('dprime')
P.to_csv(R / 'separability.csv', index=False)


def pair(a, b):
    r = P[((P.a == a) & (P.b == b)) | ((P.a == b) & (P.b == a))].iloc[0]
    return {'pair': f'{a} vs {b}', 'rms_mean_diff_db': round(r.rms_mean_diff_db, 3), 'dprime': round(r.dprime, 2)}


sugar = ['Sugar_0.5Cup', 'Sugar_1Cup', 'Sugar_1.5Cup', 'Sugar_2Cup', 'Sugar_2.5Cup', 'Sugar_3Cup']
summ = {'n_pairs': len(P), 'median_within_class_sd_db': float(np.median(list(sd.values()))),
        'median_pair_rms_diff_db': float(P.rms_mean_diff_db.median()),
        'pairs_dprime_below_1': int((P.dprime < 1).sum()),
        'hardest_10': P.head(10).round(3).to_dict('records'),
        'adjacent_sucrose_in_water': [pair(a, b) for a, b in zip(sugar, sugar[1:])],
        'adjacent_milk_fat': [pair(f'milk_{i}{s}', f'milk_{i + 1}{s}')
                              for s in ['', '_Sugar_1Cup', '_Sugar_2Cup', '_Sugar_3Cup'] for i in (1, 2)],
        'adjacent_sucrose_in_milk': [pair(f'milk_{i}{a}', f'milk_{i}{b}') for i in (1, 2, 3)
                                     for a, b in [('', '_Sugar_1Cup'), ('_Sugar_1Cup', '_Sugar_2Cup'),
                                                  ('_Sugar_2Cup', '_Sugar_3Cup')]]}
json.dump(summ, open(R / 'separability_summary.json', 'w'), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
