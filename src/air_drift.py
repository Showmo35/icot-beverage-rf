"""Air-reference drift (Sec. VII): variation of the 1,185 empty-container captures.

Raw |H| in dB on the 52 active bins (11 x 52), grouped by session and receive-gain setting.
Per group: within-group s.d. per bin (median and 90th percentile) and mean level. Per pair
of groups: mean level offset, shape s.d. (s.d. of the offset-removed difference of the mean
spectra) and largest absolute difference. Same gain on different days gives the 0.44 dB
level / 0.45 dB shape drift used by drift_injection.py.

Usage: python air_drift.py        Output: results/air_drift.json
"""
import itertools
import json

import numpy as np
import pandas as pd

import paths

z = np.load(paths.DATA / 'data' / 'captures.npz')
meta = pd.read_csv(paths.DATA / 'metadata' / 'captures.csv').set_index('capture_id').loc[z['capture_id']]
air = (meta['is_air_reference'] == 1).to_numpy()
H = z['H'][air]
m = meta[air].reset_index()
ok = ~np.isnan(H).any(axis=0)                      # the 52 active bins of every channel
dB = 20 * np.log10(np.abs(H))[:, ok]

groups = {}
for key, g in m.groupby(['session_date', 'rx_gain_token'], sort=True):
    groups[str(key)] = dB[g.index.to_numpy()]
out = {'groups': {}, 'pairs': {}}
for k, v in groups.items():
    s = v.std(axis=0)
    out['groups'][k] = {'n': len(v), 'within_sd_db_median': float(np.median(s)),
                        'within_sd_db_p90': float(np.percentile(s, 90)), 'mean_level_db': float(v.mean())}
for a, b in itertools.combinations(groups, 2):
    d = groups[a].mean(0) - groups[b].mean(0)
    out['pairs'][f'{a} vs {b}'] = {'mean_offset_db': float(d.mean()), 'shape_sd_db': float((d - d.mean()).std()),
                                   'max_abs_db': float(np.abs(d).max())}
json.dump(out, open(paths.RESULTS / 'air_drift.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
