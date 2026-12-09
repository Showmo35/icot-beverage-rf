"""Session-to-session shift of the same beverage (Sec. VII).

Water (5 sessions), whole milk (4) and whole milk + 2.22/4.44% sucrose (2 each): RMS
difference (dB over the 11 x 52 active bins) between per-session mean spectra, against the
within-session capture s.d. A session is one capture day.
Output: results/session_shift.json
"""
import itertools
import json

import numpy as np
import pandas as pd

import paths

d = np.load(paths.CACHE / 'arrays_calib1.npz')
ACTIVE = np.r_[6:32, 33:59]
X = 20 * np.log10(np.clip(d['X'][:, :, ACTIVE], 1e-6, None)).reshape(len(d['X']), -1)
names = d['names'].astype(str)
fn = d['filenames'].astype(str)
m = pd.read_csv(paths.META)
date = pd.Series(m.file_date.values, index=m.filename).reindex(fn).values
out = {}
for c in ['Water', 'milk_3', 'milk_3_Sugar_1Cup', 'milk_3_Sugar_2Cup']:
    sel = names == c
    ds = sorted(set(date[sel]))
    mus = {s: X[sel & (date == s)].mean(0) for s in ds}
    within = float(np.median([np.sqrt(X[sel & (date == s)].var(0).mean()) for s in ds]))
    pairs = list(itertools.combinations(ds, 2))
    out[c] = {'sessions': {s: int((sel & (date == s)).sum()) for s in ds}, 'within_session_sd_db': within,
              'rms_session_diff_db': [float(np.sqrt(((mus[a] - mus[b]) ** 2).mean())) for a, b in pairs],
              'level_diff_db': [float((mus[a] - mus[b]).mean()) for a, b in pairs],
              'shape_sd_db': [float(np.std(mus[a] - mus[b])) for a, b in pairs]}
json.dump(out, open(paths.RESULTS / 'session_shift.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
