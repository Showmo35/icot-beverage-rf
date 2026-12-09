"""Capture sessions per class and per beverage group (Table I, Sec. V).

A session is one capture day. Writes results/sessions.csv (per class) and prints the
per-group summary.
"""
import pandas as pd

import paths

m = pd.read_csv(paths.META)
k = m[(m.outlier_removed == 0) & (~m['class'].isin(['Air', 'chocolate_milk']))]   # 55 reported classes

FAMILY = {}
for c in k['class'].unique():
    if c == 'Water' or c.startswith('Water_') or c.startswith('Sugar_'): f = 'Water'
    elif c in ('Cola', 'FizzyOrange', 'SodaLemonLime', 'Ginger'): f = 'Regular CSD'
    elif c in ('DietCola', 'SodaLemonLimeZero', 'GingerZero'): f = 'LNCS CSD'
    elif c.startswith('Coffee'): f = 'Coffee'
    elif c.startswith('Tea'): f = 'Tea'
    elif c.startswith('milk_'): f = 'Plain Milk'
    elif c.startswith('almond'): f = 'Plant-Based'
    elif c.startswith('Protein'): f = 'Nutritional'
    elif c.startswith('Energy'): f = 'Energy'
    elif c.startswith('GenElectrolyte'): f = 'Sports'
    else: f = 'Juices'
    FAMILY[c] = f
k = k.assign(family=k['class'].map(FAMILY))
pc = k.groupby('class').agg(family=('family', 'first'), captures=('filename', 'size'),
                            sessions=('file_date', 'nunique'),
                            dates=('file_date', lambda s: ' '.join(sorted(set(s)))),
                            gain=('gain_token', lambda s: ' '.join(sorted(set(map(str, s))))))
pc.to_csv(paths.RESULTS / 'sessions.csv')
fam = k.groupby('family').agg(classes=('class', 'nunique'), captures=('filename', 'size'),
                              days=('file_date', 'nunique'))
fam['multi_session_classes'] = pc[pc.sessions > 1].groupby('family').size().reindex(fam.index).fillna(0).astype(int)
print(fam.to_string())
print('total classes', pc.shape[0], 'captures', int(pc.captures.sum()),
      'single-session classes', int((pc.sessions == 1).sum()),
      'distinct days', k.file_date.nunique())
print(pc[pc.sessions > 1][['captures', 'sessions', 'dates']].to_string())
