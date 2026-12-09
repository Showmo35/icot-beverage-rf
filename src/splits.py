"""Evaluation splits: LOCO, block ID, T3 and T4 (Sec. VI); T2 is a subset of LOCO.

Every split is a list of folds (tag, test_mask, val_mask_or_None).
  loco     56 folds, one held-out class each (55 reported; chocolate_milk is trained on
           in every fold and held out in its own, which is not reported).
  idblock  1 fold. 51 of the 55 classes were captured in one session, so a
           session-grouped split is impossible. Instead, per class, captures are
           ordered by acquisition (date, time, capture index); the last 20% are
           the test block and the 10% just before it is the validation block for
           early stopping. Neighbouring captures straddle the train/test boundary
           at one point per class only, unlike the random 80/20 ID split.
  t3       2 folds. Unseen sucrose concentration across every matrix at once:
           all 2-cup classes (interpolation) and all 3-cup classes (extrapolation).
  t4       10 folds. Unseen beverage family: every class of one L1 category.
T2 (unseen combination) needs no new training: it is the LOCO result on the
factorial cells (milk 3x4, energy 2x2, sports 2x2), listed in T2_CLASSES.
For OOD splits, val_mask is None: early stopping uses held-out TRAINING classes.
"""
import os
import numpy as np
import pandas as pd

import paths
META = paths.META

T2_CLASSES = ([f'milk_{f}' for f in (1, 2, 3)] +
              [f'milk_{f}_Sugar_{s}Cup' for f in (1, 2, 3) for s in (1, 2, 3)] +
              ['Energy', 'Energy_Sugar_1Cup', 'Energy2_Sugar_1Cup', 'Energy2_Sugar_2Cup'] +
              ['GenElectrolyte', 'GenElectrolyte_Sugar_1Cup', 'GenElectrolyte2_Sugar_1Cup', 'GenElectrolyte2_Sugar_2Cup'])
T3_FOLDS = {
    'sugar2cup_interp': ['Sugar_2Cup', 'milk_1_Sugar_2Cup', 'milk_2_Sugar_2Cup', 'milk_3_Sugar_2Cup',
                         'Energy2_Sugar_2Cup', 'GenElectrolyte2_Sugar_2Cup', 'almond_milk_Sugar_2Cup',
                         'Coffee_8sp_Milk_800_Sugar_2Cup'],
    'sugar3cup_extrap': ['Sugar_3Cup', 'milk_1_Sugar_3Cup', 'milk_2_Sugar_3Cup', 'milk_3_Sugar_3Cup'],
}
SPLIT_SIZES = {'loco': 56, 'idblock': 1, 't3': 2, 't4': 10}


def t4_folds():
    aud = pd.read_csv(paths.AUDIT)
    return {f'family_{fam}': sorted(g['class']) for fam, g in aud.groupby('L1')}


def acquisition_rank(filenames):
    """Position of each capture in acquisition order (date, time, capture index)."""
    m = pd.read_csv(META, usecols=['filename', 'file_date', 'file_time', 'capture_index']).set_index('filename')
    sub = m.loc[np.asarray(filenames)]
    key = pd.DataFrame({'d': sub['file_date'].values, 't': sub['file_time'].values,
                        'i': sub['capture_index'].values.astype(int)})
    order = key.sort_values(['d', 't', 'i'], kind='mergesort').index.to_numpy()
    rank = np.empty(len(order), int); rank[order] = np.arange(len(order))
    return rank


def folds(split, names, filenames=None):
    names = np.asarray(names)
    classes = np.unique(names)
    if split == 'loco':
        return [(f'{k:02d}_{c}', names == c, None) for k, c in enumerate(classes)]
    if split == 't3':
        return [(f'{k:02d}_{t}', np.isin(names, cl), None) for k, (t, cl) in enumerate(T3_FOLDS.items())]
    if split == 't4':
        return [(f'{k:02d}_{t}', np.isin(names, cl), None) for k, (t, cl) in enumerate(t4_folds().items())]
    if split == 'idblock':
        rank = acquisition_rank(filenames)
        te = np.zeros(len(names), bool); va = np.zeros(len(names), bool)
        for c in classes:
            idx = np.where(names == c)[0]
            idx = idx[np.argsort(rank[idx], kind='mergesort')]
            n = len(idx); n_te = int(round(0.2 * n)); n_va = int(round(0.1 * n))
            te[idx[n - n_te:]] = True
            va[idx[n - n_te - n_va:n - n_te]] = True
        return [('00_idblock', te, va)]
    raise ValueError(split)


def global_fold(i):
    """Map one array index to (split, fold index): 0-55 loco, 56 idblock, 57-58 t3, 59-68 t4."""
    for s in ('loco', 'idblock', 't3', 't4'):
        if i < SPLIT_SIZES[s]:
            return s, i
        i -= SPLIT_SIZES[s]
    raise IndexError
