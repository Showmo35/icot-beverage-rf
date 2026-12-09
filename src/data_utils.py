"""Loading of the OFDM captures with the paper's preprocessing.

load_ofdm_data() reads the Zenodo dataset (paths.DATA) and returns the 29,210 beverage
captures the paper's models were trained on, in the order in which the original
capture-file loader read them (paper_load_order.txt), so every seeded split reproduces the
paper exactly. They are the 28,420 captures of the 55 reported classes and 790 of
chocolate_milk, which is training data only: every script drops it from reported numbers
(SKIP in icot_rf.py and the other evaluation scripts).

Preprocessing (unchanged from the paper):
  1. |H| of the raw complex channel estimate (11 channels x 64 bins);
  2. with use_calibration, the per-class gain normalization |H| * exp(-K (g_calib - G_REF));
  3. fftshift of each channel's 64 bins;
  4. NaN (null bins) set to 0, then division by the mean of the 1,185 air captures.
"""
import numpy as np
import pandas as pd

import paths
from class_info import (macronutrient_targets, calibration_gain, category_mapping,  # noqa: F401
                        formal_mapping, gain_mapping, CLASS_ID)

G_REF = 10   # reference gain
K = 0.24     # gain coefficient of the exponential gain model

_audit = pd.read_csv(paths.AUDIT)
CANONICAL_MAPPING = dict(zip(_audit['class'], _audit['canonical']))


def canonical_label(name: str) -> str:
    """Canonical tuple string 'L0_L1_L2_L3' of a class (e.g. 'water_dairy_milk1_sugar')."""
    return CANONICAL_MAPPING[name]


def capture_name(capture_id):
    """String id used wherever the code refers to an individual capture."""
    return f'c{int(capture_id):05d}'


def _paper_captures():
    """Raw complex H, class keys and capture ids of the paper set (beverages + air),
    in the original loader order."""
    z = np.load(paths.DATA / 'data' / 'captures.npz')
    meta = pd.read_csv(paths.DATA / 'metadata' / 'captures.csv').set_index('capture_id')
    order = np.loadtxt(paths.SRC / 'paper_load_order.txt', dtype=np.int64, comments='#')
    assert meta.loc[order, 'used_in_paper'].eq(1).all()
    pos = pd.Series(np.arange(len(z['capture_id'])), index=z['capture_id'])
    key_of = {v: k for k, v in CLASS_ID.items()}
    names = meta.loc[order, 'class_id'].map(key_of).to_numpy()
    return z['H'][pos.loc[order].to_numpy()], names, order


def load_ofdm_data(data_folder=None, use_calibration=False, return_filenames=False):
    """Air-normalized OFDM magnitudes of the paper's beverage captures.

    Returns X (N, 11, 64), class keys (N,), nutrients [carb, fat, protein] in g/100 ml (N, 3),
    and with return_filenames also the capture names (N,).  data_folder is ignored (kept for
    the original call signature).
    """
    H, names, ids = _paper_captures()
    if use_calibration:
        g = np.array([calibration_gain[c] for c in names], dtype=float)
        A = np.abs(H * np.exp(-K * (g - G_REF))[:, None, None])
    else:
        A = np.abs(H)
    A = np.fft.fftshift(A, axes=2)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)

    air = names == 'Air'
    ref = np.nan_to_num(np.nanmean(A[air], axis=0), nan=1.0)
    ref = np.where(np.abs(ref) < 1e-10, 1e-10, ref)
    X = np.nan_to_num(A / ref, nan=0.0, posinf=0.0, neginf=0.0)

    keep = ~air
    X, names, ids = X[keep], names[keep], ids[keep]
    y = np.array([macronutrient_targets[c] for c in names], dtype=float)
    print(f'[data] {len(X)} captures, {len(np.unique(names))} classes, '
          f'calibration={"on" if use_calibration else "off"}')
    if return_filenames:
        return X, names, y, np.array([capture_name(i) for i in ids])
    return X, names, y
