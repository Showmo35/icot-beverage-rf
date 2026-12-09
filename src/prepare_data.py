"""Prepare the working directory from the Zenodo dataset.

Writes
  work/cache/arrays_calib1.npz   paper preprocessing (with per-class gain normalization)
  work/cache/arrays_calib0.npz   same without the per-class gain normalization
  work/capture_metadata.csv      per-capture metadata (capture, class key, session, gain, ...)
and checks class_info.py and canonical_audit.csv against the dataset metadata.

Run once after downloading the dataset:  python prepare_data.py
"""
import numpy as np
import pandas as pd

import paths
import data_utils as du
from class_info import CLASS_ID, macronutrient_targets, calibration_gain

cls = pd.read_csv(paths.DATA / 'metadata' / 'classes.csv').set_index('class_id')
cap = pd.read_csv(paths.DATA / 'metadata' / 'captures.csv')
key_of = {v: k for k, v in CLASS_ID.items()}

# 1. Class information must agree with the dataset.
aud = pd.read_csv(paths.AUDIT).set_index('class')
for key, cid in CLASS_ID.items():
    row = cls.loc[cid]
    assert np.isclose(row['gain_norm_g_calib'], calibration_gain[key]), key
    if key == 'Air':
        continue
    assert np.allclose(row[['carb_g_per_100ml', 'fat_g_per_100ml', 'protein_g_per_100ml']].astype(float),
                       macronutrient_targets[key]), key
    assert tuple(row[['L0', 'L1', 'L2', 'L3']]) == tuple(aud.loc[key, ['L0', 'L1', 'L2', 'L3']]), key
print('class_info.py and canonical_audit.csv agree with the dataset')

# 2. Per-capture metadata in the layout the scripts read.
meta = pd.DataFrame({
    'filename': cap['capture_id'].map(du.capture_name),
    'class': cap['class_id'].map(key_of),
    'file_date': cap['session_date'],
    'file_time': cap['capture_time'],
    'gain_token': cap['rx_gain_token'],
    'capture_index': cap['capture_index'],
    'outlier_removed': 1 - cap['used_in_paper'],
})
meta.to_csv(paths.META, index=False)

# 3. Preprocessed arrays.
for calib in (1, 0):
    X, names, y, fns = du.load_ofdm_data(use_calibration=bool(calib), return_filenames=True)
    np.savez_compressed(paths.CACHE / f'arrays_calib{calib}.npz', X=X.astype(np.float32),
                        names=np.asarray(names).astype(str), y=y.astype(np.float32),
                        filenames=np.asarray(fns).astype(str))
    print(f'calib={calib}: X {X.shape} -> {paths.CACHE}/arrays_calib{calib}.npz')
assert len(X) == 29210 and len(np.unique(names)) == 56   # 55 reported classes + chocolate_milk
