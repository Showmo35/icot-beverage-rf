"""Reading saved LOCO fold predictions (results/<run>/fold_*.npz)."""
import glob

import numpy as np

import paths


def load(run, key):
    """{class: (y_true, y_pred)} for every fold file of results/<run>; key selects the
    prediction array ('pred' for ICOT-RF, 'pred_gbm' for phys-GBM)."""
    out = {}
    for f in glob.glob(f'{paths.RESULTS}/{run}/fold_*.npz'):
        d = np.load(f, allow_pickle=True)
        out[str(d['cls'])] = (d['y'], d[key])
    return out


def per_class(preds):
    """Per-class MAE and capture counts."""
    mae = {c: np.abs(p - y).mean(1).mean() for c, (y, p) in preds.items()}
    return mae, {c: len(y) for c, (y, p) in preds.items()}
