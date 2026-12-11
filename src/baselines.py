"""Chemometric, physics-feature and nearest-class baselines (Table III), CPU only.

Models: ridge and PLS on log magnitudes; ridge (phys_ridge) and gradient-boosted trees
(phys_gbm) on the 33 physics features; gradient-boosted trees on 50 principal components
(gbm_pca); nearest-class lookup (nearest1, nearest3); classify-then-lookup (block ID).
Hyper-parameters are chosen by inner GroupKFold over training classes only, so no baseline
ever sees the held-out class. In Table III, phys-GBM is the fixed-settings regressor of
phys_models.py; the cross-validated phys_gbm here is reported in the text.

Usage: python baselines.py --calib 1 [--split published|idblock|t3|t4]
  (published, the default = LOCO + random-split ID)
Output: results/e3_calib1_{loco,id}_per_class.csv, results/e3_calib1_summary.json, and for
  the other splits results/e3_calib1_<split>_per_class.csv, results/e3_calib1_<split>_summary.json
"""
import paths
import argparse, json, os, time
import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE = str(paths.CACHE)
RES = str(paths.RESULTS)
SKIP = set()   # all 56 classes reported
NUTR = ['carb', 'fat', 'protein']


# ---------------------------------------------------------------- features
def raw_feats(X):
    return np.log10(np.clip(X, 1e-6, None)).reshape(len(X), -1)


def physics_feats(X):
    """Per channel: mean insertion loss (dB), linear spectral slope, ripple variance."""
    db = 20 * np.log10(np.clip(X, 1e-6, None))           # (N, 11, 64)
    active = np.r_[6:32, 33:59]                           # 52 active bins after fftshift (DC=32)
    d = db[:, :, active]
    f = np.arange(d.shape[2], dtype=float); f -= f.mean()
    mean = d.mean(axis=2)
    slope = (d * f).sum(axis=2) / (f ** 2).sum()
    resid = d - mean[..., None] - slope[..., None] * f
    ripple = resid.var(axis=2)
    return np.concatenate([mean, slope, ripple], axis=1)  # (N, 33)


# ---------------------------------------------------------------- models
def fit_predict(name, Ftr, ytr, gtr, Fte):
    """Return predictions (n_te, 3). Inner CV over training classes picks hyper-parameters."""
    if name in ('ridge', 'phys_ridge'):
        grid = [1e-2, 1e-1, 1, 10, 100, 1000]
        mk = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))
    elif name == 'pls':
        grid = [2, 5, 10, 20, 40]
        mk = lambda k: make_pipeline(StandardScaler(), PLSRegression(n_components=k, scale=False))
    elif name in ('gbm_pca', 'phys_gbm'):
        grid = [None]
        def mk(_):
            class M:
                def fit(s, F, y):
                    s.pre = make_pipeline(StandardScaler(), PCA(50, random_state=0)) if name == 'gbm_pca' else StandardScaler()
                    Z = s.pre.fit_transform(F)
                    s.ms = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Z, y[:, j]) for j in range(3)]
                    return s
                def predict(s, F):
                    Z = s.pre.transform(F)
                    return np.stack([m.predict(Z) for m in s.ms], 1)
            return M()
    else:
        raise ValueError(name)
    if len(grid) > 1:
        gkf = GroupKFold(n_splits=5)
        scores = []
        for h in grid:
            err = []
            for a, b in gkf.split(Ftr, ytr, gtr):
                p = mk(h).fit(Ftr[a], ytr[a]).predict(Ftr[b])
                err.append(np.abs(p - ytr[b]).mean())
            scores.append(np.mean(err))
        best = grid[int(np.argmin(scores))]
    else:
        best = grid[0]
    return np.asarray(mk(best).fit(Ftr, ytr).predict(Fte)).reshape(len(Fte), 3), best


def nearest_class(Ftr, ytr, gtr, Fte, k=1):
    sc = StandardScaler().fit(Ftr)
    A, B = sc.transform(Ftr), sc.transform(Fte)
    cls = np.unique(gtr)
    cent = np.stack([A[gtr == c].mean(0) for c in cls])
    lab = np.stack([ytr[gtr == c][0] for c in cls])
    d = cdist(B, cent)                                          # (n_te, n_cls)
    if k == 1:
        return lab[d.argmin(1)]
    idx = np.argsort(d, 1)[:, :k]
    w = 1.0 / (np.take_along_axis(d, idx, 1) + 1e-9)
    return (lab[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


# ---------------------------------------------------------------- metrics
def summarize(per_class_rows):
    rows = [r for r in per_class_rows if r['class'] not in SKIP]
    n = np.array([r['n'] for r in rows], float)
    out = {}
    for key in ['mae'] + [f'mae_{t}' for t in NUTR]:
        v = np.array([r[key] for r in rows])
        out[f'{key}_per_sample'] = float((v * n).sum() / n.sum())
        out[f'{key}_macro'] = float(v.mean())
    out['n_classes'] = len(rows)
    out['n_samples'] = int(n.sum())
    return out


def class_rows(names, y, p, model):
    rows = []
    for c in np.unique(names):
        m = names == c
        e = np.abs(p[m] - y[m])
        rows.append({'model': model, 'class': c, 'n': int(m.sum()), 'mae': float(e.mean()),
                     **{f'mae_{t}': float(e[:, j].mean()) for j, t in enumerate(NUTR)}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', type=int, default=1)
    ap.add_argument('--norm', default='none', choices=['none', 'cmr'])
    ap.add_argument('--models', default='nearest1,nearest3,ridge,pls,phys_ridge,phys_gbm,gbm_pca,lookup_id')
    ap.add_argument('--split', default='published', choices=['published', 'idblock', 't3', 't4'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    d = np.load(f'{CACHE}/arrays_calib{a.calib}.npz')
    X, names, y = d['X'], d['names'], d['y'].astype(float)
    tag = f'calib{a.calib}' + ('' if a.norm == 'none' else f'_{a.norm}')
    if a.norm == 'cmr':
        active = np.r_[6:32, 33:59]
        gm = np.exp(np.log(np.clip(X[:, :, active], 1e-6, None)).mean(axis=(1, 2)))
        X = X / gm[:, None, None]
    feats = {'raw': raw_feats(X), 'phys': physics_feats(X)}
    models = a.models.split(',')
    classes = np.unique(names)
    if a.split != 'published':
        return run_split(a.split, models, X, names, y, feats, d['filenames'].astype(str), tag)
    summary, loco_rows, id_rows, loco_preds = {}, [], [], {}

    for model in [m for m in models if m != 'lookup_id']:
        t0 = time.time()
        F = feats['phys'] if model.startswith('phys') else feats['raw']
        def one(c):
            te = names == c; tr = ~te
            if model.startswith('nearest'):
                return c, nearest_class(F[tr], y[tr], names[tr], F[te], k=int(model[-1])), None
            p, h = fit_predict(model, F[tr], y[tr], names[tr], F[te])
            return c, p, h
        P = np.zeros_like(y); hp = {}
        for c, p, h in Parallel(n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))(delayed(one)(c) for c in classes):
            P[names == c] = p
            if h is not None: hp[c] = h
        rows = class_rows(names, y, P, model)
        loco_rows += rows; loco_preds[model] = P.copy()
        summary[f'loco_{model}'] = summarize(rows) | {'seconds': round(time.time() - t0, 1),
                                                       'hparams': {k: str(v) for k, v in hp.items()} if hp else None}
        s = summary[f'loco_{model}']
        print(f"[{tag}] LOCO {model:10s} MAE per-sample {s['mae_per_sample']:.3f}  macro {s['mae_macro']:.3f}  "
              f"carb {s['mae_carb_per_sample']:.3f} ({s['seconds']} s)", flush=True)

    # ID split (as in the paper: random 80/20, random_state=42)
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42)
    for model in models:
        if model == 'lookup_id':
            # classify-then-lookup: predict the class, output that class's label
            clf = make_pipeline(StandardScaler(), PCA(50, random_state=0), LogisticRegression(max_iter=2000))
            clf.fit(feats['raw'][tr], names[tr])
            pc = clf.predict(feats['raw'][te])
            lab = {c: y[names == c][0] for c in classes}
            P = np.stack([lab[c] for c in pc])
            acc = float((pc == names[te]).mean())
        elif model.startswith('nearest'):
            P = nearest_class(feats['raw'][tr], y[tr], names[tr], feats['raw'][te], k=int(model[-1])); acc = None
        else:
            F = feats['phys'] if model.startswith('phys') else feats['raw']
            P, _ = fit_predict(model, F[tr], y[tr], names[tr], F[te]); acc = None
        rows = class_rows(names[te], y[te], P, model)
        id_rows += rows
        summary[f'id_{model}'] = summarize(rows) | ({'class_acc': acc} if acc is not None else {})
        s = summary[f'id_{model}']
        print(f"[{tag}] ID   {model:10s} MAE per-sample {s['mae_per_sample']:.3f}  macro {s['mae_macro']:.3f}"
              + (f"  class acc {acc:.4f}" if acc is not None else ''), flush=True)

    import csv
    for split, rows in (('loco', loco_rows), ('id', id_rows)):
        with open(f'{RES}/e3_{tag}_{split}_per_class.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summary, open(f'{RES}/e3_{tag}_summary.json', 'w'), indent=1)
    np.savez(f'{RES}/e3_{tag}_loco_preds.npz', **loco_preds)   # per-capture LOCO predictions (baseline_refs.py)


def run_split(split, models, X, names, y, feats, filenames, tag):
    import csv
    import splits as S
    folds = S.folds(split, names, filenames)
    if split != 'idblock':
        models = [m for m in models if m != 'lookup_id']
    all_rows, summary = [], {}
    for model in models:
        t0 = time.time()
        F = feats['phys'] if model.startswith('phys') else feats['raw']
        def one(fold):
            ftag, te, _ = fold
            tr = ~te
            if model == 'lookup_id':
                clf = make_pipeline(StandardScaler(), PCA(50, random_state=0), LogisticRegression(max_iter=2000))
                clf.fit(feats['raw'][tr], names[tr])
                lab = {c: y[names == c][0] for c in np.unique(names)}
                return ftag, te, np.stack([lab[c] for c in clf.predict(feats['raw'][te])])
            if model.startswith('nearest'):
                return ftag, te, nearest_class(F[tr], y[tr], names[tr], F[te], k=int(model[-1]))
            return ftag, te, fit_predict(model, F[tr], y[tr], names[tr], F[te])[0]
        rows = []
        for ftag, te, p in Parallel(n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))(delayed(one)(f) for f in folds):
            rows += [r | {'fold': ftag} for r in class_rows(names[te], y[te], p, model)]
        all_rows += rows
        summary[model] = summarize(rows) | {'seconds': round(time.time() - t0, 1)}
        s = summary[model]
        print(f"[{tag}] {split} {model:10s} MAE per-sample {s['mae_per_sample']:.3f}  macro {s['mae_macro']:.3f}  "
              f"carb {s['mae_carb_per_sample']:.3f} ({s['seconds']} s)", flush=True)
    with open(f'{RES}/e3_{tag}_{split}_per_class.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    json.dump(summary, open(f'{RES}/e3_{tag}_{split}_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
