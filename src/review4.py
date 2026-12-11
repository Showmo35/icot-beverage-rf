"""Review round 4 (2026-12-10), existing data only, CPU only.

B   T5 column of Table III: every baseline under leave-one-session-out (19 sessions), with the
    same features and inner model selection as baselines.py (grouped by training class), plus
    the training-mean reference. Output: results/review4/loso_base/fold_XX_<date>.npz
M   phys-GBM trained with mixing (the review3.py G recipe: training captures plus as many dB
    blends, lam ~ Beta(0.4, 0.4), labels blended alike, physics features recomputed) on the
    other splits: T5 (19 sessions), block ID, T3, T4. Mixing draws = seeds 4-6.
    Output: results/review4/gbmmix/<split>_<fold>.npz

Index: 0-18 B (session), 19-50 M (19 LOSO, 1 block ID, 2 T3, 10 T4).
Usage: python review4.py --index i ; python review4.py --summarize
"""
import paths  # noqa: F401  (data paths)
import argparse, glob, os, time
import numpy as np, pandas as pd
from icot_rf import HERE, CACHE

OUT = os.path.join(HERE, 'results', 'review4')
SEEDS = (4, 5, 6)
BASE = ['nearest1', 'nearest3', 'ridge', 'pls', 'phys_ridge', 'gbm_pca', 'phys_gbm_e3']


def session_of(fns):
    from review3 import sessions
    return sessions(fns)


def split_folds(split, names, fns):
    import splits as S
    if split == 'loso':
        ses = session_of(fns)
        return [(f'{k:02d}_{d}', ses == d) for k, d in enumerate(sorted(np.unique(ses)))]
    return [(f, te) for f, te, _ in S.folds(split, names, fns)]


def tasks():
    return ([('B', 'loso', k) for k in range(19)] + [('M', 'loso', k) for k in range(19)]
            + [('M', 'idblock', 0)] + [('M', 't3', k) for k in range(2)] + [('M', 't4', k) for k in range(10)])


def run(index):
    log = lambda s: print(s, flush=True)
    mode, split, k = tasks()[index]
    d = np.load(f'{CACHE}/arrays_calib1.npz')
    fns = d['filenames'].astype(str)
    t0 = time.time()
    if mode == 'B':
        import baselines as E3
        X, names, y = d['X'], d['names'].astype(str), d['y'].astype(float)
        ftag, te = split_folds('loso', names, fns)[k]; tr = ~te
        path = f'{OUT}/loso_base/fold_{ftag}.npz'
        if os.path.exists(path): return log(f'skip {path}')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        feats = {'raw': E3.raw_feats(X), 'phys': E3.physics_feats(X)}
        res = {'const_mean': np.tile(y[tr].mean(0), (te.sum(), 1))}
        for m in BASE:
            F = feats['phys'] if m.startswith('phys') else feats['raw']
            if m.startswith('nearest'):
                res[m] = E3.nearest_class(F[tr], y[tr], names[tr], F[te], k=int(m[-1]))
            else:
                res[m] = E3.fit_predict(m.replace('_e3', ''), F[tr], y[tr], names[tr], F[te])[0]
            log(f'[B {ftag}] {m:12s} {np.abs(res[m] - y[te]).mean():.3f} ({time.time() - t0:.0f} s)')
        np.savez(path, names=names[te], y=y[te], **res)
        return
    # mode M: phys-GBM with mixing, same features as ICOT-ens's phys-GBM
    import icot_rf as V2, phys_models as V21
    X, names, y, _ = V2.load('cal')
    ftag, te = split_folds(split, names, fns)[k]; tr = ~te
    path = f'{OUT}/gbmmix/{split}_{ftag}.npz'
    if os.path.exists(path): return log(f'skip {path}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    P = V21.phys(X)
    res = {'pred_gbm': V21.gbm_fold(P[tr], y[tr], P[te])}
    Xtr, ytr = X[tr], y[tr]
    for s in SEEDS:
        r = np.random.default_rng(19000 + 100 * index + s)
        perm = r.permutation(len(Xtr)); lam = r.beta(0.4, 0.4, (len(Xtr), 1)).astype(np.float32)
        Xm = lam[:, :, None] * Xtr + (1 - lam[:, :, None]) * Xtr[perm]
        ym = lam * ytr + (1 - lam) * ytr[perm]
        res[f'pred_gbmmix_s{s}'] = V21.gbm_fold(np.concatenate([P[tr], V21.phys(Xm)]), np.concatenate([ytr, ym]), P[te])
    np.savez(path, names=names[te], y=y[te], **res)
    e = lambda q: np.abs(q - y[te]).mean()
    log(f'[M {split} {ftag}] gbm {e(res["pred_gbm"]):.3f} gbmmix '
        + ' '.join(f'{e(res[f"pred_gbmmix_s{s}"]):.3f}' for s in SEEDS) + f' ({time.time() - t0:.0f} s)')


def summarize():
    from scipy.stats import wilcoxon
    rows = {}
    # T5 baselines (per-sample MAE over all held-out captures; each capture held out once)
    fs = sorted(glob.glob(f'{OUT}/loso_base/fold_*.npz'))
    if fs:
        Z = [np.load(f, allow_pickle=True) for f in fs]
        y = np.concatenate([z['y'] for z in Z])
        for m in ['const_mean'] + BASE:
            p = np.concatenate([z[m] for z in Z]); rows[('T5', m)] = np.abs(p - y).mean()
        print(f'T5 baselines ({len(fs)} sessions, {len(y)} captures)')
    # phys-GBM with mixing on the other splits
    for split in ('loso', 'idblock', 't3', 't4'):
        fs = sorted(glob.glob(f'{OUT}/gbmmix/{split}_*.npz'))
        if not fs: continue
        Z = [np.load(f, allow_pickle=True) for f in fs]
        y = np.concatenate([z['y'] for z in Z])
        rows[(split, 'phys_gbm_refit')] = np.abs(np.concatenate([z['pred_gbm'] for z in Z]) - y).mean()
        rows[(split, 'gbmmix')] = np.mean([np.abs(np.concatenate([z[f'pred_gbmmix_s{s}'] for z in Z]) - y).mean() for s in SEEDS])
        print(f'gbmmix {split}: {len(fs)} folds')
    if rows:
        s = pd.Series(rows, dtype=float); s.index = pd.MultiIndex.from_tuples(s.index, names=['split', 'model'])
        s.to_csv(f'{HERE}/results/review4_splits.csv'); print(s.round(3).to_string())
    # Table III LOCO row for phys-GBM + mixing (review3.py G output; same statistics as table_main.py)
    fs = sorted(glob.glob(f'{HERE}/results/review3/gbmmix/fold_*.npz'))
    if len(fs) == 56:
        g3 = pd.read_csv(f'{HERE}/results/review3_gbmmix.csv').set_index('class')
        pcn = {}
        for f in fs:
            z = np.load(f, allow_pickle=True); c = str(z['cls'])
            pcn[c] = np.mean([np.abs(z[f'pred_gbmmix_s{s}'] - z['y']).mean(0) for s in SEEDS], 0)
        d = pd.DataFrame(pcn, index=['carb', 'fat', 'protein']).T.loc[g3.index]
        n = g3.n.values.astype(float); m = d.mean(1).values
        B = np.random.default_rng(0).integers(0, len(m), (10000, len(m)))
        boot = (m[B] * n[B]).sum(1) / n[B].sum(1)
        ens = g3.ens.values
        print('LOCO phys-GBM + mixing: MAE %.3f [%.3f, %.3f] macro %.3f carb %.3f fat %.3f prot %.3f  p(ens) %.3f ens lower on %d/56'
              % ((m * n).sum() / n.sum(), *np.percentile(boot, [2.5, 97.5]), m.mean(),
                 *[(d[t] * n).sum() / n.sum() for t in d.columns], wilcoxon(ens, m).pvalue, (ens < m).sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int); ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    summarize() if a.summarize else run(a.index)
