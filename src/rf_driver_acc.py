"""Driver inference of ICOT-RF under LOCO (Sec. VI-C; Tup. column of Table S-I), no retraining.

Per fold and seed (4-6), the three saved members of results/icot_rf/full_cal_s<seed> predict the
L1-L3 distributions on the held-out class; the member-mean distribution is scored against the
class's true tuple, per level and for the whole tuple (all three levels correct).

Usage : python rf_driver_acc.py [--shard i --nshards n]     (folds i, i+n, ...)
        python rf_driver_acc.py --summarize                 (needs rf_interventions_nested.py --summarize)
Output: results/rf_driver_acc/fold_<k>_<class>.npz, results/rf_driver_acc.csv
"""
import paths
import argparse, glob, os
import numpy as np, pandas as pd
import icot_rf as V2
from icot_rf import LEVELS, HERE

OUT = os.path.join(HERE, 'results', 'rf_driver_acc')
SEEDS = (4, 5, 6)


def run_fold(k, X, names, C):
    import tensorflow as tf
    c = np.unique(names)[k]; path = f'{OUT}/fold_{k:02d}_{c}.npz'
    if os.path.exists(path):
        return print('skip', c, flush=True)
    te = names == c; n_lv = [C[L].shape[1] for L in LEVELS]; res = {}
    for s in SEEDS:
        z = np.load(f'{HERE}/results/icot_rf/full_cal_s{s}/fold_{k:02d}_{c}.npz')
        Z = ((X[te] - z['mu']) / z['sd']).astype(np.float32); ps = []
        for m in range(3):
            model = V2.build(n_lv, True); model(Z[:1])
            model.load_weights(f'{V2.MODEL_ROOT}/full_cal_s{s}/fold_{k:02d}_{c}_m{m}.weights.h5')
            f = tf.keras.Model(model.input, [model.get_layer(f'{L}_pred').output for L in LEVELS])
            ps.append(f.predict(Z, batch_size=2048, verbose=0)); tf.keras.backend.clear_session()
        for i, L in enumerate(LEVELS):
            res[f'{L}_s{s}'] = np.mean([p[i] for p in ps], 0)
    np.savez(path, cls=c, **{f'true_{L}': C[L][te][0] for L in LEVELS}, **res)
    print('done', c, flush=True)


def summarize():
    from scipy.stats import spearmanr
    rows = []
    for f in sorted(glob.glob(f'{OUT}/fold_*.npz')):
        z = np.load(f, allow_pickle=True); r = {'class': str(z['cls'])}
        for s in SEEDS:
            ok = [z[f'{L}_s{s}'].argmax(1) == z[f'true_{L}'].argmax() for L in LEVELS]
            for L, o in zip(LEVELS, ok):
                r[f'{L}_s{s}'] = o.mean()
            r[f'tuple_s{s}'] = np.logical_and.reduce(ok).mean()
        for L in list(LEVELS) + ['tuple']:
            r[L] = np.mean([r[f'{L}_s{s}'] for s in SEEDS])
        rows.append(r)
    d = pd.DataFrame(rows).set_index('class')
    iv = pd.read_csv(f'{HERE}/results/rf_extras_interv.csv', index_col='class').loc[d.index]
    d['n'] = iv.n; d['mae'] = iv.orig; d.to_csv(f'{HERE}/results/rf_driver_acc.csv')
    w = d.n / d.n.sum()
    print(f'{len(d)} classes; per-capture accuracy:', {L: round(float((d[L] * w).sum()), 3) for L in list(LEVELS) + ['tuple']})
    uniq = pd.read_csv(paths.AUDIT, index_col='class')['tuple_shared_with_other_class'].reindex(d.index) == 0
    for lab, m in ((f'{int(uniq.sum())} classes with a tuple absent from training', uniq), ('the other classes', ~uniq)):
        print(f'  tuple accuracy, {lab}: {float((d.tuple[m] * w[m]).sum() / w[m].sum()):.3f}')
    rho, p = spearmanr(d.tuple, d.mae); print(f'Spearman tuple acc vs ICOT-RF LOCO MAE: rho {rho:.2f} p {p:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--summarize', action='store_true'); a = ap.parse_args()
    if a.summarize:
        summarize(); raise SystemExit
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    os.makedirs(OUT, exist_ok=True)
    X, names, y, C = V2.load('cal')
    for k in range(a.shard, len(np.unique(names)), a.nshards):
        run_fold(k, X, names, C)
