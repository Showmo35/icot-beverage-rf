"""ICOT-ens and its components on the non-LOCO splits (Table III, other splits).

Splits (splits.py): block ID, T3 (unseen sucrose levels), T4 (unseen families). Per fold and
seed, exactly as in LOCO:
  ICOT-RF   = icot_rf.train_member, config 'full', 3 members
  ICOT-phys = phys_models.train_member, 5 members (trained in the same run, not reported)
  phys-GBM  = phys_models.gbm_fold on the training captures
--summarize computes ICOT-ens = 0.5 phys-GBM + 0.5 ICOT-RF from the saved predictions
('ens'); 'ens2' is the as-run three-model average (not reported).
Model selection: T3 and T4 early-stop each member on its own group of held-out training
classes; block ID early-stops on the pre-test acquisition block.

Usage: python icot_ens_splits.py --index I     (I = 3 * fold + seed - 1; folds: 0 block ID, 1-2 T3, 3-12 T4)
       python icot_ens_splits.py --summarize
Output: results/icot_ens_splits/<split>/fold_<tag>_s<seed>.npz, results/icot_ens_splits/summary.csv
"""
import argparse, glob, os, time
import numpy as np
import pandas as pd
import splits as S
import icot_rf as V2
import phys_models as V21
from icot_rf import load, LEVELS, SKIP, HERE, CACHE

OUT = os.path.join(HERE, 'results', 'icot_ens_splits')
FOLDS = [('idblock', 0)] + [('t3', k) for k in range(2)] + [('t4', k) for k in range(10)]


def run(index):
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    log = lambda s: print(s, flush=True)
    (split, k), seed = FOLDS[index // 3], index % 3 + 1
    X, names, y, C = load('cal')
    fns = np.load(f'{CACHE}/arrays_calib1.npz')['filenames'].astype(str)
    tag, te, va_block = S.folds(split, names, fns)[k]
    path = f'{OUT}/{split}/fold_{tag}_s{seed}.npz'
    if os.path.exists(path):
        return log(f'skip {path} (done)')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    tr = ~te
    rng = np.random.default_rng(5000 + index)
    tcls = rng.permutation(np.unique(names[tr]))
    log(f'[{split} {tag} s{seed}] {tr.sum()} train, {te.sum()} test captures, {len(set(names[te]))} test classes')

    def member_sets(n_groups, used):
        if va_block is not None:                                   # idblock: pre-test block
            v = np.where(va_block)[0]
            return [(tr & ~va_block, v, 'pre-test block')] * used
        out = []
        for vg in np.array_split(tcls, n_groups)[:used]:
            va = np.isin(names, vg) & tr
            vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vg])
            out.append((tr & ~va, vidx, ','.join(vg)))
        return out

    # ICOT-RF (icot_rf 'full'): 3 members, groups as icot_rf.run_fold (members * 3 groups)
    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Z = (X - mu) / sd
    rf = []
    for m, (fit, vidx, _) in enumerate(member_sets(9, 3)):
        model, v, _ = V2.train_member(Z[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                      Z[vidx], y[vidx], 'full', seed * 100 + m, log)
        rf.append(model.predict(Z[te], batch_size=2048, verbose=0)['nutr'])
        tf.keras.backend.clear_session()
    # ICOT-phys (phys_models): 5 members, groups as phys_models.run_fold (members + 1 groups)
    P = V21.phys(X)
    norm = ((mu, sd), (P[tr].mean(0, keepdims=True), P[tr].std(0, keepdims=True) + 1e-6))
    ph = []
    for m, (fit, vidx, _) in enumerate(member_sets(6, 5)):
        model, v, zin = V21.train_member(X[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                         X[vidx], y[vidx], norm, seed * 100 + m, log)
        ph.append(model.predict(zin(X[te]), batch_size=2048, verbose=0)['nutr'])
        tf.keras.backend.clear_session()
    gb = V21.gbm_fold(P[tr], y[tr], P[te])
    p_rf, p_ph = np.mean(rf, 0), np.mean(ph, 0)
    ens = 0.5 * gb + 0.25 * p_rf + 0.25 * p_ph
    np.savez(path, names=names[te], y=y[te], pred_rf=p_rf, pred_phys=p_ph, pred_gbm=gb, pred_ens=ens,
             rf_members=np.stack(rf), phys_members=np.stack(ph))
    e = lambda p: np.abs(p - y[te]).mean()
    log(f'[{split} {tag} s{seed}] test MAE ens {e(ens):.3f}  rf {e(p_rf):.3f}  phys {e(p_ph):.3f}  '
        f'gbm {e(gb):.3f} ({time.time() - t0:.0f} s)')


def summarize():
    rows = []
    for split in ('idblock', 't3', 't4'):
        files = sorted(glob.glob(f'{OUT}/{split}/fold_*.npz'))
        if not files: continue
        seeds = sorted({int(f.rsplit('_s', 1)[1][:-4]) for f in files})
        for kind in ('ens', 'ens2', 'rf', 'phys', 'gbm'):
            per_seed = []
            for s in seeds:
                fs = [f for f in files if f.endswith(f'_s{s}.npz')]
                d = [np.load(f, allow_pickle=True) for f in fs]
                nm = np.concatenate([z['names'] for z in d]).astype(str)
                def pred(z):
                    if kind == 'ens':
                        return 0.5 * z['pred_gbm'] + 0.5 * z['pred_rf']
                    return z['pred_ens' if kind == 'ens2' else f'pred_{kind}']
                err = np.concatenate([np.abs(pred(z) - z['y']).mean(1) for z in d])
                keep = ~np.isin(nm, list(SKIP))
                pc = pd.Series(err[keep]).groupby(nm[keep]).mean()
                per_seed.append((err[keep].mean(), pc.mean(), len(fs), pc))
            rows.append({'split': split, 'model': kind, 'seeds': len(seeds),
                         'folds_per_seed': ' '.join(str(p[2]) for p in per_seed),
                         'mae_per_sample': np.mean([p[0] for p in per_seed]),
                         'seed_sd': np.std([p[0] for p in per_seed], ddof=1) if len(seeds) > 1 else np.nan,
                         'mae_macro': np.mean([p[1] for p in per_seed])})
            pd.concat([p[3] for p in per_seed], axis=1).mean(1).rename('mae').to_csv(
                f'{OUT}/{split}_{kind}_per_class.csv', index_label='class')
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/summary.csv', index=False)
    print(df.to_string(index=False, float_format='%.4f'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int)
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    summarize() if a.summarize else run(a.index)
