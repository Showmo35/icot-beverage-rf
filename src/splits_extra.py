"""Supplementary: recipe swaps on T3/T4 and leave-one-session-out. Both reuse the ICOT-ens
recipe unchanged.

Swaps on T3 and T4. The recipe-table swap (LOCO, swap_table.py) repeated on the unseen-sucrose
(T3, 2 folds) and unseen-family (T4, 10 folds) splits: A0, A8 and D_mlp in the ICOT-RF slot
(icot_rf.train_member(..., backbone)), same mixing, three members, same validation groups and
seeds (1-3) as icot_ens_splits.py, whose phys-GBM predictions (pred_gbm) are reused for the
50/50 fusion.
  Output: results/splits_extra/swap/<backbone>/<split>_fold_<tag>_s<seed>.npz

Leave-one-session-out on the four classes captured in several sessions (Water 5, milk_3 4,
milk_3_Sugar_1Cup 2, milk_3_Sugar_2Cup 2; 13 folds). Test = the captures of one class from one
session; training = everything else, including the other sessions of that class. ICOT-RF
(3 members; validation groups drawn from the other training classes) + phys-GBM refit,
seeds 4-6. Compared with the same classes under block ID (seen session) and LOCO (unseen class).
  Output: results/splits_extra/loso/fold_<tag>_s<seed>.npz

--index: 0-107 swaps (backbone-major: 3 backbones x 12 folds x 3 seeds), 108-146 sessions.
Usage : for i in $(seq 0 146); do python splits_extra.py --index $i; done
        python splits_extra.py --summarize
Summaries: results/splits_extra_swap.csv, results/splits_extra_loso.csv
"""
import paths
import argparse, glob, os, time
import numpy as np, pandas as pd
import splits as S
import icot_rf as V2
import phys_models as V21
from icot_rf import load, LEVELS, HERE, CACHE

OUT = os.path.join(HERE, 'results', 'splits_extra')
ENS = os.path.join(HERE, 'results', 'icot_ens_splits')
ENS_FOLDS = [('idblock', 0)] + [('t3', k) for k in range(2)] + [('t4', k) for k in range(10)]   # icot_ens_splits order
BACKBONES = ('A0', 'A8', 'D_mlp')
MULTI = ('Water', 'milk_3', 'milk_3_Sugar_1Cup', 'milk_3_Sugar_2Cup')


def sessions(fns):
    m = pd.read_csv(S.META, usecols=['filename', 'file_date']).set_index('filename')
    return m.loc[np.asarray(fns), 'file_date'].astype(str).to_numpy()


def loso_folds(names, fns):
    ses = sessions(fns); out = []
    for c in MULTI:
        for d in sorted(np.unique(ses[names == c])):
            out.append((f'{len(out):02d}_{c}_{d}', (names == c) & (ses == d)))
    return out


def tasks():
    t = [('swap', b, 1 + j, s) for b in BACKBONES for j in range(12) for s in (1, 2, 3)]
    return t + [('loso', None, k, s) for k in range(13) for s in (4, 5, 6)]


def run(index):
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(2)
    log = lambda s: print(s, flush=True)
    mode, bb, k, seed = tasks()[index]
    X, names, y, C = load('cal')
    fns = np.load(f'{CACHE}/arrays_calib1.npz')['filenames'].astype(str)
    t0 = time.time()
    if mode == 'swap':
        split, kk = ENS_FOLDS[k]
        tag, te, _ = S.folds(split, names, fns)[kk]
        path = f'{OUT}/swap/{bb}/{split}_fold_{tag}_s{seed}.npz'
        rng = np.random.default_rng(5000 + 3 * k + seed - 1)       # = icot_ens_splits index, same groups
        tcls = rng.permutation(np.unique(names[~te]))
    else:
        tag, te = loso_folds(names, fns)[k]
        path = f'{OUT}/loso/fold_{tag}_s{seed}.npz'
        c = tag.split('_', 1)[1].rsplit('_', 1)[0]
        rng = np.random.default_rng(7000 + k)
        tcls = rng.permutation(np.setdiff1d(np.unique(names[~te]), [c]))
    if os.path.exists(path):
        return log(f'skip {path}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tr = ~te
    log(f'[{mode} {bb or "icot"} {tag} s{seed}] {tr.sum()} train, {te.sum()} test')
    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Z = (X - mu) / sd
    preds = []
    for m, vg in enumerate(np.array_split(tcls, 9)[:3]):
        va = np.isin(names, vg) & tr
        vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vg])
        fit = tr & ~va
        model, v, _ = V2.train_member(Z[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                      Z[vidx], y[vidx], 'full', seed * 100 + m, log, bb or 'icot')
        preds.append(model.predict(Z[te], batch_size=2048, verbose=0)['nutr'])
        tf.keras.backend.clear_session()
    p = np.mean(preds, 0)
    if mode == 'swap':
        e = np.load(f'{ENS}/{split}/fold_{tag}_s{seed}.npz', allow_pickle=True)
        assert np.allclose(e['y'], y[te]); gb = e['pred_gbm']
    else:
        P = V21.phys(X); gb = V21.gbm_fold(P[tr], y[tr], P[te])
    np.savez(path, names=names[te], y=y[te], pred_rf=p, pred_gbm=gb, members=np.stack(preds))
    err = lambda q: np.abs(q - y[te]).mean()
    log(f'[{tag} s{seed}] rf {err(p):.3f}  gbm {err(gb):.3f}  fused {err(.5 * p + .5 * gb):.3f} ({time.time() - t0:.0f} s)')


def summarize():
    from scipy.stats import wilcoxon
    def per_class(files, kind):
        out = []
        for s in sorted({f.rsplit('_s', 1)[1] for f in files}):
            d = [np.load(f, allow_pickle=True) for f in files if f.endswith('_s' + s)]
            nm = np.concatenate([z['names'] for z in d]).astype(str)
            q = lambda z: 0.5 * z['pred_gbm'] + 0.5 * z['pred_rf'] if kind == 'fused' else z['pred_' + kind]
            e = np.concatenate([np.abs(q(z) - z['y']).mean(1) for z in d])
            out.append((e.mean(), pd.Series(e).groupby(nm).mean()))
        return np.mean([o[0] for o in out]), pd.concat([o[1] for o in out], axis=1).mean(1)
    rows = []
    for split in ('t3', 't4'):
        ens_f = sorted(glob.glob(f'{ENS}/{split}/fold_*.npz'))
        base = {'ICOT-RF': per_class(ens_f, 'rf'), 'ICOT-ens': (None, None), 'phys-GBM': per_class(ens_f, 'gbm')}
        ef = [np.load(f, allow_pickle=True) for f in ens_f]
        # ICOT-ens = 0.5 GBM + 0.5 ICOT-RF (as icot_ens_splits --summarize 'ens')
        tmp = {}
        for f, z in zip(ens_f, ef):
            tmp.setdefault(f.rsplit('_s', 1)[1], []).append(z)
        ps, pcs = [], []
        for s, zs in tmp.items():
            nm = np.concatenate([z['names'] for z in zs]).astype(str)
            e = np.concatenate([np.abs(0.5 * z['pred_gbm'] + 0.5 * z['pred_rf'] - z['y']).mean(1) for z in zs])
            ps.append(e.mean()); pcs.append(pd.Series(e).groupby(nm).mean())
        base['ICOT-ens'] = (np.mean(ps), pd.concat(pcs, axis=1).mean(1))
        ens_pc = base['ICOT-ens'][1]; gbm_pc = base['phys-GBM'][1]
        for k, (m, pc) in base.items():
            rows.append({'split': split, 'model': k, 'per_sample': m, 'macro': pc.mean()})
        for bb in BACKBONES:
            fs = sorted(glob.glob(f'{OUT}/swap/{bb}/{split}_fold_*.npz'))
            if not fs: continue
            for kind in ('rf', 'fused'):
                m, pc = per_class(fs, kind)
                r = {'split': split, 'model': f'{bb} {"alone" if kind == "rf" else "+ phys-GBM"}', 'per_sample': m,
                     'macro': pc.mean(), 'files': len(fs)}
                c = pc.index.intersection(ens_pc.index)
                r['p_vs_ens'] = wilcoxon(pc[c], ens_pc[c]).pvalue; r['ens_better_on'] = int((ens_pc[c] < pc[c]).sum())
                r['p_vs_gbm'] = wilcoxon(pc[c], gbm_pc[c]).pvalue; r['better_than_gbm_on'] = int((pc[c] < gbm_pc[c]).sum())
                rows.append(r)
    sw = pd.DataFrame(rows); sw.to_csv(f'{HERE}/results/splits_extra_swap.csv', index=False)
    pd.set_option('display.width', 200); print(sw.to_string(index=False, float_format='%.4f'))
    fs = sorted(glob.glob(f'{OUT}/loso/fold_*.npz'))
    if fs:
        rec = []
        for f in fs:
            z = np.load(f, allow_pickle=True); tag = os.path.basename(f)[5:].rsplit('_s', 1)[0]
            for kind in ('rf', 'gbm', 'fused'):
                q = 0.5 * z['pred_gbm'] + 0.5 * z['pred_rf'] if kind == 'fused' else z['pred_' + kind]
                rec.append({'fold': tag, 'class': tag.split('_', 1)[1].rsplit('_', 1)[0], 'session': tag.rsplit('_', 1)[1],
                            'seed': f.rsplit('_s', 1)[1][:-4], 'kind': kind, 'n': len(z['y']),
                            'mae': np.abs(q - z['y']).mean()})
        d = pd.DataFrame(rec)
        f = d.groupby(['fold', 'class', 'session', 'kind']).agg(n=('n', 'first'), mae=('mae', 'mean')).reset_index()
        f.to_csv(f'{HERE}/results/splits_extra_loso.csv', index=False)
        piv = f.pivot_table(index=['class', 'session', 'n'], columns='kind', values='mae'); print(piv.round(3).to_string())
        fu = f[f.kind == 'fused']
        print('LOSO ICOT-ens pooled per-capture', round(float((fu.mae * fu.n).sum() / fu.n.sum()), 3),
              'per-class', fu.groupby('class').apply(lambda g: (g.mae * g.n).sum() / g.n.sum()).round(3).to_dict())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int); ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    summarize() if a.summarize else run(a.index)
