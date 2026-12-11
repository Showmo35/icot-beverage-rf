"""Interventions on ICOT-RF (Table IV, Table S-III) and a nested fusion weight (Table S-IV),
LOCO, seeds 4-6.

No retraining; both use the saved ICOT-RF members of results/icot_rf/full_cal_s{4,5,6}.

Interventions (Table IV: Fused column = averaged with phys-GBM). For every member, the predicted
L1-L3 distributions that feed the regressor are replaced at inference time, the RF feature h
kept fixed:
  orig       as predicted
  shuffle_x  each test capture gets the distributions of a random training capture (another
             class), computed by the same member
  constant   mean distribution over 3000 training captures
  oracle     true one-hot L1-L3 tuple of the held-out class
ICOT-RF output = mean over the three members, as in ICOT-ens.

Nested fusion weight. Member m was trained without its validation group of training classes
(icot_rf.run_fold), so its predictions on that group are out-of-sample for it (the group was
also used for its early stopping, a mild optimism). phys-GBM is refit as in
phys_models.gbm_fold without the same group. Per fold, the weight w in {0, 0.1, ..., 1} of
y = w * phys-GBM + (1 - w) * ICOT-RF is chosen on the pooled inner predictions of the three
groups (training classes only) and applied to the held-out class. w = 0.5 is the fixed choice
of ICOT-ens.

Usage : python rf_interventions_nested.py [--shard i --nshards n]     (folds i, i+n, ...)
        python rf_interventions_nested.py --summarize
Output: results/rf_extras/fold_<k>_<class>.npz, results/rf_extras_{interv,nested}.csv
"""
import paths
import argparse, glob, os
import numpy as np, pandas as pd
import icot_rf as V2
import phys_models as V21
from icot_rf import LEVELS, HERE

OUT = os.path.join(HERE, 'results', 'rf_extras')
SEEDS = (4, 5, 6)
KINDS = ('orig', 'shuffle_x', 'constant', 'oracle')
WGRID = np.round(np.arange(0, 1.01, 0.1), 2)


def heads(model):
    import tensorflow as tf
    feat = tf.keras.Model(model.input, [model.get_layer('global_avg_pool').output] +
                          [model.get_layer(f'{L}_pred').output for L in LEVELS])
    emb = [model.get_layer(f'{L}_embedding') for L in LEVELS]
    d1, d2, out = (model.get_layer(n) for n in ('nutrient_dense1', 'nutrient_dense2', 'nutr'))
    def head(h, ps):
        z = tf.concat([h] + [e(p) for e, p in zip(emb, ps)], 1)
        return out(d2(d1(z))).numpy()
    def feats(Z):
        o = feat.predict(Z, batch_size=2048, verbose=0)
        return o[0], o[1:]
    return feats, head


def run_fold(k, X, P, names, y, C):
    import tensorflow as tf
    classes = np.unique(names); c = classes[k]
    path = f'{OUT}/fold_{k:02d}_{c}.npz'
    if os.path.exists(path):
        return print('skip', c, flush=True)
    te = names == c; tr = ~te
    n_lv = [C[L].shape[1] for L in LEVELS]
    res = {}
    inner = None
    for s in SEEDS:
        z = np.load(f'{HERE}/results/icot_rf/full_cal_s{s}/fold_{k:02d}_{c}.npz')
        Z = ((X - z['mu']) / z['sd']).astype(np.float32)
        groups = [g.split(',') for g in z['val_groups'].astype(str)]
        if inner is None:                                   # groups do not depend on the seed
            inner = {'y': [], 'gbm': [], 'cls': []}
            for vg in groups:
                va = np.isin(names, vg) & tr
                inner['gbm'].append(V21.gbm_fold(P[tr & ~va], y[tr & ~va], P[va]))
                inner['y'].append(y[va]); inner['cls'].append(names[va])
        outs = {kk: [] for kk in KINDS}; rf_in = []
        for m, vg in enumerate(groups):
            model = V2.build(n_lv, True); model(Z[:1])
            model.load_weights(f'{V2.MODEL_ROOT}/full_cal_s{s}/fold_{k:02d}_{c}_m{m}.weights.h5')
            feats, head = heads(model)
            va = np.isin(names, vg) & tr
            fit = np.where(tr & ~va)[0]
            ref = np.random.default_rng(100 * s + m).choice(fit, 3000, replace=False)
            h, ps = feats(Z[te]); _, ps_tr = feats(Z[ref])
            pick = np.random.default_rng(7 * s + m).integers(0, len(ref), te.sum())
            outs['orig'].append(head(h, ps))
            outs['shuffle_x'].append(head(h, [p[pick] for p in ps_tr]))
            outs['constant'].append(head(h, [np.repeat(p.mean(0, keepdims=True), te.sum(), 0) for p in ps_tr]))
            outs['oracle'].append(head(h, [C[L][te] for L in LEVELS]))
            hv, pv = feats(Z[va]); rf_in.append(head(hv, pv))
            tf.keras.backend.clear_session()
        chk = np.abs(np.mean(outs['orig'], 0) - z['pred']).max()
        assert chk < 1e-3, f'head reconstruction mismatch {chk}'
        for kk in KINDS:
            res[f'{kk}_s{s}'] = np.mean(outs[kk], 0)
        res[f'inner_rf_s{s}'] = np.concatenate(rf_in)
    np.savez(path, cls=c, y=y[te], inner_y=np.concatenate(inner['y']), inner_gbm=np.concatenate(inner['gbm']),
             inner_cls=np.concatenate(inner['cls']), **res)
    print(f'[fold {k} {c}] ' + ' '.join(f'{kk} {np.abs(res[f"{kk}_s4"] - y[te]).mean():.3f}' for kk in KINDS), flush=True)


def summarize():
    from scipy.stats import wilcoxon
    from seed_results import load as load_pred
    gbm = load_pred('phys_models/v21_cal_s1', 'pred_gbm')
    rows, nest, fus = [], [], []
    for f in sorted(glob.glob(f'{OUT}/fold_*.npz')):
        z = np.load(f, allow_pickle=True); c = str(z['cls']); y = z['y']; n = len(y)
        g_te = gbm[c][1]
        r = {'class': c, 'n': n}
        for kk in KINDS:
            r[kk] = np.mean([np.abs(z[f'{kk}_s{s}'] - y).mean() for s in SEEDS])
            r[f'{kk}_carb'] = np.mean([np.abs(z[f'{kk}_s{s}'] - y)[:, 0].mean() for s in SEEDS])
        rows.append(r)
        # Table IV, Fused column: each intervention's ICOT-RF output averaged 50/50 with phys-GBM
        fus.append({'class': c, **{kk: np.mean([np.abs(.5 * g_te + .5 * z[f'{kk}_s{s}'] - y).mean() for s in SEEDS])
                                   for kk in KINDS}})
        iy, ig, ic = z['inner_y'], z['inner_gbm'], z['inner_cls'].astype(str)
        for s in SEEDS:
            ir = z[f'inner_rf_s{s}']
            # class-macro inner error (each inner class counts once), as the LOCO statistics weight classes
            def inner_err(w):
                e = np.abs(w * ig + (1 - w) * ir - iy).mean(1)
                return pd.Series(e).groupby(ic).mean().mean()
            w = WGRID[int(np.argmin([inner_err(w) for w in WGRID]))]
            rf = z[f'orig_s{s}']
            nest.append({'class': c, 'seed': s, 'n': n, 'w_gbm': w,
                         'nested': np.abs(w * g_te + (1 - w) * rf - y).mean(),
                         'fixed': np.abs(0.5 * g_te + 0.5 * rf - y).mean(),
                         'gbm': np.abs(g_te - y).mean()})
    d = pd.DataFrame(rows).set_index('class'); d.to_csv(f'{HERE}/results/rf_extras_interv.csv')
    w = d.n / d.n.sum()
    print(f'Interventions on ICOT-RF ({len(d)} classes, seeds {SEEDS}, member mean):')
    for kk in KINDS:
        line = f'  {kk:10s} per-sample {(d[kk] * w).sum():.3f}  macro {d[kk].mean():.3f}  carb {(d[kk + "_carb"] * w).sum():.3f}'
        if kk != 'orig':
            line += f'  p {wilcoxon(d[kk], d["orig"]).pvalue:.2g}  worse on {int((d[kk] > d["orig"]).sum())}/{len(d)}'
        print(line)
    fu = pd.DataFrame(fus).set_index('class').loc[d.index]
    print('  fused with phys-GBM, per-sample:', {kk: round(float((fu[kk] * w).sum()), 3) for kk in KINDS})
    uniq = pd.read_csv(paths.AUDIT, index_col='class')['tuple_shared_with_other_class'].reindex(d.index) == 0
    du = d[uniq]; wu = du.n / du.n.sum()
    print(f'  {int(uniq.sum())} classes whose tuple occurs in no other class: orig {(du.orig * wu).sum():.3f}, '
          f'oracle {(du.oracle * wu).sum():.3f} (per-sample)')
    q = pd.DataFrame(nest); q.to_csv(f'{HERE}/results/rf_extras_nested.csv', index=False)
    pc = q.groupby('class').agg(n=('n', 'first'), nested=('nested', 'mean'), fixed=('fixed', 'mean'), gbm=('gbm', 'mean'))
    w = pc.n / pc.n.sum()
    print(f'Nested fusion weight ({len(pc)} classes): chosen w_gbm counts', q.w_gbm.value_counts().sort_index().to_dict())
    for k in ('nested', 'fixed', 'gbm'):
        print(f'  {k:7s} per-sample {(pc[k] * w).sum():.3f}  macro {pc[k].mean():.3f}')
    print(f'  nested vs gbm p {wilcoxon(pc.nested, pc.gbm).pvalue:.4f} better on {int((pc.nested < pc.gbm).sum())}/{len(pc)};'
          f'  nested vs fixed p {wilcoxon(pc.nested, pc.fixed).pvalue:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(2)
    os.makedirs(OUT, exist_ok=True)
    X, names, y, C = V2.load('cal'); P = V21.phys(X)
    for k in range(a.shard, len(np.unique(names)), a.nshards):
        run_fold(k, X, P, names, y, C)


if __name__ == '__main__':
    main()
