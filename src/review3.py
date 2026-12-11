"""Review round 3 (2026-12-10), existing data only; ICOT-ens recipe unchanged unless stated.

N2  Clean nested fusion weight (LOCO, seeds 4-6). rf_interventions_nested.py chose w on classes the
    network members had early-stopped on. Here, per fold, the nine class groups of
    icot_rf.run_fold are reused: inner set W_j = group 3+j (j = 0, 1, 2) is removed from
    training entirely; one ICOT-RF member is trained on the rest, early-stopping on
    group j (never on W_j), and phys-GBM is refit without W_j. Both predict W_j, so the
    inner predictions are out-of-sample for every model that produced them. The weight
    w in {0, 0.1, ..., 1} of w * GBM + (1 - w) * ICOT-RF is chosen on the pooled inner
    predictions (class-macro) and applied to the published fold predictions.
    Output: results/review3/nested/fold_XX_<class>_s<seed>.npz

G   phys-GBM trained on mixed spectra (LOCO): the training captures plus as many
    dB-domain blends (random partner, lam ~ Beta(0.4, 0.4), labels blended alike, as
    ICOT-RF's mixing), physics features recomputed on the blends. Seeds 4-6 (mixing draw).
    Output: results/review3/gbmmix/fold_XX_<class>.npz

S   Leave-one-session-out over all 19 acquisition sessions: every capture of one session
    is held out; ICOT-RF (3 members, validation groups from the training classes) and
    phys-GBM are trained on the other sessions. Classes captured only in that session are
    then also unseen classes. Seeds 4-6.
    Output: results/review3/loso19/fold_XX_<date>_s<seed>.npz

Index: 0-167 N2 (3 * fold + seed - 4), 168-223 G (fold), 224-280 S (3 * session + seed - 4).
Usage: python review3.py --index i ; python review3.py --summarize
"""
import paths  # noqa: F401  (data paths)
import argparse, glob, os, time
import numpy as np, pandas as pd
import icot_rf as V2
import phys_models as V21
from icot_rf import load, LEVELS, HERE, CACHE

OUT = os.path.join(HERE, 'results', 'review3')
SEEDS = (4, 5, 6)
WGRID = np.round(np.arange(0, 1.01, 0.1), 2)


def sessions(fns):
    import splits as S
    m = pd.read_csv(S.META, usecols=['filename', 'file_date']).set_index('filename')
    return m.loc[np.asarray(fns), 'file_date'].astype(str).to_numpy()


def tasks():
    return ([('N2', k, s) for k in range(56) for s in SEEDS] + [('G', k, None) for k in range(56)]
            + [('S', j, s) for j in range(19) for s in SEEDS])


def run(index):
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(2)
    log = lambda s: print(s, flush=True)
    mode, k, seed = tasks()[index]
    X, names, y, C = load('cal')
    classes = np.unique(names)
    t0 = time.time()
    if mode in ('N2', 'G'):
        c = classes[k]; te = names == c; tr = ~te
        path = (f'{OUT}/nested/fold_{k:02d}_{c}_s{seed}.npz' if mode == 'N2' else f'{OUT}/gbmmix/fold_{k:02d}_{c}.npz')
    else:
        fns = np.load(f'{CACHE}/arrays_calib1.npz')['filenames'].astype(str)
        ses = sessions(fns); d = sorted(np.unique(ses))[k]
        te = ses == d; tr = ~te; c = d
        path = f'{OUT}/loso19/fold_{k:02d}_{d}_s{seed}.npz'
    if os.path.exists(path):
        return log(f'skip {path}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log(f'[{mode} {k} {c} s{seed}] {tr.sum()} train, {te.sum()} test')
    P = V21.phys(X)

    if mode == 'G':
        res = {'pred_gbm': V21.gbm_fold(P[tr], y[tr], P[te])}
        Xtr, ytr = X[tr], y[tr]
        for s in SEEDS:
            r = np.random.default_rng(9000 + 10 * k + s)
            perm = r.permutation(len(Xtr)); lam = r.beta(0.4, 0.4, (len(Xtr), 1)).astype(np.float32)
            Xm = lam[:, :, None] * Xtr + (1 - lam[:, :, None]) * Xtr[perm]
            ym = lam * ytr + (1 - lam) * ytr[perm]
            res[f'pred_gbmmix_s{s}'] = V21.gbm_fold(np.concatenate([P[tr], V21.phys(Xm)]), np.concatenate([ytr, ym]), P[te])
        np.savez(path, cls=c, y=y[te], **res)
        e = lambda q: np.abs(q - y[te]).mean()
        return log(f'[G {c}] gbm {e(res["pred_gbm"]):.3f} gbmmix ' +
                   ' '.join(f'{e(res[f"pred_gbmmix_s{s}"]):.3f}' for s in SEEDS) + f' ({time.time() - t0:.0f} s)')

    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Z = ((X - mu) / sd).astype(np.float32)

    if mode == 'N2':
        # the nine groups of icot_rf.run_fold for this fold (same generator, same first draw)
        g9 = np.array_split(np.random.default_rng(1000 + k).permutation(np.unique(names[tr])), 9)
        rng = np.random.default_rng(11000 + 10 * k + seed)
        iy, irf, igb, ic = [], [], [], []
        for j in range(3):
            W, V = g9[3 + j], g9[j]
            w_ = np.isin(names, W) & tr
            v_ = np.isin(names, V) & tr
            fit = tr & ~w_ & ~v_
            vidx = np.concatenate([rng.permutation(np.where(names == g)[0])[:300] for g in V])
            model, _, _ = V2.train_member(Z[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                          Z[vidx], y[vidx], 'full', seed * 100 + 10 + j, log)
            irf.append(model.predict(Z[w_], batch_size=2048, verbose=0)['nutr'])
            tf.keras.backend.clear_session()
            igb.append(V21.gbm_fold(P[tr & ~w_], y[tr & ~w_], P[w_]))
            iy.append(y[w_]); ic.append(names[w_])
        np.savez(path, cls=c, inner_y=np.concatenate(iy), inner_rf=np.concatenate(irf),
                 inner_gbm=np.concatenate(igb), inner_cls=np.concatenate(ic))
        return log(f'[N2 {c} s{seed}] done ({time.time() - t0:.0f} s)')

    # mode S: leave one session out
    rng = np.random.default_rng(12000 + 10 * k + seed)
    tcls = rng.permutation(np.unique(names[tr]))
    preds = []
    for m, vg in enumerate(np.array_split(tcls, 9)[:3]):
        va = np.isin(names, vg) & tr
        vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vg])
        fit = tr & ~va
        model, _, _ = V2.train_member(Z[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                      Z[vidx], y[vidx], 'full', seed * 100 + m, log)
        preds.append(model.predict(Z[te], batch_size=2048, verbose=0)['nutr'])
        tf.keras.backend.clear_session()
    p = np.mean(preds, 0)
    gb = V21.gbm_fold(P[tr], y[tr], P[te])
    seen = np.isin(names[te], np.unique(names[tr]))
    np.savez(path, session=c, names=names[te], y=y[te], pred_rf=p, pred_gbm=gb, seen=seen, members=np.stack(preds))
    e = lambda q: np.abs(q - y[te]).mean()
    log(f'[S {c} s{seed}] {te.sum()} test ({seen.mean():.0%} of seen classes) rf {e(p):.3f} gbm {e(gb):.3f} '
        f'fused {e(.5 * p + .5 * gb):.3f} ({time.time() - t0:.0f} s)')


def summarize():
    from scipy.stats import wilcoxon
    from seed_results import load as load_pred
    gbm = load_pred('phys_models/v21_cal_s1', 'pred_gbm')
    out = []
    # N2 clean nested weight
    rows = []
    for f in sorted(glob.glob(f'{OUT}/nested/fold_*.npz')):
        z = np.load(f, allow_pickle=True); c = str(z['cls']); s = int(f.rsplit('_s', 1)[1][:-4])
        rf = load_pred(f'icot_rf/full_cal_s{s}', 'pred')[c][1]
        y, g = gbm[c][0], gbm[c][1]
        ic = z['inner_cls'].astype(str)
        def inner_err(w):
            e = np.abs(w * z['inner_gbm'] + (1 - w) * z['inner_rf'] - z['inner_y']).mean(1)
            return pd.Series(e).groupby(ic).mean().mean()
        w = WGRID[int(np.argmin([inner_err(w) for w in WGRID]))]
        rows.append({'class': c, 'seed': s, 'n': len(y), 'w_gbm': w,
                     'nested': np.abs(w * g + (1 - w) * rf - y).mean(), 'fixed': np.abs(.5 * g + .5 * rf - y).mean(),
                     'gbm': np.abs(g - y).mean(), 'inner_rf_alone': inner_err(0.0), 'inner_gbm_alone': inner_err(1.0)})
    if rows:
        q = pd.DataFrame(rows); q.to_csv(f'{HERE}/results/review3_nested.csv', index=False)
        pc = q.groupby('class').agg(n=('n', 'first'), nested=('nested', 'mean'), fixed=('fixed', 'mean'), gbm=('gbm', 'mean'))
        w = pc.n / pc.n.sum()
        print(f'N2 clean nested weight: {len(q)} fold-seeds, {len(pc)} classes; w_gbm counts',
              q.w_gbm.value_counts().sort_index().to_dict(), f'mean w_gbm {q.w_gbm.mean():.2f}')
        for k in ('nested', 'fixed', 'gbm'):
            print(f'  {k:7s} per-sample {(pc[k] * w).sum():.3f}  macro {pc[k].mean():.3f}')
        print(f'  nested vs gbm p {wilcoxon(pc.nested, pc.gbm).pvalue:.4f} better on {int((pc.nested < pc.gbm).sum())}/{len(pc)};'
              f'  nested vs fixed p {wilcoxon(pc.nested, pc.fixed).pvalue:.3f}')
    # G phys-GBM on mixed spectra
    rows = []
    for f in sorted(glob.glob(f'{OUT}/gbmmix/fold_*.npz')):
        z = np.load(f, allow_pickle=True); c = str(z['cls']); y = z['y']
        r = {'class': c, 'n': len(y), 'gbm': np.abs(z['pred_gbm'] - y).mean()}
        r['gbmmix'] = np.mean([np.abs(z[f'pred_gbmmix_s{s}'] - y).mean() for s in SEEDS])
        rfs = [load_pred(f'icot_rf/full_cal_s{s}', 'pred')[c][1] for s in SEEDS]
        r['gbmmix+rf'] = np.mean([np.abs(.5 * z[f'pred_gbmmix_s{s}'] + .5 * rf - y).mean() for s, rf in zip(SEEDS, rfs)])
        r['ens'] = np.mean([np.abs(.5 * z['pred_gbm'] + .5 * rf - y).mean() for rf in rfs])
        rows.append(r)
    if rows:
        d = pd.DataFrame(rows).set_index('class'); d.to_csv(f'{HERE}/results/review3_gbmmix.csv'); w = d.n / d.n.sum()
        print(f'G phys-GBM on mixed spectra ({len(d)} classes):')
        for k in ('gbm', 'gbmmix', 'gbmmix+rf', 'ens'):
            print(f'  {k:10s} per-sample {(d[k] * w).sum():.3f}  macro {d[k].mean():.3f}')
        for a_, b_ in (('gbmmix', 'gbm'), ('ens', 'gbmmix'), ('gbmmix+rf', 'ens')):
            print(f'  {a_} vs {b_}: p {wilcoxon(d[a_], d[b_]).pvalue:.4f}, lower on {int((d[a_] < d[b_]).sum())}/{len(d)}')
    # L full recipe with linear-magnitude mixing (icot_rf.py --config linmix), fused with the same phys-GBM
    rows = []
    for c in sorted(gbm):
        y, g = gbm[c]
        r = {'class': c, 'n': len(y), 'gbm': np.abs(g - y).mean()}
        try:
            for tag in ('full', 'linmix'):
                P = [load_pred(f'icot_rf/{tag}_cal_s{s}', 'pred')[c][1] for s in SEEDS]
                r[f'{tag}_alone'] = np.mean([np.abs(p - y).mean() for p in P])
                r[f'{tag}_fused'] = np.mean([np.abs(.5 * g + .5 * p - y).mean() for p in P])
        except KeyError:
            continue
        rows.append(r)
    if rows:
        d = pd.DataFrame(rows).set_index('class'); d.to_csv(f'{HERE}/results/review3_linmix.csv'); w = d.n / d.n.sum()
        print(f'L linear-magnitude mixing ({len(d)} classes, seeds {SEEDS}):')
        for k in ('gbm', 'full_alone', 'linmix_alone', 'full_fused', 'linmix_fused'):
            print(f'  {k:13s} per-sample {(d[k] * w).sum():.3f}  macro {d[k].mean():.3f}')
        for a_, b_ in (('linmix_fused', 'gbm'), ('linmix_fused', 'full_fused'), ('linmix_alone', 'full_alone')):
            print(f'  {a_} vs {b_}: p {wilcoxon(d[a_], d[b_]).pvalue:.4f}, lower on {int((d[a_] < d[b_]).sum())}/{len(d)}')
    # S leave one session out (all 19)
    rec = []
    for f in sorted(glob.glob(f'{OUT}/loso19/fold_*.npz')):
        z = np.load(f, allow_pickle=True); s = int(f.rsplit('_s', 1)[1][:-4])
        y = z['y']; e = lambda q: np.abs(q - y).mean(1)
        rec.append(pd.DataFrame({'session': str(z['session']), 'seed': s, 'cls': z['names'].astype(str), 'seen': z['seen'],
                                 'rf': e(z['pred_rf']), 'gbm': e(z['pred_gbm']),
                                 'ens': e(.5 * z['pred_rf'] + .5 * z['pred_gbm'])}))
    if rec:
        d = pd.concat(rec); d.to_csv(f'{HERE}/results/review3_loso19.csv.gz', index=False)
        nses = d.groupby('seed').session.nunique().to_dict()
        print(f'S leave-one-session-out: sessions per seed {nses}; captures per seed {d.groupby("seed").size().to_dict()}')
        for lab, sub in (('all', d), ('class seen in other sessions', d[d.seen]), ('class unseen', d[~d.seen])):
            m = sub.groupby('seed')[['rf', 'gbm', 'ens']].mean().mean()
            print(f'  {lab:30s} n/seed {len(sub) // max(1, sub.seed.nunique()):6d}  ICOT-ens {m.ens:.3f}  ICOT-RF {m.rf:.3f}  phys-GBM {m.gbm:.3f}')
        pc = d.groupby(['cls'])[['ens', 'gbm']].mean()
        print(f'  per-class (56) ICOT-ens vs phys-GBM: p {wilcoxon(pc.ens, pc.gbm).pvalue:.4f}, lower on {int((pc.ens < pc.gbm).sum())}/{len(pc)}')
        print('  per-session ICOT-ens:', d.groupby('session').ens.mean().round(3).to_dict())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', type=int); ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    summarize() if a.summarize else run(a.index)
