"""phys-GBM, the physics-feature regressor of ICOT-ens (Sec. III-D), and ICOT-phys.

phys_gbm: gradient-boosted trees (300 iterations, learning rate 0.05) on 33 physics features
of the calibrated response (per channel: mean insertion loss, linear spectral slope, residual
ripple), refit inside every LOCO fold on the training captures only.

The same run also trains ICOT-phys, the compact encoder with an additional physics-feature
branch, per-channel offset / tilt augmentation and five ensemble members. ICOT-phys is not
reported in the paper; it is kept so that the run, and its random-number stream, is the one
the paper's phys-GBM numbers come from. phys-GBM itself is deterministic.

Usage: python phys_models.py --folds 0-55 --seed 1
       python phys_models.py --summarize results/phys_models
Output: results/phys_models/v21_cal_s<seed>/fold_<k>_<class>.npz (pred_gbm = phys-GBM)
"""
import paths
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
from icot_rf import load, LEVELS, NUTR, SKIP, HERE, _posadd

MODEL_ROOT = os.environ.get('ICOT_V21_MODELS', str(paths.RUNS / 'icot_v21_models'))
F = np.arange(52, dtype=np.float32) - 25.5


def phys(X):
    """(N, 11, 52) dB -> (N, 33): per-channel mean, slope, ripple (as baselines.physics_feats)."""
    mean = X.mean(2)
    slope = (X * F).sum(2) / (F ** 2).sum()
    resid = X - mean[..., None] - slope[..., None] * F
    return np.concatenate([mean, slope, resid.var(2)], 1).astype(np.float32)


def augment(X, rng):
    off = rng.normal(0, 0.45, (len(X), 11, 1)).astype(np.float32)
    tilt = rng.normal(0, 0.3, (len(X), 11, 1)).astype(np.float32) * (F / 51.0)
    return X + off + tilt


def build(n_lv, d=96, layers=3, heads=4, drop=0.1):
    import tensorflow as tf
    from tensorflow.keras import layers as K
    inp = K.Input((11, 52), name='cfr_db')
    pin = K.Input((33,), name='phys')
    x = K.Reshape((44, 13))(K.Reshape((11, 4, 13))(inp))
    x = K.Dense(d, name='patch_embedding')(x)
    x = _posadd()(44, d, name='pos_embedding')(x)
    for _ in range(layers):
        h = K.LayerNormalization()(x)
        h = K.MultiHeadAttention(heads, d // heads, dropout=drop)(h, h)
        x = x + K.Dropout(drop)(h)
        h = K.LayerNormalization()(x)
        h = K.Dense(2 * d, activation='gelu')(h)
        x = x + K.Dropout(drop)(K.Dense(d)(h))
    pooled = K.GlobalAveragePooling1D(name='global_avg_pool')(K.LayerNormalization()(x))
    p = K.Dense(64, activation='gelu', name='phys_dense1')(pin)
    p = K.Dense(64, activation='gelu', name='phys_dense2')(p)
    shared = K.Concatenate(name='shared')([pooled, p])
    outs, feats = {}, [shared]
    for L, n in zip(LEVELS, n_lv):
        pr = K.Dense(n, activation='softmax', name=f'{L}_pred')(shared)
        outs[f'{L}_pred'] = pr
        feats.append(K.Dense(16, name=f'{L}_embedding')(pr))
    h = K.Concatenate(name='canonical_conditioning')(feats)
    h = K.Dropout(drop)(K.Dense(128, activation='gelu', name='nutrient_dense1')(h))
    h = K.Dense(64, activation='gelu', name='nutrient_dense2')(h)
    outs['nutr'] = K.Dense(3, name='nutr')(h)
    return tf.keras.Model([inp, pin], outs)


def train_member(Xtr, ytr, Ctr, gtr, Xva, yva, norm, seed, log):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    (mu, sd), (pmu, psd) = norm
    zin = lambda X: [(X - mu) / sd, (phys(X) - pmu) / psd]
    model = build([Ctr[L].shape[1] for L in LEVELS])
    opt = tf.keras.optimizers.Adam(1e-3)
    model.compile(opt, loss={'nutr': 'mae', **{f'{L}_pred': 'categorical_crossentropy' for L in LEVELS}},
                  loss_weights={'nutr': 1.0, **{f'{L}_pred': 0.3 for L in LEVELS}})
    Zva = zin(Xva)
    classes = np.unique(gtr)
    by_c = {c: np.where(gtr == c)[0] for c in classes}
    best, best_w, bad, lr_bad, hist = np.inf, None, 0, 0, []
    for ep in range(250):
        idx = np.concatenate([rng.choice(by_c[c], 160, replace=len(by_c[c]) < 160) for c in classes])
        rng.shuffle(idx)
        xb = augment(Xtr[idx], rng)
        yb = ytr[idx].copy()
        cb = {L: Ctr[L][idx].copy() for L in LEVELS}
        perm = rng.permutation(len(idx))
        lam = rng.beta(0.4, 0.4, size=(len(idx), 1)).astype(np.float32)
        xb = lam[:, :, None] * xb + (1 - lam[:, :, None]) * xb[perm]
        yb = lam * yb + (1 - lam) * yb[perm]
        cb = {L: lam * v + (1 - lam) * v[perm] for L, v in cb.items()}
        model.fit(zin(xb), {'nutr': yb, **{f'{L}_pred': cb[L] for L in LEVELS}},
                  batch_size=256, epochs=1, verbose=0, shuffle=False)
        v = float(np.abs(model.predict(Zva, batch_size=2048, verbose=0)['nutr'] - yva).mean())
        hist.append(v)
        if v < best - 1e-4:
            best, best_w, bad, lr_bad = v, model.get_weights(), 0, 0
        else:
            bad += 1; lr_bad += 1
            if lr_bad >= 8:
                opt.learning_rate.assign(opt.learning_rate * 0.5); lr_bad = 0
            if bad >= 25:
                break
    model.set_weights(best_w)
    log(f'    member seed {seed}: best val MAE {best:.3f} at epoch {int(np.argmin(hist)) + 1}/{len(hist)}')
    return model, best, zin


def gbm_fold(Ptr, ytr, Pte):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ptr)
    ms = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
          .fit(sc.transform(Ptr), ytr[:, j]) for j in range(3)]
    return np.stack([m.predict(sc.transform(Pte)) for m in ms], 1)


def run_fold(k, X, names, y, C, members, seed, outdir):
    classes = np.unique(names)
    c = classes[k]
    path = f'{outdir}/fold_{k:02d}_{c}.npz'
    if os.path.exists(path):
        print(f'skip {c} (done)'); return
    t0 = time.time()
    te = names == c; tr = ~te
    P = phys(X)
    norm = ((X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6),
            (P[tr].mean(0, keepdims=True), P[tr].std(0, keepdims=True) + 1e-6))
    rng = np.random.default_rng(1000 + k)
    groups = np.array_split(rng.permutation(np.unique(names[tr])), members + 1)[:members]
    mdir = f'{MODEL_ROOT}/{os.path.basename(outdir)}'
    os.makedirs(mdir, exist_ok=True)
    log = lambda s: print(s, flush=True)
    log(f'[fold {k} {c}] ICOT-phys + phys-GBM: {tr.sum()} train captures, {te.sum()} test')
    preds, vals = [], []
    for m, vg in enumerate(groups):
        va = np.isin(names, vg) & tr
        fit = tr & ~va
        vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vg])
        model, v, zin = train_member(X[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                     X[vidx], y[vidx], norm, seed * 100 + m, log)
        model.save_weights(f'{mdir}/fold_{k:02d}_{c}_m{m}.weights.h5')
        preds.append(model.predict(zin(X[te]), batch_size=2048, verbose=0)['nutr'])
        vals.append(v)
    nn = np.mean(preds, 0)
    gb = gbm_fold(P[tr], y[tr], P[te])
    avg = 0.5 * nn + 0.5 * gb
    np.savez(path, cls=c, y=y[te], pred_nn=nn, pred_gbm=gb, pred_avg=avg, member_preds=np.stack(preds),
             val_mae=np.array(vals), val_groups=np.array([','.join(g) for g in groups]))
    e = lambda p: np.abs(p - y[te]).mean()
    log(f'[fold {k} {c}] test MAE nn {e(nn):.3f}  gbm {e(gb):.3f}  avg {e(avg):.3f} ({time.time() - t0:.0f} s)')


def summarize(root):
    out = {}
    for d in sorted(glob.glob(f'{root}/*/')):
        files = sorted(glob.glob(f'{d}/fold_*.npz'))
        if not files: continue
        for kind in ('nn', 'gbm', 'avg'):
            rows = []
            for f in files:
                z = np.load(f, allow_pickle=True)
                e = np.abs(z[f'pred_{kind}'] - z['y'])
                rows.append({'class': str(z['cls']), 'n': len(e), 'mae': e.mean(),
                             **{f'mae_{t}': e[:, j].mean() for j, t in enumerate(NUTR)}})
            df = pd.DataFrame(rows)
            tag = f"{os.path.basename(d.rstrip('/'))}_{kind}"
            df.to_csv(f'{d}/per_class_{kind}.csv', index=False)
            r = df[~df['class'].isin(SKIP)]
            w = r['n'] / r['n'].sum()
            s = {'folds_done': len(df), 'mae_per_sample': float((r['mae'] * w).sum()), 'mae_macro': float(r['mae'].mean()),
                 **{f'mae_{t}_per_sample': float((r[f'mae_{t}'] * w).sum()) for t in NUTR}}
            out[tag] = s
            print(f"{tag:22s} folds {s['folds_done']:2d}  per-sample {s['mae_per_sample']:.3f}  macro {s['mae_macro']:.3f}  "
                  f"carb {s['mae_carb_per_sample']:.3f}")
    json.dump(out, open(f'{root}/summary.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', default='0-55')
    ap.add_argument('--members', type=int, default=5)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'phys_models'))
    ap.add_argument('--summarize')
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    X, names, y, C = load('cal')
    outdir = f'{a.out}/v21_cal_s{a.seed}'
    os.makedirs(outdir, exist_ok=True)
    lo, _, hi = a.folds.partition('-')
    for k in range(int(lo), int(hi or lo) + 1):
        run_fold(k, X, names, y, C, a.members, a.seed, outdir)


if __name__ == '__main__':
    main()
