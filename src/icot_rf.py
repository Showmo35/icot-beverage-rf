"""ICOT-RF: the compact ICOT network of ICOT-ens (Sec. III-C).

Keeps the ICOT structure (Transformer encoder -> canonical L1-L3 heads -> soft canonical
embeddings that condition the nutrient regressor) with four changes:
  1. Input: dB magnitudes on the 52 active subcarriers of the calibrated response
     ('cal' = paper preprocessing with the per-class gain normalization).
  2. Log-domain mixing: two captures of different beverages are blended in dB with weight
     lam ~ Beta(0.4, 0.4), and their nutrient vectors and canonical one-hots with the same lam.
  3. Model selection never sees the held-out class: each of the three ensemble members
     early-stops on a disjoint group of held-out training classes.
  4. Patch tokens: 11 channels x 4 patches of 13 subcarriers = 44 tokens.
L0 takes a single value over all classes and is dropped. Canonical tuples: canonical_audit.csv.

Usage:
  python icot_rf.py --config full --input cal --folds 0-55 --seed S     (paper: seeds 1-6)
  python icot_rf.py --summarize results/icot_rf
Output: results/icot_rf/full_cal_s<seed>/fold_<k>_<class>.npz

Backbone swap (recipe variants, Fig. 6a): --backbone A0 | A1 | A8 | D_mlp | D_cnn puts the ablation network of
that name (ablation.VARIANTS / build / matched_width, parameter-matched to ICOT) into the ICOT-RF
slot with an identical recipe: same input, log-domain mixing (unless --config nomix), three
members, leave-classes-out early stopping, schedule. A1 keeps the L1-L3 cross-entropy loss (on
mixed one-hots); the others have no canonical loss. The default, --backbone icot, is ICOT-RF.
  python icot_rf.py --backbone A0 --input cal --seed S     (paper: seeds 4-6)
  -> results/icot_rf/A0_mix_cal_s<seed>/ (tag <backbone>_{mix|nomix})
"""
import paths
import argparse, glob, json, os, time
import numpy as np
import pandas as pd

HERE = str(paths.WORK)      # results/ is written under the working directory
CACHE = str(paths.CACHE)
ACTIVE = np.r_[6:32, 33:59]          # 52 active bins after fftshift (DC = 32)
SKIP = set()   # all 56 classes reported
MODEL_ROOT = os.environ.get('ICOT_V2_MODELS', str(paths.RUNS / 'icot_v2_models'))
NUTR = ['carb', 'fat', 'protein']
LEVELS = ['L1', 'L2', 'L3']


def load(input_mode):
    # 'cal' = the system's per-capture gain normalization (calib1), absolute level kept.
    # 'raw'/'cmr' = calib0; 'cmr' removes each capture's mean level, which makes it
    # identical under calib0 and calib1 (gain normalization is a per-capture scalar).
    d = np.load(f'{CACHE}/arrays_calib{1 if input_mode == "cal" else 0}.npz')
    X = 20 * np.log10(np.clip(d['X'][:, :, ACTIVE], 1e-6, None)).astype(np.float32)   # (N, 11, 52) dB
    if input_mode == 'cmr':
        X = X - X.mean(axis=(1, 2), keepdims=True)
    names, y = d['names'].astype(str), d['y'].astype(np.float32)
    aud = pd.read_csv(paths.AUDIT).set_index('class')
    C = {}
    for L in LEVELS:
        vocab = sorted(aud.loc[np.unique(names), L].astype(str).unique())   # classes present only
        idx = {v: i for i, v in enumerate(vocab)}
        lab = np.array([idx[str(aud.loc[n, L])] for n in names])
        C[L] = np.eye(len(vocab), dtype=np.float32)[lab]
    return X, names, y, C


def build(n_lv, canon, d=96, layers=3, heads=4, drop=0.1):
    import tensorflow as tf
    from tensorflow.keras import layers as K
    inp = K.Input((11, 52), name='cfr_db')
    x = K.Reshape((44, 13))(K.Reshape((11, 4, 13))(inp))
    x = K.Dense(d, name='patch_embedding')(x)
    x = _posadd()(44, d, name='pos_embedding')(x)
    for i in range(layers):
        h = K.LayerNormalization()(x)
        h = K.MultiHeadAttention(heads, d // heads, dropout=drop)(h, h)
        x = x + K.Dropout(drop)(h)
        h = K.LayerNormalization()(x)
        h = K.Dense(2 * d, activation='gelu')(h)
        x = x + K.Dropout(drop)(K.Dense(d)(h))
    pooled = K.GlobalAveragePooling1D(name='global_avg_pool')(K.LayerNormalization()(x))
    outs, feats = {}, [pooled]
    if canon:
        for L, n in zip(LEVELS, n_lv):
            p = K.Dense(n, activation='softmax', name=f'{L}_pred')(pooled)
            outs[f'{L}_pred'] = p
            feats.append(K.Dense(16, name=f'{L}_embedding')(p))
    h = K.Concatenate(name='canonical_conditioning')(feats) if len(feats) > 1 else pooled
    h = K.Dropout(drop)(K.Dense(128, activation='gelu', name='nutrient_dense1')(h))
    h = K.Dense(64, activation='gelu', name='nutrient_dense2')(h)
    outs['nutr'] = K.Dense(3, name='nutr')(h)
    return tf.keras.Model(inp, outs)


def _posadd():
    import tensorflow as tf

    class PosAdd(tf.keras.layers.Layer):
        def __init__(self, n, d, **kw):
            super().__init__(**kw); self.n, self.d = n, d
        def build(self, _):
            self.p = self.add_weight(name='pos', shape=(1, self.n, self.d),
                                     initializer=tf.keras.initializers.RandomNormal(stddev=0.02))
        def call(self, x):
            return x + self.p
    return PosAdd


def build_swap(backbone, n_lv):
    """Ablation network `backbone` (A0, A1, A8, D_mlp, D_cnn), parameter-matched as in ablation.py."""
    import ablation as E1
    n_lab = dict(zip(LEVELS, n_lv))
    v = E1.VARIANTS[backbone]
    return E1.build(v, n_lab, E1.matched_width(backbone, n_lab)), bool(v['ce'])


def train_member(Xtr, ytr, Ctr, gtr, Xva, yva, cfg, seed, log, backbone='icot', musd=None):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    canon, mix = cfg in ('full', 'nomix', 'linmix'), cfg in ('full', 'nocanon', 'linmix')
    n_lv = [Ctr[L].shape[1] for L in LEVELS]
    if backbone == 'icot':
        model = build(n_lv, canon)
    else:
        model, canon = build_swap(backbone, n_lv)   # canon = CE on L1-L3 (A1 only)
        tf.keras.utils.set_random_seed(seed)        # matched_width builds probe models
    opt = tf.keras.optimizers.Adam(1e-3)
    losses = {'nutr': 'mae'}; weights = {'nutr': 1.0}
    if canon:
        for L in LEVELS:
            losses[f'{L}_pred'] = 'categorical_crossentropy'; weights[f'{L}_pred'] = 0.3
    model.compile(opt, loss=losses, loss_weights=weights)
    classes = np.unique(gtr)
    by_c = {c: np.where(gtr == c)[0] for c in classes}
    best, best_w, bad, lr_bad, hist = np.inf, None, 0, 0, []
    for ep in range(250):
        idx = np.concatenate([rng.choice(by_c[c], 160, replace=len(by_c[c]) < 160) for c in classes])
        rng.shuffle(idx)
        xb, yb = Xtr[idx].copy(), ytr[idx].copy()
        cb = {L: Ctr[L][idx].copy() for L in LEVELS}
        if mix:
            perm = rng.permutation(len(idx))
            lam = rng.beta(0.4, 0.4, size=(len(idx), 1)).astype(np.float32)
            if cfg == 'linmix':   # control: blend linear magnitudes instead of dB
                mu, sd = musd
                a = 10 ** ((xb * sd + mu) / 20)
                a = lam[:, :, None] * a + (1 - lam[:, :, None]) * a[perm]
                xb = ((20 * np.log10(a) - mu) / sd).astype(np.float32)
            else:
                xb = lam[:, :, None] * xb + (1 - lam[:, :, None]) * xb[perm]
            yb = lam * yb + (1 - lam) * yb[perm]
            cb = {L: lam * v + (1 - lam) * v[perm] for L, v in cb.items()}
        tgt = {'nutr': yb} | ({f'{L}_pred': cb[L] for L in LEVELS} if canon else {})
        model.fit(xb, tgt, batch_size=256, epochs=1, verbose=0, shuffle=False)
        pv = model.predict(Xva, batch_size=2048, verbose=0)['nutr']
        v = float(np.abs(pv - yva).mean()); hist.append(v)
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
    return model, best, hist


def run_fold(k, X, names, y, C, cfg, members, seed, outdir, backbone='icot'):
    classes = np.unique(names)
    c = classes[k]
    path = f'{outdir}/fold_{k:02d}_{c}.npz'
    if os.path.exists(path):
        print(f'skip {c} (done)'); return
    t0 = time.time()
    te = names == c; tr = ~te
    mu = X[tr].mean(0, keepdims=True); sd = X[tr].std(0, keepdims=True) + 1e-6
    Z = (X - mu) / sd
    train_classes = np.unique(names[tr])
    rng = np.random.default_rng(1000 + k)
    groups = np.array_split(rng.permutation(train_classes), max(members, 1) * 3)[:members]
    preds, vals = [], []
    log = lambda s: print(s, flush=True)
    log(f'[fold {k} {c}] {backbone} {cfg}: {tr.sum()} train captures, {te.sum()} test')
    mdir = f'{MODEL_ROOT}/{os.path.basename(outdir)}'
    os.makedirs(mdir, exist_ok=True)
    for m, vg in enumerate(groups):
        va = np.isin(names, vg) & tr
        fit = tr & ~va
        # cap validation at 300 captures per held-out training class (speed only)
        vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vg])
        model, v, h = train_member(Z[fit], y[fit], {L: C[L][fit] for L in LEVELS}, names[fit],
                                   Z[vidx], y[vidx], cfg, seed * 100 + m, log, backbone, (mu, sd))
        model.save_weights(f'{mdir}/fold_{k:02d}_{c}_m{m}.weights.h5')
        preds.append(model.predict(Z[te], batch_size=2048, verbose=0)['nutr'])
        vals.append(v)
    P = np.mean(preds, 0)
    np.savez(path, cls=c, y=y[te], pred=P, mu=mu, sd=sd, member_preds=np.stack(preds), val_mae=np.array(vals),
             val_groups=np.array([','.join(g) for g in groups]))
    log(f'[fold {k} {c}] test MAE {np.abs(P - y[te]).mean():.3f} ({time.time() - t0:.0f} s)')


def summarize(root):
    out = {}
    for d in sorted(glob.glob(f'{root}/*/')):
        rows = []
        for f in sorted(glob.glob(f'{d}/fold_*.npz')):
            z = np.load(f, allow_pickle=True)
            e = np.abs(z['pred'] - z['y'])
            rows.append({'class': str(z['cls']), 'n': len(e), 'mae': e.mean(),
                         **{f'mae_{t}': e[:, j].mean() for j, t in enumerate(NUTR)}})
        df = pd.DataFrame(rows)
        if df.empty: continue
        df.to_csv(f'{d}/per_class.csv', index=False)
        r = df[~df['class'].isin(SKIP)]
        w = r['n'] / r['n'].sum()
        s = {'folds_done': len(df), 'n_reported': len(r),
             'mae_per_sample': float((r['mae'] * w).sum()), 'mae_macro': float(r['mae'].mean()),
             **{f'mae_{t}_per_sample': float((r[f'mae_{t}'] * w).sum()) for t in NUTR}}
        out[os.path.basename(d.rstrip('/'))] = s
        print(f"{os.path.basename(d.rstrip('/')):22s} folds {s['folds_done']:2d}  per-sample {s['mae_per_sample']:.3f}  "
              f"macro {s['mae_macro']:.3f}  carb {s['mae_carb_per_sample']:.3f}")
    json.dump(out, open(f'{root}/summary.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='full', choices=['full', 'nocanon', 'nomix', 'linmix'])
    ap.add_argument('--input', default='cal', choices=['raw', 'cmr', 'cal'])   # paper: cal
    ap.add_argument('--folds', default='0-55')
    ap.add_argument('--members', type=int, default=3)
    ap.add_argument('--backbone', default='icot', choices=['icot', 'A0', 'A1', 'A8', 'D_mlp', 'D_cnn'])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'icot_rf'))
    ap.add_argument('--summarize')
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    X, names, y, C = load(a.input)
    tag = a.config if a.backbone == 'icot' else f"{a.backbone}_{'nomix' if a.config == 'nomix' else 'mix'}"
    outdir = f'{a.out}/{tag}_{a.input}_s{a.seed}'
    os.makedirs(outdir, exist_ok=True)
    lo, _, hi = a.folds.partition('-')
    for k in range(int(lo), int(hi or lo) + 1):
        run_fold(k, X, names, y, C, a.config, a.members, a.seed, outdir, a.backbone)


if __name__ == '__main__':
    main()
