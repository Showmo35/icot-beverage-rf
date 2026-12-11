"""Factorial ablation on the compact ICOT encoder (Sec. VI-B; T3 panel = Fig. 6b, fig_ablation.py;
full table S-X for reference only).

One LOCO fold of the original ICOT encoder takes about 2.3 GPU-hours, so the multi-seed
ablation over four splits uses the compact encoder of icot_rf.py (44 patch tokens, d = 96,
3 layers), which trains a fold in minutes on CPU.

Variants (L0 is constant, so the canonical embeddings are 3 x 16):
  A0  vanilla                         no auxiliary loss, regressor sees h
  A1  auxiliary only                  L1-L3 cross-entropy on h, regressor sees h only
  A2  ICOT                            L1-L3 CE, regressor sees h + 3 x 16 soft embeddings
  A3  FiLM                            L1-L3 CE, the same embeddings drive FiLM on h
  A4  unsupervised branch             A2 architecture, no CE loss
  A5  flat label                      one 56-way class head (CE), 48-d embedding, concat
  A6  permuted hierarchy              A2 with class -> (L1, L2, L3) tuples permuted across classes
  A7_noL1/noL2/noL3  drop one level   A2 with two of the three levels
  A8  wide vanilla                    A0 with a wider regressor, matched to A2's parameters
  D_cnn, D_mlp                        2D CNN / MLP on the 11 x 52 grid, matched to A2's parameters
Common schedule: dB input on the 52 active bins, per-feature standardization from training
captures, Adam 1e-3, MAE + 0.3 CE per head, 160 captures per class per epoch, no mixing, early
stopping on held-out training classes (OOD splits) or on the pre-test block (block ID), LR
halved after 8 bad epochs, stop after 25, best weights restored, at most 250 epochs.

Usage:
  python ablation.py --group core --index I       (I -> split/fold via splits.global_fold)
  python ablation.py --params                      (parameter table)
  python ablation.py --summarize
Groups: core = A0 A1 A2 A3 A8 (5 seeds); rest = A4 A5 A6 A7_* D_cnn D_mlp (3 seeds).
"""
import paths
import argparse, glob, json, os, time
import numpy as np
import pandas as pd
from icot_rf import load, LEVELS, NUTR, SKIP, HERE, _posadd
import splits as S

OUT = os.environ.get('ICOT_E1_OUT', os.path.join(HERE, 'results', 'e1'))
MODEL_ROOT = os.environ.get('ICOT_E1_MODELS', str(paths.RUNS / 'e1_models'))
CACHE = str(paths.CACHE)
D = 96

VARIANTS = {
    'A0': dict(ce=[], cond=None),
    'A1': dict(ce=LEVELS, cond=None),
    'A2': dict(ce=LEVELS, cond='concat'),
    'A3': dict(ce=LEVELS, cond='film'),
    'A8': dict(ce=[], cond=None, wide=True),
    'A4': dict(ce=[], heads=LEVELS, cond='concat'),
    'A5': dict(ce=['cls'], cond='concat'),
    'A6': dict(ce=LEVELS, cond='concat', perm=True),
    'A7_noL1': dict(ce=['L2', 'L3'], cond='concat'),
    'A7_noL2': dict(ce=['L1', 'L3'], cond='concat'),
    'A7_noL3': dict(ce=['L1', 'L2'], cond='concat'),
    'D_cnn': dict(ce=[], cond=None, arch='cnn'),
    'D_mlp': dict(ce=[], cond=None, arch='mlp'),
}
GROUPS = {'core': (['A0', 'A1', 'A2', 'A3', 'A8'], 5),
          'rest': (['A4', 'A5', 'A6', 'A7_noL1', 'A7_noL2', 'A7_noL3', 'D_cnn', 'D_mlp'], 3)}


# ---------------------------------------------------------------- models
def _encoder(inp, d=D, layers=3, heads=4, drop=0.1):
    from tensorflow.keras import layers as K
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
    return K.GlobalAveragePooling1D(name='global_avg_pool')(K.LayerNormalization()(x))


def _cnn(inp, c):
    from tensorflow.keras import layers as K
    x = K.Reshape((11, 52, 1))(inp)
    for i, ch in enumerate((c, c, 2 * c, 2 * c, 4 * c)):
        x = K.Conv2D(ch, 3, padding='same', activation='gelu')(x)
        if i in (1, 3):
            x = K.MaxPooling2D((1, 2))(x)
    return K.GlobalAveragePooling2D(name='global_avg_pool')(x)


def _mlp(inp, w, drop=0.1):
    from tensorflow.keras import layers as K
    x = K.Flatten()(inp)
    x = K.Dropout(drop)(K.Dense(w, activation='gelu')(x))
    return K.Dense(w, activation='gelu', name='global_avg_pool')(x)


def build(v, n_lab, width=None, drop=0.1):
    import tensorflow as tf
    from tensorflow.keras import layers as K
    inp = K.Input((11, 52), name='cfr_db')
    arch = v.get('arch', 'tf')
    h0 = _encoder(inp) if arch == 'tf' else _cnn(inp, width) if arch == 'cnn' else _mlp(inp, width)
    outs, embs = {}, []
    for L in v.get('heads', v['ce']):
        p = K.Dense(n_lab[L], activation='softmax', name=f'{L}_pred')(h0)
        if L in v['ce']:
            outs[f'{L}_pred'] = p
        embs.append(K.Dense(48 if L == 'cls' else 16, name=f'{L}_embedding')(p))
    e = (K.Concatenate()(embs) if len(embs) > 1 else embs[0]) if embs else None
    if v['cond'] == 'concat':
        h = K.Concatenate(name='canonical_conditioning')([h0, e])
    elif v['cond'] == 'film':
        dim = h0.shape[-1]
        gamma = K.Dense(dim, bias_initializer='ones', name='film_gamma')(e)
        beta = K.Dense(dim, name='film_beta')(e)
        h = K.Add(name='film')([K.Multiply()([h0, gamma]), beta])
    else:
        h = h0
    w1 = width if v.get('wide') else 128
    h = K.Dropout(drop)(K.Dense(w1, activation='gelu', name='nutrient_dense1')(h))
    h = K.Dense(64, activation='gelu', name='nutrient_dense2')(h)
    outs['nutr'] = K.Dense(3, name='nutr')(h)
    return tf.keras.Model(inp, outs)


def matched_width(name, n_lab, cache={}):
    """Width that brings A8 / D_cnn / D_mlp closest to A2's parameter count."""
    v = VARIANTS[name]
    if not (v.get('wide') or v.get('arch')):
        return None
    if name in cache:
        return cache[name]
    target = build(VARIANTS['A2'], n_lab).count_params()
    grid = {'A8': range(128, 1025, 4), 'D_cnn': range(8, 161, 2), 'D_mlp': range(32, 1025, 8)}[name]
    lo, hi = 0, len(grid) - 1                     # parameters grow with width: bisect
    while lo < hi:
        mid = (lo + hi) // 2
        if build(v, n_lab, grid[mid]).count_params() < target: lo = mid + 1
        else: hi = mid
    cands = [grid[i] for i in {max(lo - 1, 0), lo}]
    cache[name] = min(cands, key=lambda w: abs(build(v, n_lab, w).count_params() - target))
    return cache[name]


# ---------------------------------------------------------------- data
def labels(names, C, perm_seed=None):
    """Canonical one-hots per level, a 56-way class one-hot, and optionally the
    A6 permutation (each class takes another class's whole L1-L3 tuple)."""
    classes = np.unique(names)
    ci = np.searchsorted(classes, names)
    lab = dict(C)
    lab['cls'] = np.eye(len(classes), dtype=np.float32)[ci]
    if perm_seed is not None:
        first = np.array([np.where(names == c)[0][0] for c in classes])
        p = np.random.default_rng(perm_seed).permutation(len(classes))
        lab = {L: C[L][first][p][ci] for L in LEVELS} | {'cls': lab['cls']}
    return lab


# ---------------------------------------------------------------- training
def train(v, width, Ztr, ytr, labtr, gtr, Zva, yva, seed, max_ep, n_lab, log):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(v, n_lab, width)
    opt = tf.keras.optimizers.Adam(1e-3)
    losses = {'nutr': 'mae'} | {f'{L}_pred': 'categorical_crossentropy' for L in v['ce']}
    weights = {'nutr': 1.0} | {f'{L}_pred': 0.3 for L in v['ce']}
    model.compile(opt, loss=losses, loss_weights=weights)
    by_c = {c: np.where(gtr == c)[0] for c in np.unique(gtr)}
    best, best_w, bad, lr_bad, hist = np.inf, None, 0, 0, []
    for ep in range(max_ep):
        idx = np.concatenate([rng.choice(ix, 160, replace=len(ix) < 160) for ix in by_c.values()])
        rng.shuffle(idx)
        tgt = {'nutr': ytr[idx]} | {f'{L}_pred': labtr[L][idx] for L in v['ce']}
        model.fit(Ztr[idx], tgt, batch_size=256, epochs=1, verbose=0, shuffle=False)
        pv = model.predict(Zva, batch_size=2048, verbose=0)['nutr']
        e = float(np.abs(pv - yva).mean()); hist.append(e)
        if e < best - 1e-4:
            best, best_w, bad, lr_bad = e, model.get_weights(), 0, 0
        else:
            bad += 1; lr_bad += 1
            if lr_bad >= 8:
                opt.learning_rate.assign(opt.learning_rate * 0.5); lr_bad = 0
            if bad >= 25:
                break
    model.set_weights(best_w)
    return model, best, int(np.argmin(hist)) + 1, len(hist)


def run(group, gi, max_ep, seeds_override=None):
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    log = lambda s: print(s, flush=True)
    split, k = S.global_fold(gi)
    X, names, y, C = load('cal')
    fns = np.load(f'{CACHE}/arrays_calib1.npz')['filenames'].astype(str)
    tag, te, va_block = S.folds(split, names, fns)[k]
    tr = ~te
    mu = X[tr].mean(0, keepdims=True); sd = X[tr].std(0, keepdims=True) + 1e-6
    Z = (X - mu) / sd
    n_lab = {L: C[L].shape[1] for L in LEVELS} | {'cls': len(np.unique(names))}
    variants, n_seeds = GROUPS[group]
    log(f'[{split} {tag}] group {group}: {tr.sum()} train, {te.sum()} test captures; '
        f'test classes {sorted(set(names[te]))[:6]}{"..." if len(set(names[te])) > 6 else ""}')
    for seed in range(1, (seeds_override or n_seeds) + 1):
        rng = np.random.default_rng(1000 * gi + seed)
        if va_block is not None:                                 # idblock: pre-test block
            fit, vidx, vcls = tr & ~va_block, np.where(va_block)[0], ['pre-test block']
        else:                                                    # OOD: held-out training classes
            tcls = np.unique(names[tr])
            vcls = list(rng.permutation(tcls)[:int(np.ceil(len(tcls) / 6))])
            va = np.isin(names, vcls) & tr
            fit = tr & ~va
            vidx = np.concatenate([rng.permutation(np.where(va & (names == g))[0])[:300] for g in vcls])
        for name in variants:
            v = VARIANTS[name]
            odir = f'{OUT}/{name}/{split}'; mdir = f'{MODEL_ROOT}/{name}/{split}'
            path = f'{odir}/fold_{tag}_s{seed}.npz'
            if os.path.exists(path):
                log(f'  skip {name} s{seed} (done)'); continue
            os.makedirs(odir, exist_ok=True); os.makedirs(mdir, exist_ok=True)
            t0 = time.time()
            lab = labels(names, C, perm_seed=(777 + seed) if v.get('perm') else None)
            width = matched_width(name, n_lab)
            model, vbest, bep, nep = train(v, width, Z[fit], y[fit], {L: lab[L][fit] for L in lab}, names[fit],
                                           Z[vidx], y[vidx], 100 * gi + seed, max_ep, n_lab, log)
            out = model.predict(Z[te], batch_size=2048, verbose=0)
            model.save_weights(f'{mdir}/fold_{tag}_s{seed}.weights.h5')
            probs = {f'prob_{L}': out[f'{L}_pred'] for L in v['ce']}
            true = {f'true_{L}': lab[L][te].argmax(1) for L in v['ce']}
            np.savez(path, names=names[te], y=y[te], pred=out['nutr'], val_mae=vbest, best_epoch=bep,
                     epochs=nep, n_params=model.count_params(), width=-1 if width is None else width,
                     val_classes=np.array(vcls), seconds=time.time() - t0, **probs, **true)
            log(f'  {name:8s} s{seed}: test MAE {np.abs(out["nutr"] - y[te]).mean():.3f}  val {vbest:.3f} '
                f'(epoch {bep}/{nep}, {model.count_params()} params, {time.time() - t0:.0f} s)')
            tf.keras.backend.clear_session()


# ---------------------------------------------------------------- reporting
def summarize():
    rows, table = [], []
    for vdir in sorted(glob.glob(f'{OUT}/*/*/')):
        name, split = vdir.rstrip('/').split('/')[-2:]
        files = sorted(glob.glob(f'{vdir}/fold_*_s*.npz'))
        if not files: continue
        recs = []
        for f in files:
            z = np.load(f, allow_pickle=True)
            seed = int(f.rsplit('_s', 1)[1].split('.')[0])
            e = np.abs(z['pred'] - z['y'])
            for c in np.unique(z['names']):
                m = z['names'] == c
                recs.append({'seed': seed, 'class': c, 'n': int(m.sum()), 'mae': e[m].mean(),
                             **{f'mae_{t}': e[m, j].mean() for j, t in enumerate(NUTR)},
                             'n_params': int(z['n_params'])})
        df = pd.DataFrame(recs)
        pc = df.groupby('class').agg(n=('n', 'first'), mae=('mae', 'mean'), mae_seed_sd=('mae', 'std'),
                                     n_seeds=('seed', 'nunique'),
                                     **{f'mae_{t}': (f'mae_{t}', 'mean') for t in NUTR}).reset_index()
        pc.to_csv(f'{vdir}/per_class.csv', index=False)
        r = df[~df['class'].isin(SKIP)]
        per_seed = r.groupby('seed').apply(lambda g: pd.Series({
            'ps': (g['mae'] * g['n']).sum() / g['n'].sum(), 'macro': g['mae'].mean(), 'k': len(g)}))
        full = per_seed[per_seed['k'] == per_seed['k'].max()]
        table.append({'variant': name, 'split': split, 'classes': int(per_seed['k'].max()),
                      'seeds_complete': len(full), 'n_params': int(df['n_params'].iloc[0]),
                      'mae_per_sample': full['ps'].mean(), 'seed_sd': full['ps'].std(),
                      'mae_macro': full['macro'].mean()})
    t = pd.DataFrame(table).sort_values(['split', 'mae_per_sample'])
    t.to_csv(f'{OUT}/summary.csv', index=False)
    pd.set_option('display.width', 200)
    print(t.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=list(GROUPS))
    ap.add_argument('--index', type=int)
    ap.add_argument('--max-epochs', type=int, default=250)
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--params', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    if a.params:
        _, names, _, C = load('cal')
        n_lab = {L: C[L].shape[1] for L in LEVELS} | {'cls': len(np.unique(names))}
        for name, v in VARIANTS.items():
            w = matched_width(name, n_lab)
            print(f'{name:8s} params {build(v, n_lab, w).count_params():7d}  width {w}', flush=True)
        return
    run(a.group, a.index, a.max_epochs, a.seeds)


if __name__ == '__main__':
    main()
