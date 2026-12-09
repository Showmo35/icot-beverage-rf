"""Inference cost of the ICOT models (Sec. VI-E).

Per model: parameters, analytic multiply-accumulates (MACs) per inference, single-thread
CPU latency at batch 1 (Keras graph, TFLite float32, TFLite int8 dynamic range), and TFLite
file sizes. Single-thread latency is a proxy for an embedded board. With --acc, int8
accuracy: the ablation A2 LOCO fold models (seed 1) are converted to int8 and their test MAE
is compared with float32 on every fold.

Models:
  icot_orig     single ICOT network (704 per-cell tokens, d = 256, 4 layers)
  icot_compact  compact encoder (ablation A2: 44 patch tokens, d = 96, 3 layers)
  phys_models   ICOT-phys network (compact encoder + physics branch)
  phys_gbm      33 physics features + 3 HistGradientBoosting regressors
ICOT-ens = 3 compact encoders + phys_gbm.
Usage: python edge_cost.py [--acc]      Output: results/edge_cost.csv, results/i3_int8_acc.csv
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse, glob, sys, tempfile, time
import numpy as np
import pandas as pd
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

import paths
RES = str(paths.RESULTS)


def macs(model):
    """Analytic MACs of Dense, Conv2D and MultiHeadAttention layers (nested models included)."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            total += macs(layer); continue
        out = layer.output_shape
        if isinstance(layer, tf.keras.layers.MultiHeadAttention):
            T, d = out[1], out[-1]
            inner = layer._num_heads * layer._key_dim
            total += 3 * T * d * inner + T * inner * d + 2 * T * T * inner
        elif isinstance(layer, (tf.keras.layers.Dense, tf.keras.layers.Conv2D)):
            total += int(np.prod(out[1:-1])) * int(np.prod(layer.kernel.shape))
    return int(total)


def keras_latency(model, xs, n=200):
    f = tf.function(lambda *a: model(list(a) if len(a) > 1 else a[0], training=False))
    xs = [tf.constant(x) for x in xs]
    for _ in range(20): f(*xs)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); f(*xs); t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


def tflite(model, int8):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]          # int8 weights, dynamic-range activations
    return conv.convert()


def tflite_run(blob, xs, n=200, timing=True):
    """Single-thread TFLite call through the signature runner (outputs keyed by the Keras output names)."""
    it = tf.lite.Interpreter(model_content=blob, num_threads=1)
    run = it.get_signature_runner()
    keys = sorted(run.get_input_details())          # input names sort in the same order as xs below
    call = lambda arrs: run(**{k: a.astype(np.float32) for k, a in zip(keys, arrs)})
    if not timing:
        return call
    for _ in range(20): call(xs)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); call(xs); t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


def models():
    from icot_model import build_icot_with_canonical_supervision
    import ablation as E1, phys_models as V21
    n_lab = {'L1': 10, 'L2': 6, 'L3': 3, 'cls': 56}
    rng = np.random.default_rng(0)
    yield 'icot_orig', build_icot_with_canonical_supervision(n_l0=1, n_l1=10, n_l2=6, n_l3=3, n_nutrients=3, d_model=256,
                                                             d_canonical_embed=16, n_heads=8, n_layers=4, ff_dim=1024,
                                                             dropout=0.3), [rng.normal(size=(1, 11, 64)).astype(np.float32)]
    yield 'icot_compact', E1.build(E1.VARIANTS['A2'], n_lab), [rng.normal(size=(1, 11, 52)).astype(np.float32)]
    yield 'phys_models', V21.build([10, 6, 3]), [rng.normal(size=(1, 11, 52)).astype(np.float32),
                                              rng.normal(size=(1, 33)).astype(np.float32)]


def gbm_latency():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from phys_models import phys
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 11, 52)).astype(np.float32); y = rng.normal(size=(5000, 3))
    F = phys(X)
    ms = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(F, y[:, j]) for j in range(3)]
    x = X[:1]
    for _ in range(20): [m.predict(phys(x)) for m in ms]
    t = []
    for _ in range(200):
        t0 = time.perf_counter(); f = phys(x); [m.predict(f) for m in ms]; t.append(time.perf_counter() - t0)
    with tempfile.NamedTemporaryFile(suffix='.pkl') as fh:
        import pickle; pickle.dump(ms, fh); fh.flush(); size = os.path.getsize(fh.name)
    return 1000 * float(np.median(t)), size


def int8_accuracy():
    import ablation as E1, splits as S
    from icot_rf import load, LEVELS
    X, names, y, C = load('cal')
    n_lab = {L: C[L].shape[1] for L in LEVELS} | {'cls': len(np.unique(names))}
    rows = []
    for tag, te, _ in S.folds('loco', names):
        w = f'{E1.MODEL_ROOT}/A2/loco/fold_{tag}_s1.weights.h5'
        if not os.path.exists(w):
            continue
        tr = ~te
        mu = X[tr].mean(0, keepdims=True); sd = X[tr].std(0, keepdims=True) + 1e-6
        Z = ((X[te] - mu) / sd).astype(np.float32)
        m = E1.build(E1.VARIANTS['A2'], n_lab); m.load_weights(w)
        pf = m.predict(Z, batch_size=2048, verbose=0)['nutr']
        call = tflite_run(tflite(m, True), None, timing=False)
        pq = [call([Z[i:i + 1]])['nutr'][0] for i in range(len(Z))]
        pq = np.array(pq)
        rows.append({'fold': tag, 'n': int(te.sum()), 'mae_float': float(np.abs(pf - y[te]).mean()),
                     'mae_int8': float(np.abs(pq - y[te]).mean())})
        print(rows[-1], flush=True)
        tf.keras.backend.clear_session()
    df = pd.DataFrame(rows)
    df.to_csv(f'{RES}/i3_int8_acc.csv', index=False)
    r = df[~df['fold'].str.endswith('chocolate_milk')]   # not reported
    w = r['n'] / r['n'].sum()
    print(f"int8 vs float (A2, seed 1, {len(r)} folds): per-sample {float((r['mae_int8'] * w).sum()):.4f} vs "
          f"{float((r['mae_float'] * w).sum()):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--acc', action='store_true')
    a = ap.parse_args()
    rows = []
    for name, m, xs in models():
        f32, i8 = tflite(m, False), tflite(m, True)
        r = {'model': name, 'params': m.count_params(), 'macs': macs(m),
             'keras_ms': keras_latency(m, xs), 'tflite_f32_ms': tflite_run(f32, xs), 'tflite_int8_ms': tflite_run(i8, xs),
             'tflite_f32_kb': len(f32) / 1024, 'tflite_int8_kb': len(i8) / 1024}
        rows.append(r); print(r, flush=True)
        tf.keras.backend.clear_session()
    ms, size = gbm_latency()
    rows.append({'model': 'phys_gbm', 'params': None, 'macs': None, 'keras_ms': None, 'tflite_f32_ms': None,
                 'tflite_int8_ms': None, 'tflite_f32_kb': None, 'tflite_int8_kb': None, 'sklearn_ms': ms,
                 'pickle_kb': size / 1024})
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{RES}/edge_cost.csv', index=False)
    if a.acc:
        int8_accuracy()


if __name__ == '__main__':
    main()
