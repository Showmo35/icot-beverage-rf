"""Interventions on the canonical pathway of the single ICOT network. Not used in the paper
(single network removed in the revision; Table IV now reports ICOT-RF, see rf_interventions_nested.py).

For each held-out class c (LOCO fold model trained without c), on c's captures:
  orig          model prediction
  shuffle_in    canonical embedding permuted within class c (near-identical vectors, so
                this test cannot move the error)
  shuffle_x     each capture gets the embedding of a random capture from another class,
                computed by the same fold model
  constant      embedding replaced by the mean embedding over training captures
  oracle        predicted L0-L3 distributions replaced by c's true one-hot tuple
  cf_L3 / cf_L2 counterfactual flips of L3 (sucrose <-> none) and L2 (milk <-> none);
                signed nutrient shifts, reported for completeness
Also per class: canonical accuracy per level, full-tuple accuracy, and whether c's tuple
occurs in training.

Usage: python interventions.py --run single_network [--shard k --nshards K]
       python interventions.py --run single_network --merge
Output: results/e2_<run>_per_class.csv, results/e2_<run>_summary.json
"""
import paths
import argparse, glob, json, os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from icot_model import build_icot_with_canonical_supervision
from icot_data import load_all_data_with_canonical

RUNS = str(paths.RUNS)
RES = str(paths.RESULTS)
SKIP = set()   # all 56 classes reported
EMB = 16


def heads(m):
    g = Model(m.input, m.get_layer('global_avg_pool').output)
    probs = Model(m.input, [m.get_layer(f'l{i}_pred').output for i in range(4)])
    emb_layers = [m.get_layer(f'l{i}_embedding') for i in range(4)]
    def embed(P):
        return np.concatenate([emb_layers[i](P[i]).numpy() for i in range(4)], 1)
    def head(z, e):
        h = m.get_layer('nutrient_dense1')(np.concatenate([z, e], 1))
        h = m.get_layer('nutrient_dense2')(h)
        return m.get_layer('nutrient_output')(h).numpy()
    return g, probs, embed, head


def onehot(idx, n, rows):
    P = np.zeros((rows, n), np.float32); P[:, idx] = 1; return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True)
    ap.add_argument('--n_train_ref', type=int, default=3000)
    ap.add_argument('--shard', type=int, default=0)      # process classes shard::nshards (parallel jobs)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--merge', action='store_true')       # combine shard files, write the per-class CSV + summary
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.merge:
        for run in a.run:
            fs = sorted(glob.glob(f'{RES}/e2_{run}_shard*.json'))
            rows = sorted((r_ for f in fs for r_ in json.load(open(f))), key=lambda r_: r_['class'])
            print(f'{run}: {len(fs)} shard files, {len(rows)} classes')
            summarize(run, rows)
        return
    calib = os.environ.get('ICOT_USE_CALIBRATION', '1') == '1'
    r = load_all_data_with_canonical('Data_Folder', embedding_dim=EMB, test_size=0.2, random_state=42,
                                     use_ingredient_aware=True, use_calibration=calib)
    Xtr, Xte, ytr, yte, ntr, nte, ctr, cte, meta = r
    X = np.concatenate([Xtr, Xte]); Y = np.concatenate([ytr, yte]); N = np.concatenate([ntr, nte]).astype(str)
    L = np.stack([np.concatenate([ctr[f'l{i}'], cte[f'l{i}']]) for i in range(4)], 1)   # (n, 4) int labels
    nl = [meta[f'n_l{i}'] for i in range(4)]
    inv = [{v: k for k, v in meta[f'l{i}_to_idx'].items()} if f'l{i}_to_idx' in meta else None for i in range(4)]
    tuple_of = {c: tuple(L[N == c][0]) for c in np.unique(N)}
    for run in a.run:
        rows = []
        dirs = sorted(glob.glob(f'{RUNS}/{run}/loco/*/'))
        for ci, d in list(enumerate(dirs))[a.shard::a.nshards]:
            rng = np.random.RandomState(ci)               # per-class seed: identical under any sharding
            c = os.path.basename(d.rstrip('/'))
            w = glob.glob(os.path.join(d, 'model_*.h5'))
            if not w or c not in tuple_of:
                continue
            m = build_icot_with_canonical_supervision(n_l0=nl[0], n_l1=nl[1], n_l2=nl[2], n_l3=nl[3], n_nutrients=3,
                                                      d_model=256, d_canonical_embed=EMB, n_heads=8, n_layers=4,
                                                      ff_dim=1024, dropout=0.3)
            _ = m(X[:1]); m.load_weights(w[0])
            g, probs, embed, head = heads(m)
            te = N == c; Xc, Yc = X[te], Y[te]
            z = g.predict(Xc, verbose=0, batch_size=512)
            P = [p for p in probs.predict(Xc, verbose=0, batch_size=512)]
            e = embed(P)
            out = {'orig': head(z, e)}
            out['shuffle_in'] = head(z, e[rng.permutation(len(e))])
            others = np.where(~te)[0]
            pick = rng.choice(others, size=min(len(others), max(len(Xc), a.n_train_ref)), replace=False)
            Po = [p for p in probs.predict(X[pick], verbose=0, batch_size=512)]
            eo = embed(Po)
            out['shuffle_x'] = head(z, eo[rng.randint(0, len(eo), len(Xc))])
            out['constant'] = head(z, np.repeat(eo.mean(0, keepdims=True), len(Xc), 0))
            t = tuple_of[c]
            Por = [onehot(t[i], nl[i], len(Xc)) for i in range(4)]
            out['oracle'] = head(z, embed(Por))
            # counterfactuals on the oracle tuple (needs label names)
            cf = {}
            if inv[3] is not None and inv[2] is not None:
                l3 = inv[3][t[3]]
                if l3 in ('sugar', 'none'):
                    alt = meta['l3_to_idx']['none' if l3 == 'sugar' else 'sugar']
                    Pc = list(Por); Pc[3] = onehot(alt, nl[3], len(Xc)); cf['cf_L3'] = head(z, embed(Pc))
                l2 = inv[2][t[2]]
                tgt = 'none' if l2.startswith('milk') else ('milk2' if l2 == 'none' else None)
                if tgt and tgt in meta['l2_to_idx']:
                    Pc = list(Por); Pc[2] = onehot(meta['l2_to_idx'][tgt], nl[2], len(Xc)); cf['cf_L2'] = head(z, embed(Pc))
            row = {'class': c, 'n': int(te.sum()),
                   'tuple_seen_in_train': int(any(tuple_of[o] == t for o in tuple_of if o != c))}
            pred_lv = np.stack([P[i].argmax(1) for i in range(4)], 1)
            for i in range(4):
                row[f'acc_l{i}'] = float((pred_lv[:, i] == t[i]).mean())
            row['acc_tuple'] = float((pred_lv == np.array(t)).all(1).mean())
            for k, p in out.items():
                row[f'mae_{k}'] = float(np.abs(p - Yc).mean())
                row[f'mae_carb_{k}'] = float(np.abs(p[:, 0] - Yc[:, 0]).mean())
            for k, p in cf.items():
                dlt = (p - out['oracle']).mean(0)
                row[f'{k}_dcarb'], row[f'{k}_dfat'], row[f'{k}_dprot'] = map(float, dlt)
            rows.append(row)
            print(c, {k: round(v, 3) for k, v in row.items() if k.startswith('mae_') and 'carb' not in k}, flush=True)
            tf.keras.backend.clear_session()
        if a.nshards > 1:
            json.dump(rows, open(f'{RES}/e2_{run}_shard{a.shard:02d}.json', 'w'))
            continue
        summarize(run, rows)


def summarize(run, rows):
    if True:
        import csv
        keys = sorted({k for r_ in rows for k in r_}, key=lambda k: (k not in ('class', 'n'), k))
        with open(f'{RES}/e2_{run}_per_class.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
        rep = [r_ for r_ in rows if r_['class'] not in SKIP]
        n = np.array([r_['n'] for r_ in rep], float)
        summ = {'n_classes': len(rep)}
        for k in [k for k in keys if k.startswith('mae_')]:
            v = np.array([r_.get(k, np.nan) for r_ in rep])
            summ[k + '_per_sample'] = float(np.nansum(v * n) / n[~np.isnan(v)].sum())
            summ[k + '_macro'] = float(np.nanmean(v))
        for grp in (0, 1):
            sub = [r_ for r_ in rep if r_['tuple_seen_in_train'] == grp]
            if sub:
                summ[f'tuple_{"seen" if grp else "unseen"}'] = {
                    'n_classes': len(sub),
                    **{k: float(np.mean([r_[k] for r_ in sub])) for k in ('mae_orig', 'mae_oracle', 'mae_shuffle_x', 'acc_tuple')}}
        from scipy.stats import spearmanr
        rho, p = spearmanr([r_['acc_tuple'] for r_ in rep], [r_['mae_orig'] for r_ in rep])
        summ['spearman_tupleacc_vs_mae'] = {'rho': float(rho), 'p': float(p)}
        json.dump(summ, open(f'{RES}/e2_{run}_summary.json', 'w'), indent=1)
        print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
