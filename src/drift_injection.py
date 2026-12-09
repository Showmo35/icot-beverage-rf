"""Calibration-drift injection (Sec. VII): ICOT-ens, ICOT-RF and phys-GBM under input shifts
whose size matches the measured air-reference drift (air_drift.py: 0.44 dB day-to-day level
offset, 0.45 dB shape s.d.). Each perturbation is applied identically to every capture of the
held-out class (a session-level shift), on the dB input before normalization.

Conditions (dB): none; level +-0.44; per-channel offsets N(0, 0.45) (5 draws); per-channel
tilts N(0, 0.3) across the band (5 draws); offsets + tilts (5 draws); offsets + tilts at 2x
(5 draws). ICOT-RF = the saved full_cal members of seeds 4-6; phys-GBM refit per fold exactly
as in phys_models.gbm_fold.
Usage: python drift_injection.py --folds 0-6 ; python drift_injection.py --summarize
Output: results/drift_injection/fold_XX_<class>.npz, results/drift_injection/summary_*.csv
"""
import paths
import argparse, glob, os, json
import numpy as np, pandas as pd
import icot_rf as V2
import phys_models as V21
HERE = str(paths.WORK)
OUT = os.path.join(HERE, 'results', 'drift_injection')
SEEDS = (4, 5, 6)
F = np.arange(52, dtype=np.float32) - 25.5

def conditions(k):
    rng = np.random.default_rng(7000 + k)
    cs = [('none', np.zeros((11, 1), np.float32)),
          ('level+0.44', np.full((11, 1), 0.44, np.float32)), ('level-0.44', np.full((11, 1), -0.44, np.float32))]
    for r in range(5):
        off = rng.normal(0, 0.45, (11, 1)).astype(np.float32)
        tilt = rng.normal(0, 0.3, (11, 1)).astype(np.float32) * (F / 51.0)
        cs += [(f'offset_r{r}', off), (f'tilt_r{r}', tilt), (f'both_r{r}', off + tilt), (f'both2x_r{r}', 2 * (off + tilt))]
    return cs

def run_fold(k, X, names, y, C):
    classes = np.unique(names); c = classes[k]
    path = f'{OUT}/fold_{k:02d}_{c}.npz'
    if os.path.exists(path): print('skip', c); return
    te = names == c; tr = ~te
    conds = conditions(k)
    Xte = {n: X[te] + p[None] for n, p in conds}
    gb = {}
    Ptr = V21.phys(X[tr])
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ptr)
    ms = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(sc.transform(Ptr), y[tr, j]) for j in range(3)]
    for n, x in Xte.items():
        P = sc.transform(V21.phys(x)); gb[n] = np.stack([m.predict(P) for m in ms], 1)
    n_lv = [C[L].shape[1] for L in V2.LEVELS]
    rf = {n: [] for n in Xte}
    for s in SEEDS:
        z = np.load(glob.glob(f'{HERE}/results/icot_rf/full_cal_s{s}/fold_{k:02d}_*.npz')[0])
        mu, sd = z['mu'], z['sd']
        mdir = f'{V2.MODEL_ROOT}/full_cal_s{s}'
        preds = {n: [] for n in Xte}
        for m in range(3):
            model = V2.build(n_lv, True)
            model.load_weights(f'{mdir}/fold_{k:02d}_{c}_m{m}.weights.h5')
            for n, x in Xte.items():
                preds[n].append(model.predict((x - mu) / sd, batch_size=2048, verbose=0)['nutr'])
        base = np.mean(preds['none'], 0)
        assert np.abs(base - z['pred']).max() < 1e-3, ('saved pred mismatch', c, s, np.abs(base - z['pred']).max())
        for n in Xte: rf[n].append(np.mean(preds[n], 0))
    np.savez(path, cls=c, y=y[te], conds=np.array([n for n, _ in conds]),
             gbm=np.stack([gb[n] for n, _ in conds]), rf=np.stack([np.stack(rf[n]) for n, _ in conds]))
    print(f'[fold {k} {c}] done', flush=True)

def summarize():
    rows = []
    for f in sorted(glob.glob(f'{OUT}/fold_*.npz')):
        z = np.load(f); c = str(z['cls'])
        if c in V2.SKIP: continue
        for i, n in enumerate(z['conds'].astype(str)):
            rf = z['rf'][i].mean(0)       # mean over seeds of the per-seed member means
            for s_i in range(z['rf'].shape[1]):
                pass
            e = lambda p: float(np.abs(p - z['y']).mean())
            ens_seed = [e(.5 * z['gbm'][i] + .5 * z['rf'][i][s]) for s in range(z['rf'].shape[1])]
            rf_seed = [e(z['rf'][i][s]) for s in range(z['rf'].shape[1])]
            rows.append({'class': c, 'n': len(z['y']), 'cond': n, 'family': n.split('_r')[0],
                         'ens': np.mean(ens_seed), 'rf': np.mean(rf_seed), 'gbm': e(z['gbm'][i])})
    d = pd.DataFrame(rows)
    d.to_csv(f'{OUT}/per_class.csv', index=False)
    w = lambda g: pd.Series({m: (g[m] * g.n).sum() / g.n.sum() for m in ('ens', 'rf', 'gbm')})
    per_cond = d.groupby('cond').apply(w)
    fam = d.groupby(['family', 'cond']).apply(w).groupby('family').agg(['mean', 'min', 'max'])
    print('folds', d['class'].nunique()); print(per_cond.round(3).to_string()); print(fam.round(3).to_string())
    fam.to_csv(f'{OUT}/summary_family.csv'); per_cond.to_csv(f'{OUT}/summary_cond.csv')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', default='0-55'); ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    if a.summarize: summarize(); raise SystemExit
    import tensorflow as tf
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    tf.config.threading.set_intra_op_parallelism_threads(n); tf.config.threading.set_inter_op_parallelism_threads(2)
    os.makedirs(OUT, exist_ok=True)
    X, names, y, C = V2.load('cal')
    lo, _, hi = a.folds.partition('-')
    for k in range(int(lo), int(hi or lo) + 1): run_fold(k, X, names, y, C)
