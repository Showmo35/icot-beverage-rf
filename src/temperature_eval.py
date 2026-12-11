"""Supplementary: thermal test of ICOT-ens on captures at several liquid temperatures.

The thermal captures are NOT part of the released dataset. Point ICOT_TEMP at their folder
(727 .mat files, receive gain 18):
  water_<F>_RxG18_*.mat      F in {56, 60, 65, 70, 80, 90, 100}  (deg F)
  sugar1cup_<F>_RxG18_*.mat  F in {56, 63, 73, 80, 88, 97, 120}
None of these captures is in the training data (separate session, other temperatures).

Preprocessing = the published pipeline (data_utils.load_ofdm_data): |H|, fftshift, division by
the air average of the training data, dB on the 52 active bins. The air average is recomputed
from the dataset's air captures exactly as data_utils does, and checked against the calib0
cache on a few captures.

Gain normalization: training classes carry one gain value per class (calib1). A new series has
none, so each series is normalized once at room temperature (water 70 F, sucrose 73 F): one
scalar per series sets the mean dB level of its room-temperature captures to the calib1 level of
the matching training composition. The same scalar is applied at every temperature, so all
temperature effects stay in the input (calibrate once, then deploy).

Labels: water = (0, 0, 0). The sucrose solution was 6/20 of the 2.22 g/100 ml recipe, i.e.
0.666 g/100 ml carbohydrate (default --sugar_label); --sugar_label 2.22 scores it at the
undiluted value (normalized to the Sugar_1Cup level).

Model: ICOT-ens in distribution = the saved ICOT-RF members of LOCO fold 0 (held-out class
BlueRaspberry, unrelated; water and all sucrose classes are in training), seeds 4-6
(9 members), fused 0.5/0.5 with phys-GBM refit on the same training classes.

Usage : ICOT_TEMP=/path/to/thermal_captures python temperature_eval.py [--sugar_label 0.666]
Output: results/temp_eval_<label>.csv (per series x temperature)
"""
import paths
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
import scipy.io
import data_utils as du
import icot_rf as V2
import phys_models as V21
from icot_rf import ACTIVE, LEVELS, HERE

ROOM = {'water': 70, 'sugar1cup': 73}
FOLD, SEEDS = 0, (4, 5, 6)


def raw(p):
    return np.fft.fftshift(np.abs(scipy.io.loadmat(p)['rx_H_est_mat'][:11, :64]), axes=1)


def db(X):
    return 20 * np.log10(np.clip(X[..., ACTIVE], 1e-6, None)).astype(np.float32)


def air_reference(n_check=20):
    """Air average of the training data (data_utils.load_ofdm_data, calib0), checked against the cache."""
    H, names, _ = du._paper_captures()
    A = np.nan_to_num(np.fft.fftshift(np.abs(H), axes=2), nan=0.0, posinf=0.0, neginf=0.0)
    air = names == 'Air'
    ref = np.nan_to_num(np.nanmean(A[air], axis=0), nan=1.0)
    ref = np.where(np.abs(ref) < 1e-10, 1e-10, ref)
    d0 = np.load(paths.CACHE / 'arrays_calib0.npz')
    Ab = A[~air]                                           # cache rows = non-air captures, same order
    assert len(Ab) == len(d0['X']), 'cache does not match the dataset'
    idx = np.random.default_rng(0).choice(len(Ab), n_check, replace=False)
    got, exp = Ab[idx][..., ACTIVE] / ref[..., ACTIVE], d0['X'][idx][..., ACTIVE]
    assert np.allclose(got, exp, rtol=1e-4, atol=1e-6), 'air average does not reproduce the calib0 cache'
    print(f'air average recomputed from {air.sum()} air captures; matches the calib0 cache on {n_check} captures')
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sugar_label', type=float, default=0.666)
    a = ap.parse_args()
    temp = os.environ.get('ICOT_TEMP')
    if not temp:
        sys.exit('temperature_eval.py: set ICOT_TEMP to the folder of the thermal captures '
                 '(not part of the released dataset).')
    files = sorted(glob.glob(os.path.join(temp, '*.mat')))
    if not files:
        sys.exit(f'temperature_eval.py: no .mat files in ICOT_TEMP={temp}')

    air = air_reference()
    X, names, y, C = V2.load('cal')                       # training data, calib1 dB
    lvl = {c: X[names == c].mean() for c in ('Water', 'Sugar_0.5Cup', 'Sugar_1Cup')}
    if a.sugar_label >= 2.0:
        target_sugar = lvl['Sugar_1Cup']
    else:                                                  # linear between Water (0) and 1.11 g/100 ml
        target_sugar = lvl['Water'] + a.sugar_label / 1.11 * (lvl['Sugar_0.5Cup'] - lvl['Water'])
    target = {'water': lvl['Water'], 'sugar1cup': target_sugar}
    lab = {'water': np.zeros(3, np.float32), 'sugar1cup': np.array([a.sugar_label, 0, 0], np.float32)}

    rows = []
    for p in files:
        m = re.match(r'(water|sugar1cup)_(\d+)_RxG18', os.path.basename(p))
        if m is None:
            continue
        rows.append((m.group(1), int(m.group(2)), db(raw(p) / air)))
    ser = np.array([r[0] for r in rows]); tf_ = np.array([r[1] for r in rows])
    Xt = np.stack([r[2] for r in rows])
    offs = {}
    for s in ROOM:
        room = (ser == s) & (tf_ == ROOM[s])
        offs[s] = target[s] - Xt[room].mean()
        Xt[ser == s] += offs[s]
        print(f'{s}: room-temperature offset {offs[s]:+.2f} dB (= {offs[s] / (-20 * du.K / np.log(10)):+.2f} gain units)')
    yt = np.stack([lab[s] for s in ser])

    # ICOT-RF members of fold 0, seeds 4-6
    classes = np.unique(names); c = classes[FOLD]
    tr = names != c
    n_lv = [C[L].shape[1] for L in LEVELS]
    rf = []
    for s in SEEDS:
        z = np.load(f'{HERE}/results/icot_rf/full_cal_s{s}/fold_{FOLD:02d}_{c}.npz')
        Zt = ((Xt - z['mu'][0]) / z['sd'][0]).astype(np.float32)
        for mm in range(3):
            model = V2.build(n_lv, True); model(Zt[:1])
            model.load_weights(f'{V2.MODEL_ROOT}/full_cal_s{s}/fold_{FOLD:02d}_{c}_m{mm}.weights.h5')
            rf.append(model.predict(Zt, batch_size=2048, verbose=0)['nutr'])
    rf = np.mean(rf, 0)
    gbm = V21.gbm_fold(V21.phys(X[tr]), y[tr], V21.phys(Xt))
    ens = 0.5 * rf + 0.5 * gbm

    out = []
    for s in ROOM:
        for t in sorted(np.unique(tf_[ser == s])):
            m = (ser == s) & (tf_ == t)
            r = {'series': s, 'temp_F': t, 'temp_C': round((t - 32) / 1.8, 1), 'n': int(m.sum()),
                 'label_carb': lab[s][0], 'offset_dB': offs[s]}
            for k, P in (('ens', ens), ('rf', rf), ('gbm', gbm)):
                e = np.abs(P[m] - yt[m])
                r[f'{k}_mae'] = e.mean(); r[f'{k}_carb_err'] = e[:, 0].mean()
                r[f'{k}_pred_carb'] = P[m, 0].mean(); r[f'{k}_pred_fat'] = P[m, 1].mean()
                r[f'{k}_pred_prot'] = P[m, 2].mean()
            out.append(r)
    df = pd.DataFrame(out)
    path = paths.RESULTS / f'temp_eval_{a.sugar_label:g}.csv'
    df.to_csv(path, index=False)
    pd.set_option('display.width', 200)
    print(df[['series', 'temp_F', 'temp_C', 'n', 'ens_mae', 'rf_mae', 'gbm_mae', 'ens_pred_carb',
              'ens_pred_fat', 'ens_pred_prot']].round(3).to_string(index=False))
    print('saved', path)


if __name__ == '__main__':
    main()
