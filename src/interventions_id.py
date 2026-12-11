"""Interventions on the in-distribution single ICOT network. Not used in the paper (single
network removed in the revision); kept for reference.
Same operations as interventions.py, on the seed-42 random 80/20 ID test split:
  orig, shuffle (canonical embedding permuted across ALL test captures, the published ID shuffle),
  constant (mean training embedding), oracle (true L0-L3 one-hots).
Usage: python interventions_id.py --run single_network      Output: results/e2_id_{run}.json
"""
import argparse, json, os
import interventions as E
import numpy as np
from icot_data import load_all_data_with_canonical
from icot_model import build_icot_with_canonical_supervision

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); a = ap.parse_args()
calib = os.environ.get('ICOT_USE_CALIBRATION', '1') == '1'
Xtr, Xte, ytr, yte, ntr, nte, ctr, cte, meta = load_all_data_with_canonical(
    'Data_Folder', embedding_dim=E.EMB, test_size=0.2, random_state=42, use_ingredient_aware=True, use_calibration=calib)
keep = ~np.isin(np.asarray(nte).astype(str), list(E.SKIP))
Xte, yte = Xte[keep], yte[keep]
Lte = np.stack([np.asarray(cte[f'l{i}'])[keep] for i in range(4)], 1)
nl = [meta[f'n_l{i}'] for i in range(4)]
m = build_icot_with_canonical_supervision(n_l0=nl[0], n_l1=nl[1], n_l2=nl[2], n_l3=nl[3], n_nutrients=3, d_model=256,
                                          d_canonical_embed=E.EMB, n_heads=8, n_layers=4, ff_dim=1024, dropout=0.3)
_ = m(Xte[:1]); m.load_weights(f'{E.RUNS}/{a.run}/id/model_id.h5')
g, probs, embed, head = E.heads(m)
rng = np.random.RandomState(0)
z = g.predict(Xte, verbose=0, batch_size=512); P = probs.predict(Xte, verbose=0, batch_size=512); e = embed(P)
pick = rng.choice(len(Xtr), 3000, replace=False)
etr = embed(probs.predict(Xtr[pick], verbose=0, batch_size=512))
out = {'orig': head(z, e), 'shuffle': head(z, e[rng.permutation(len(e))]),
       'constant': head(z, np.repeat(etr.mean(0, keepdims=True), len(e), 0)),
       'oracle': head(z, embed([np.eye(nl[i], dtype=np.float32)[Lte[:, i]] for i in range(4)]))}
res = {k: float(np.abs(p - yte).mean()) for k, p in out.items()}
res.update({f'{k}_carb': float(np.abs(p[:, 0] - yte[:, 0]).mean()) for k, p in out.items()})
res['n'] = int(len(yte))
json.dump(res, open(f'{E.RES}/e2_id_{a.run}.json', 'w'), indent=1); print(res)
