"""Fig. 6 (ablation): (a) recipe variants fused with phys-GBM, LOCO; (b) factorial encoders on T3.
(a) LOCO MAE of each recipe variant fused with phys-GBM, % change vs phys-GBM alone (0.536).
(b) T3 (unseen sucrose levels) MAE of the factorial encoders, % change vs the vanilla encoder.
Bars: per-sample (capture-weighted) % change; *: paired Wilcoxon over classes p < 0.05. The 95%
class-bootstrap CI of each change is written to the values CSV (not drawn).
Inputs: results/swap_per_class.csv (swap_table.py), results/review3_gbmmix.csv (review3.py --summarize),
        results/e1/<variant>/t3/*.npz (ablation.py)
Output: figures/ablation_bars.pdf (+ .png) ; results/fig_ablation_values.csv
Usage : python fig_ablation.py
"""
import paths
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

RES = str(paths.RESULTS)
OUT = str(paths.FIGURES / 'ablation_bars.pdf')
rng = np.random.default_rng(0)

COBALT, COBALT_L, TEAL, TERRA = '#2f63a8', '#7ea6d6', '#2f8f7b', '#c65a3a'
REF, SPINE, GRID, INK = '#b3b1aa', '#9b9991', '#ecebe7', '#2b2b2b'
matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'font.size': 6.5,
    'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6.3,
    'hatch.linewidth': 0.5, 'axes.linewidth': 0.5})


def pct_change(m, ref, n):
    """capture-weighted % change of m vs ref, with paired class-bootstrap CI and Wilcoxon p."""
    m, ref, n = map(np.asarray, (m, ref, n))
    f = lambda idx: 100 * ((n[idx] * m[idx]).sum() / (n[idx] * ref[idx]).sum() - 1)
    B = rng.integers(0, len(m), (10000, len(m)))
    boot = np.array([f(b) for b in B])
    return f(np.arange(len(m))), *np.percentile(boot, [2.5, 97.5]), wilcoxon(m, ref).pvalue


# ---------------------------------------------------------------- (a) recipe, LOCO
sw = pd.read_csv(f'{RES}/swap_per_class.csv', index_col=0)
g3 = pd.read_csv(f'{RES}/review3_gbmmix.csv', index_col=0)
sw = sw.loc[g3.index]; n = g3.n.values
A = [  # label, column, face, filled
    ('ICOT-ens', sw['phys-GBM + ICOT-RF'], COBALT, True),
    ('Aux. only', sw['phys-GBM + A1'], COBALT_L, True),
    ('Wide vanilla', sw['phys-GBM + A8'], COBALT_L, True),
    ('Vanilla', sw['phys-GBM + A0'], COBALT_L, True),
    ('MLP', sw['phys-GBM + D_mlp'], COBALT_L, True),
    ('phys-GBM, mixed', g3['gbmmix'], TEAL, True),
    ('One member', sw['phys-GBM + ICOT-RF 1 member'], TERRA, False),
    ('No mixing', sw['phys-GBM + ICOT-RF no mixing'], TERRA, False),
]
ref_a = sw['phys-GBM'].values
assert abs((n * ref_a).sum() / n.sum() - 0.536) < 0.001
ra = [(lab, *pct_change(v.values, ref_a, n), c, fl) for lab, v, c, fl in A]

# ---------------------------------------------------------------- (b) factorial, T3
def t3_per_class(v):
    rows = []
    for f in sorted(glob.glob(f'{RES}/e1/{v}/t3/fold_*_s*.npz')):
        z = np.load(f, allow_pickle=True); s = f.rsplit('_s', 1)[1][:-4]
        nm = z['names'].astype(str); e = np.abs(z['pred'] - z['y']).mean(1)
        rows.append(pd.DataFrame({'cls': nm, 'seed': s, 'e': e}))
    d = pd.concat(rows)
    pc = d.groupby(['cls', 'seed']).e.mean().groupby('cls').mean()
    return pc, d[d.seed == d.seed.iloc[0]].groupby('cls').size()

base, nb = t3_per_class('A0')
B_ = [('Aux. only', 'A1', COBALT, True), ('ICOT', 'A2', COBALT, True), ('FiLM', 'A3', COBALT_L, True),
      ('Wide vanilla', 'A8', TERRA, False), ('No driver loss', 'A4', TERRA, False),
      ('Permuted tuples', 'A6', TERRA, False), ('Flat class label', 'A5', TERRA, False)]
rb = []
for lab, v, c, fl in B_:
    pc, _ = t3_per_class(v)
    pc = pc.loc[base.index]
    rb.append((lab, *pct_change(pc.values, base.values, nb.loc[base.index].values), c, fl))

cols = ['label', 'pct', 'lo', 'hi', 'p', 'color', 'filled']
vals = pd.concat([pd.DataFrame(ra, columns=cols).assign(panel='a_loco_vs_physgbm'),
                  pd.DataFrame(rb, columns=cols).assign(panel='b_t3_vs_vanilla')])
vals.drop(columns=['color', 'filled']).to_csv(f'{RES}/fig_ablation_values.csv', index=False)
print(vals.drop(columns=['color', 'filled']).round(4).to_string(index=False))


# ---------------------------------------------------------------- plot
def panel(ax, rows, ref_label, xlim, tag):
    global XPAD; XPAD = (xlim[1] - xlim[0]) / 40
    y = np.arange(len(rows))[::-1]
    for yi, (lab, pct, lo, hi, p, c, fl) in zip(y, rows):
        if fl:
            ax.barh(yi, pct, height=0.62, color=c, edgecolor='white', hatch='//////', linewidth=0, zorder=2)
        else:
            ax.barh(yi, pct, height=0.62, color='white', edgecolor=c, hatch='//////', linewidth=0.6, zorder=2)
        txt = f'{pct:+.1f}%'.replace('-', '−') + ('*' if p < 0.05 else '')
        x = pct + (0.5 if pct >= 0 else -0.5) * XPAD
        ax.text(x, yi, txt, ha='left' if pct >= 0 else 'right', va='center', fontsize=5.6, color=INK)
    ax.axvline(0, color=REF, lw=0.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(*xlim); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis='y', length=0, pad=1.5)
    ax.tick_params(axis='x', length=2, width=0.5, pad=1.5, colors=INK)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(SPINE)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.set_xlabel(ref_label, labelpad=1.5)
    ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontweight='bold', fontsize=7, ha='right', va='bottom')


fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.3), gridspec_kw={'width_ratios': [1, 1], 'wspace': 0.78})
panel(axs[0], ra, 'LOCO MAE vs. phys-GBM (%)', (-14, 5.5), '(a)')
panel(axs[1], rb, 'T3 MAE vs. vanilla (%)', (-34, 25), '(b)')
axs[0].set_xticks([-10, -5, 0]); axs[1].set_xticks([-20, 0, 20])
fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.21)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT); fig.savefig(OUT.replace('.pdf', '.png'), dpi=300)
print('wrote', OUT)
