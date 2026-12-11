"""Single ICOT network, in distribution (ID) and leave-one-class-out (LOCO). Not used in the
paper: the single network was removed in the revision (formerly Fig. 5); kept for reference.

(a) absolute error, ID per sample vs. LOCO per class (whiskers: 10th-90th percentile);
(b) L0-L3 accuracy, ID filled and OOD hatched. Reads the saved predictions of
train_icot_id.py and train_icot_loco.py.

Usage: python fig_single_network.py       Output: figures/id_performance.pdf
"""
import paths

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cbook
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, mean_absolute_error

RUNS = paths.RUNS / 'single_network'
ID_DIR, LOCO_DIR = RUNS / 'id', RUNS / 'loco'
OUT = paths.FIGURES / 'id_performance.pdf'

# ── data ──────────────────────────────────────────────────────────────────────
SKIP = set()   # all 56 classes reported
idf = pd.read_csv(ID_DIR / 'predictions_id.csv')
idf = idf[~idf['class_name'].isin(SKIP)]
NUT = ['carb', 'fat', 'protein']
yt = idf[[f'true_{n}' for n in NUT]].to_numpy(float)
yp = idf[[f'pred_{n}' for n in NUT]].to_numpy(float)

loco_dirs = sorted(p for p in LOCO_DIR.iterdir() if p.is_dir() and p.name not in SKIP)
summ = pd.concat([pd.read_csv(p / 'summary.csv').iloc[:1] for p in loco_dirs], ignore_index=True)
loco = pd.concat([pd.read_csv(p / 'predictions.csv') for p in loco_dirs], ignore_index=True)

id_err = [np.abs(yt[:, 0] - yp[:, 0]), np.abs(yt[:, 1] - yp[:, 1]),
          np.abs(yt[:, 2] - yp[:, 2]), np.abs(yt - yp).mean(axis=1)]
ood_err = [summ[c].to_numpy(float) for c in ('mae_carb', 'mae_fat', 'mae_protein', 'mae_overall')]

LV = ['l0', 'l1', 'l2', 'l3']


def cls_metrics(t, p):
    return [accuracy_score(t, p) * 100]


id_cls = np.array([cls_metrics(idf[f'true_{l}'], idf[f'pred_{l}']) for l in LV])
ood_cls = np.array([cls_metrics(loco[f'true_{l}'], loco[f'pred_{l}']) for l in LV])


# ── style ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 7, 'axes.labelsize': 7,
    'axes.titlesize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6, 'axes.linewidth': 0.5, 'axes.edgecolor': '#9b9991',
    'axes.labelcolor': '#1f1f1e', 'xtick.color': '#5f5e58', 'ytick.color': '#5f5e58',
    'xtick.labelcolor': '#1f1f1e', 'ytick.labelcolor': '#1f1f1e',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelpad': 1.5, 'axes.titlepad': 2.5, 'hatch.linewidth': 0.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
REF = '#b3b1aa'
GRID = '#ecebe7'
C_NUT = ['#2f63a8', '#c9962b', '#2f8f7b']           # carb cobalt, fat ochre, protein teal
C_LV = ['#8a8172', '#8c3b5e', '#c65a3a', '#4f5f9a']  # L0 taupe, L1 plum, L2 terracotta, L3 indigo
MK_LV = ['o', 's', '^', 'D']
INK = '#33312c'
PALE = '#d9d6cf'


def style(ax, xgrid=False):
    ax.grid(axis='x' if xgrid else 'y', color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5, pad=1.5)


def tag(ax, letter, title):
    ax.set_title(rf'$\bf{{({letter})}}$ {title}', loc='left')


WPT, HPT = 252.0, 70.0                  # column width (\columnwidth), no rescale
W, H = WPT / 72, HPT / 72
fig = plt.figure(figsize=(W, H))
# one row, layout in points from the bottom-left corner
B, T = 14.0, 60.0                        # axes bottom / top
DX0, DX1 = 26.0, 150.0                   # (a) error
EX0, EX1 = 180.0, 250.0                  # (b) level accuracy


def axes(x0, x1, y0, y1, **kw):
    return fig.add_axes([x0 / WPT, y0 / HPT, (x1 - x0) / WPT, (y1 - y0) / HPT], **kw)



# (a) error: ID per-sample vs OOD per-class
ax = axes(DX0, DX1, B, T)
style(ax)
labels = ['Carb.', 'Fat', 'Prot.', 'Overall']
C_ERR = C_NUT + [INK]
off, bw = 0.17, 0.27
for g in range(4):
    for k, (dist, dx) in enumerate(((id_err[g], -off), (ood_err[g], off))):
        # whiskers at the exact 10th/90th percentiles (matplotlib's whis=(10, 90) stops
        # at the last data point inside them, which visibly differs with 56 classes)
        st = cbook.boxplot_stats(np.asarray(dist, float), whis=(10, 90))[0]
        st['whislo'], st['whishi'] = np.percentile(dist, [10, 90])
        bp = ax.bxp([st], positions=[g + dx], widths=bw, showfliers=False,
                    patch_artist=True, manage_ticks=False)
        c = C_ERR[g]
        b = bp['boxes'][0]
        if k == 0:
            b.set(facecolor=c, edgecolor=c, lw=0.6)
            bp['medians'][0].set(color='white', lw=0.9)
        else:
            b.set(facecolor='white', edgecolor=c, lw=0.6, hatch='//////')
            bp['medians'][0].set(color=c, lw=0.9)
        for part in ('whiskers', 'caps'):
            for ln in bp[part]:
                ln.set(color=c, lw=0.6)
ax.set_ylim(0, 2.15)
ax.yaxis.set_major_locator(mticker.FixedLocator([0, 1, 2]))
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_xlim(-0.5, 3.5)
ax.set_ylabel('g/100 ml', labelpad=1)
tag(ax, 'a', 'Absolute error, ID vs. OOD')
ax.legend(handles=[Patch(facecolor=INK, edgecolor=INK, lw=0.6, label='ID'),
                   Patch(facecolor='white', edgecolor=INK, lw=0.6, hatch='//////', label='OOD')],
          loc='upper center', ncol=2, frameon=False, handlelength=1.2, handleheight=0.8,
          handletextpad=0.4, columnspacing=0.9, borderaxespad=0.1)

# (b) level accuracy, grouped bars: ID filled, OOD hatched (as in (a))
ax = axes(EX0, EX1, B, T)
style(ax)
for x, j in enumerate(range(1, 4)):   # L0 (water in every class) is constant: omitted
    a_id, a_ood = id_cls[j, 0], ood_cls[j, 0]
    c = C_LV[j]
    ax.bar(x - off, a_id, bw, color=c, edgecolor=c, lw=0.6, zorder=2)
    ax.bar(x + off, a_ood, bw, facecolor='white', edgecolor=c, lw=0.6, hatch='//////', zorder=2)
    if a_ood < 99:
        ax.text(x + off, a_ood + 2.0, f'{a_ood:.0f}', ha='center', va='bottom', fontsize=5.5, color=c)
ax.set_xticks(range(3)); ax.set_xticklabels([f'$L_{j}$' for j in range(1, 4)])
ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 108)
ax.yaxis.set_major_locator(mticker.FixedLocator([0, 50, 100]))
ax.set_ylabel('Accuracy (%)', labelpad=1)
tag(ax, 'b', 'Level accuracy')

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, pad_inches=0.0, dpi=600)
print(f'saved {OUT}  ({W * 72:.0f} x {H * 72:.0f} pt)')
print('ID MAE', [round(mean_absolute_error(yt[:, i], yp[:, i]), 3) for i in range(3)])
print('OOD acc', np.round(ood_cls[:, 0], 1), 'ID acc', np.round(id_cls[:, 0], 1))
