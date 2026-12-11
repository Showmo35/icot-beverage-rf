"""Figs. 2 and 3.
Fig. 2 (column width, 252 pt): calibrated OFDM magnitudes for water and six sucrose
concentrations on the 11 channels.
Fig. 3 (text width, 516 pt): PCA projections of the air-normalized responses of (a) the
caffeinated beverages (coffee and tea with milk and sucrose), (b) the carbonated beverages
and (c) the sucrose solutions.

The PCA is fitted on the carbonated, sucrose and caffeinated classes, which share one
receiver gain, so it uses the responses without the per-class gain normalization.

Usage: python fig_spectra_pca.py
Output: figures/standalone_sugar_additives_all11_channels.pdf (Fig. 2), figures/pca_3panel.pdf (Fig. 3)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA

import paths
from class_info import formal_mapping as DISPLAY_NAME_MAP
from data_utils import load_ofdm_data

FIGURES_DIR = paths.FIGURES
OUT = FIGURES_DIR
X_all, names_all, _ = load_ofdm_data(use_calibration=True)
names_all = np.asarray(names_all).astype(str)

# ── Fig. 2: sucrose spectra ───────────────────────────────────────────────────
SUGAR_COL_W_IN = 252.0 / 72.0   # column width, included without rescaling
SUGAR_H_IN = 1.12

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7, 'axes.titlesize': 6.5, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'legend.framealpha': 0.9,
    'lines.linewidth': 0.65, 'axes.linewidth': 0.4,
    'grid.linewidth': 0.3, 'grid.alpha': 0.35,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white',
})

# Ordered by sucrose concentration, water first. Colour and dash are bound to the
# series here rather than by list position, so the curves keep the appearance they
# have always had while the legend reads monotonically.
series_order = [
    ('Water',        'Water',         '#F0E442', '-.'),
    ('Sugar_0.5Cup', '1.11% Sucrose', '#0072B2', '-'),
    ('Sugar_1Cup',   '2.22% Sucrose', '#009E73', '-.'),
    ('Sugar_1.5Cup', '3.33% Sucrose', '#E69F00', '--'),
    ('Sugar_2Cup',   '4.44% Sucrose', '#56B4E9', '-'),
    ('Sugar_2.5Cup', '5.55% Sucrose', '#CC79A7', ':'),
    ('Sugar_3Cup',   '6.66% Sucrose', '#D55E00', '--'),
]

CLASS_TO_DISPLAY = dict(DISPLAY_NAME_MAP)

X_arr = np.asarray(X_all)
if X_arr.shape[1] == 11:
    X_channels = X_arr
elif X_arr.shape[2] == 11:
    X_channels = np.transpose(X_arr, (0, 2, 1))
else:
    raise ValueError(f'Could not find 11 channels in tensor shape: {X_arr.shape}')

n_channels, n_subcarriers = X_channels.shape[1], X_channels.shape[2]

fig, axes = plt.subplots(1, n_channels, figsize=(SUGAR_COL_W_IN, SUGAR_H_IN), sharey=True,
                          gridspec_kw={'wspace': 0.0})
if n_channels == 1:
    axes = [axes]

missing = []
for ch_idx, ax in enumerate(axes):
    for raw_name, fallback_label, color, dash in series_order:
        mask = names_all == raw_name
        if not np.any(mask):
            if raw_name not in missing:
                missing.append(raw_name)
            continue
        mean_curve = X_channels[mask, ch_idx, :].mean(axis=0)
        y = mean_curve.copy().astype(float)
        y[y == 0] = np.nan
        legend_label = CLASS_TO_DISPLAY.get(raw_name, fallback_label)
        ax.plot(np.arange(n_subcarriers), y, color=color, linestyle=dash,
                linewidth=1.4, label=legend_label)
    # At one column each panel is only ~21 pt wide, so the channel is marked with
    # a bare numeral and the subcarrier ticks are dropped; the caption states that
    # the within-panel axis runs over that channel's 64 subcarriers.
    ax.set_xlabel(str(ch_idx + 1), labelpad=1.0)
    ax.set_xticks([])
    ax.set_xlim(-1, n_subcarriers)
    ax.tick_params(direction='out', length=1.6, width=0.4, top=False, right=False, pad=1.0)
    # Grid was previously drawn in white, which only read against the alternating
    # panel fill; on a plain background it needs to be a light grey.
    ax.grid(True, axis='y', color='0.85', linestyle=':', linewidth=0.4, alpha=0.9)
    ax.grid(False, axis='x')
    for spine in ['top', 'right', 'bottom']:
        ax.spines[spine].set_visible(False)
    # The left spine is now the only thing separating adjacent channels.
    ax.spines['left'].set_visible(True)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['left'].set_color('0.8')

axes[0].spines['left'].set_visible(True)
axes[0].spines['left'].set_color('0.2')
axes[0].set_ylabel('Magnitude', labelpad=2.0)
fig.text(0.004, 0.02, 'Channel', ha='left', va='bottom')

handles, labels = axes[0].get_legend_handles_labels()

# Seven entries cannot fit one row at a single column, so the legend wraps to two.
# Matplotlib fills a multi-column legend top-to-bottom within each column, which
# would scatter the concentration sequence across the block; transposing into
# column-major order first makes the rendered legend read left-to-right in
# ascending concentration.
# One row since 2026-12-09 (figure 25% shorter): entries shortened to the
# concentration, the unit stated once on the last entry; channel numbers moved
# under the panels, with 'Channel' at the left under the y label.
labels = [l.replace('% Sucrose', '') for l in labels]
labels[-1] = labels[-1] + '% sucrose'
SUGAR_LEGEND_NCOL = len(handles)
_n = len(handles)
_nrows = -(-_n // SUGAR_LEGEND_NCOL)
_order = [r * SUGAR_LEGEND_NCOL + c
          for c in range(SUGAR_LEGEND_NCOL) for r in range(_nrows)
          if r * SUGAR_LEGEND_NCOL + c < _n]
handles = [handles[i] for i in _order]
labels = [labels[i] for i in _order]

# Margins are set explicitly rather than via tight_layout: the figure is saved at
# a fixed media box, so the legend and x-label have to be given room inside it.
fig.subplots_adjust(left=0.105, right=0.995, top=0.865, bottom=0.135)
fig.legend(handles, labels, loc='upper center', ncol=SUGAR_LEGEND_NCOL, frameon=False,
           bbox_to_anchor=(0.55, 1.03), handlelength=1.4, handletextpad=0.3,
           columnspacing=0.8, borderpad=0.1)

_sugar_stem = 'standalone_sugar_additives_all11_channels'
fig.savefig(FIGURES_DIR / f'{_sugar_stem}.pdf', pad_inches=0.0)
fig.savefig(FIGURES_DIR / f'{_sugar_stem}.png', dpi=600, pad_inches=0.0)
_sw, _sh = fig.get_size_inches()
print(f'  Saved: {FIGURES_DIR / (_sugar_stem + ".pdf")} '
      f'({_sw * 72:.0f} x {_sh * 72:.0f} pt, no rescale)')
plt.close(fig)



# ── helpers for the PCA panels ────────────────────────────────────────────────
matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 6, 'axes.titlesize': 6, 'axes.labelsize': 6,
    'xtick.labelsize': 5, 'ytick.labelsize': 5,
    'legend.fontsize': 4.2, 'legend.framealpha': 0.88,
    'lines.linewidth': 1.6, 'axes.linewidth': 0.4,
    'grid.linewidth': 0.3, 'grid.alpha': 0.35,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.facecolor': 'white',
})
PANEL_COLORS = ['#ffffff', '#f4f6f9']

def to_display_name(label):
    key = str(label)
    if key in CLASS_TO_DISPLAY: return CLASS_TO_DISPLAY[key]
    if key in DISPLAY_NAME_MAP: return DISPLAY_NAME_MAP[key]
    low = key.lower()
    for k, v in CLASS_TO_DISPLAY.items():
        if str(k).lower() == low: return v
    for k, v in DISPLAY_NAME_MAP.items():
        if str(k).lower() == low: return v
    return key

def invalid_to_nan(arr):
    y = np.asarray(arr, dtype=float).copy(); y[y == 0] = np.nan; return y

def mean_ignore_nan_zero(matrix):
    return np.nanmean(invalid_to_nan(matrix), axis=0)

def aggregate_response(sample_11ch):
    concatenated_data = None
    for channel in range(sample_11ch.shape[0]):
        trimmed = invalid_to_nan(sample_11ch[channel][6:58])
        if channel == 0:
            concatenated_data = trimmed
        else:
            left  = invalid_to_nan(concatenated_data[-36:])
            right = invalid_to_nan(trimmed[:36])
            overlap = np.nanmean(np.vstack([left, right]), axis=0)
            concatenated_data = np.concatenate([concatenated_data[:-36], overlap, trimmed[36:]])
    return invalid_to_nan(concatenated_data)


# ── Fig. 3: PCA, three panels ─────────────────────────────────────────────────
PCA_TEXT_W_IN = 516.0 / 72.0

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.linewidth': 0.4, 'xtick.major.width': 0.4, 'ytick.major.width': 0.4,
    'xtick.major.size': 2, 'ytick.major.size': 2,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

PANEL_COLORS_PCA = ['#f5f7fa', '#faf5f0', '#f5f7fa']

def confidence_ellipse(x, y, ax, color, n_std=1.8):
    if len(x) < 4: return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 0))
    ax.add_patch(Ellipse(xy=(x.mean(), y.mean()), width=w, height=h, angle=angle,
                         facecolor=color, alpha=0.12, edgecolor=color,
                         linewidth=0.4, linestyle='-', zorder=1))

CAFFEINATED_PCA = [
    'Coffee_8sp', 'Coffee_8sp_Milk_400', 'Coffee_8sp_Milk_800_Sugar_1Cup',
    'Tea_6Bags', 'Tea_6Bags_Milk_400', 'Tea_6Bags_Milk_400_Sugar_1Cup',
]
CARBONATED_PCA = ['Cola', 'DietCola', 'FizzyOrange', 'SodaLemonLime', 'Ginger', 'SodaLemonLimeZero', 'GingerZero']
SUGAR_PCA = ['Sugar_0.5Cup', 'Sugar_1Cup', 'Sugar_1.5Cup', 'Sugar_2Cup', 'Sugar_2.5Cup', 'Sugar_3Cup']

# This panel is built from UNCALIBRATED responses. The per-class gain calibration
# is a scalar multiplier per class, so applying it moves whole clusters along the
# dominant component; the raw magnitudes are what the projection is meant to show.
# Loaded separately rather than inverted from X_all: the calibrated path also
# carries a global normalisation factor, so inversion is not simply exp(K(g-Gref)).
print('  loading uncalibrated responses for the PCA panel...')
X_uncal, names_uncal, _ = load_ofdm_data(use_calibration=False)
X_uncal = np.nan_to_num(np.asarray(X_uncal, dtype=float))
if X_uncal.shape[1] == 11:
    Xu_channels = X_uncal
elif X_uncal.shape[2] == 11:
    Xu_channels = np.transpose(X_uncal, (0, 2, 1))
else:
    raise ValueError(f'Could not find 11 channels in tensor shape: {X_uncal.shape}')
agg_responses_uncal = np.array([aggregate_response(Xu_channels[i])
                                for i in range(Xu_channels.shape[0])])

all_names = np.asarray(names_uncal).astype(str)
unique_in_data = set(np.unique(all_names))

caffeinated_pca = [c for c in CAFFEINATED_PCA if c in unique_in_data]
carbonated_pca  = [c for c in CARBONATED_PCA  if c in unique_in_data]
sugar_pca       = [c for c in SUGAR_PCA       if c in unique_in_data]
all_panel_classes = sorted(set(caffeinated_pca + carbonated_pca + sugar_pca))

keep = np.isin(all_names, all_panel_classes)
X_pca = np.asarray(agg_responses_uncal[keep], dtype=float)
y_pca = all_names[keep]
X_pca[X_pca == 0] = np.nan
mu = np.nanmean(X_pca, axis=0); mu = np.where(np.isnan(mu), 0.0, mu)
nans = np.where(np.isnan(X_pca))
X_pca[nans] = mu[nans[1]]

pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X_pca)
ev = pca.explained_variance_ratio_ * 100
xlab_pca = f'PC 1 ({ev[0]:.1f}%)'
ylab_pca = f'PC 2 ({ev[1]:.1f}%)'

caff_style = {
    'Coffee_8sp': {'c': '#1b4f72', 'm': 'o'},
    'Coffee_8sp_Milk_400': {'c': '#2e86c1', 'm': 'o'},
    'Coffee_8sp_Milk_800_Sugar_1Cup': {'c': '#85c1e9', 'm': 'o'},
    'Tea_6Bags': {'c': '#145a32', 'm': '^'},
    'Tea_6Bags_Milk_400': {'c': '#27ae60', 'm': '^'},
    'Tea_6Bags_Milk_400_Sugar_1Cup': {'c': '#82e0aa', 'm': '^'},
}
carb_style = {
    'Cola': {'c': '#c0392b', 'm': 'o'}, 'DietCola': {'c': '#e74c3c', 'm': 'D'},
    'FizzyOrange': {'c': '#e67e22', 'm': 's'}, 'SodaLemonLime': {'c': '#27ae60', 'm': '^'},
    'SodaLemonLimeZero': {'c': '#58d68d', 'm': 'v'}, 'Ginger': {'c': '#8e6e53', 'm': 'P'},
    'GingerZero': {'c': '#b5a28a', 'm': 'X'},
}
_cmap = mpl.colormaps['YlOrBr']
sug_style = {}
for i, cls in enumerate(SUGAR_PCA):
    frac = 0.25 + 0.65 * i / max(len(SUGAR_PCA) - 1, 1)
    sug_style[cls] = {'c': mpl.colors.rgb2hex(_cmap(frac)), 'm': 'o'}

# Independent y-scales: PC2 spread differs by roughly an order of magnitude
# between the groups, so a shared axis left (b) and (c) as flat slivers. Each panel
# autoscales to its own cluster, which also lets the whole figure be shorter.

# Text width, vertically compact.
fig, axes = plt.subplots(1, 3, figsize=(PCA_TEXT_W_IN, 1.20), sharey=False,
                         gridspec_kw={'wspace': 0.16})
panels_pca = [
    ('(a) Caffeinated', caffeinated_pca, caff_style, axes[0]),
    ('(b) Carbonated', carbonated_pca, carb_style, axes[1]),
    ('(c) Sucrose conc.', sugar_pca, sug_style, axes[2]),
]
CAFF_SHORT = {'Coffee_8sp': 'Coffee', 'Coffee_8sp_Milk_400': 'Coffee+Milk', 'Coffee_8sp_Milk_800_Sugar_1Cup': 'Coffee+Milk+Suc.',
              'Tea_6Bags': 'Tea', 'Tea_6Bags_Milk_400': 'Tea+Milk', 'Tea_6Bags_Milk_400_Sugar_1Cup': 'Tea+Milk+Suc.'}
handles_all = []
for panel_idx, (title, cls_list, styles, ax) in enumerate(panels_pca):
    ax.set_facecolor(PANEL_COLORS_PCA[panel_idx % len(PANEL_COLORS_PCA)])
    for cls in cls_list:
        mask = y_pca == cls
        if not mask.any():
            continue
        sty = styles.get(cls, {'c': '#888888', 'm': 'o'})
        c, mk = sty['c'], sty['m']
        confidence_ellipse(Z[mask, 0], Z[mask, 1], ax, color=c)
        ax.scatter(Z[mask, 0], Z[mask, 1], s=4, alpha=0.78, c=c, marker=mk,
                   edgecolors='white', linewidths=0.12, zorder=3)
        handles_all.append(Line2D([], [], marker=mk, color='none', markerfacecolor=c,
                                  markeredgecolor='white', markeredgewidth=0.2,
                                  markersize=3.3, label=CAFF_SHORT.get(cls, to_display_name(cls))))
    ax.set_title(title, pad=2)
    ax.tick_params(direction='in', length=2, width=0.4, top=False, right=False, pad=1)
    ax.grid(True, axis='y', color='#cccccc', linewidth=0.35, alpha=1.0)
    ax.grid(False, axis='x')
    for spine in ['top', 'bottom', 'right']:
        ax.spines[spine].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['left'].set_linewidth(0.4)
    ax.spines['left'].set_color('#333333')
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune='both'))

# Sucrose entries shortened to the concentration, unit once on the last entry
# (as in the sugar figure's legend).
n_carb = len([c for c in caffeinated_pca + carbonated_pca if (y_pca == c).any()])
for h in handles_all[n_carb:]:
    h.set_label(h.get_label().replace(' Sucrose', ''))
handles_all[-1].set_label(handles_all[-1].get_label() + ' sucrose')

axes[0].set_ylabel(ylab_pca, labelpad=2)
fig.subplots_adjust(left=0.045, right=0.997, top=0.90, bottom=0.40)
fig.text(0.52, 0.315, xlab_pca, ha='center', va='top')

NCOL = 10
_n = len(handles_all)
_rows = -(-_n // NCOL)
_order = [r * NCOL + c for c in range(NCOL) for r in range(_rows) if r * NCOL + c < _n]
fig.legend([handles_all[i] for i in _order], [handles_all[i].get_label() for i in _order],
           loc='upper center', bbox_to_anchor=(0.5, 0.215), ncol=NCOL, frameon=True,
           fontsize=5.5, handlelength=0.8, handletextpad=0.15, columnspacing=0.35,
           borderpad=0.3, labelspacing=0.2, framealpha=0.88, edgecolor='#cccccc')

stem = 'pca_3panel'
fig.savefig(OUT / f'{stem}.pdf', pad_inches=0.0)
fig.savefig(OUT / f'{stem}.png', dpi=600, pad_inches=0.0)
print(f'Saved {OUT / (stem + ".pdf")}')
