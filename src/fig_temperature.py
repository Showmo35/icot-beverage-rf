"""Fig. 6: LOCO MAE of the single ICOT network against temperature (Sec. VI-E).

Water and a 2.22% (w/v) sucrose solution were captured at controlled temperatures and
evaluated as held-out classes. The temperature captures are not part of the released
dataset; TEMP_SERIES holds the per-temperature MAE values of that evaluation.
(a) MAE per nutrient pooled over both beverages and all temperatures (box: IQR, line:
median, whiskers: min-max); (b) per nutrient, the mean over the two beverages: OLS fit
with a beverage offset plus a quadratic in temperature shared by both beverages, its 95%
confidence band, and the measurements shifted by their beverage offset.

Usage: python fig_temperature.py        Output: figures/temperature_mae_by_temp.pdf
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

import paths

FIGURES_DIR = paths.FIGURES

TEMP_SERIES = {
    'water': {
        'temp':    [56.0, 60.0, 65.0, 70.0, 80.0, 90.0, 100.0],
        'carb':    [0.324, 0.105, 0.280, 0.331, 0.058, 0.228, 0.074],
        'fat':     [0.028, 0.007, 0.022, 0.029, 0.004, 0.018, 0.004],
        'protein': [0.103, 0.025, 0.103, 0.112, 0.004, 0.079, 0.004],
    },
    'sucrose': {
        'temp':    [56.0, 63.0, 73.0, 80.0, 88.0, 97.0, 120.0],
        'carb':    [0.861, 1.794, 1.328, 1.665, 1.314, 0.609, 0.822],
        'fat':     [0.028, 0.144, 0.081, 0.124, 0.087, 0.004, 0.027],
        'protein': [0.090, 0.494, 0.303, 0.437, 0.301, 0.004, 0.078],
    },
}

TEMP_W_PT, TEMP_H_PT = 252.0, 62.0   # column width
TEMP_STYLE = [
    ('carb',    'Carb.',   '#2f63a8', 'o', '-'),
    ('fat',     'Fat',     '#c9962b', 's', (0, (3, 1.6))),
    ('protein', 'Protein', '#2f8f7b', '^', (0, (1, 1.2))),
]
TEMP_LIQ = ('water', 'sucrose')

with mpl.rc_context({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'axes.linewidth': 0.5, 'axes.edgecolor': '#9b9991',
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 1.8, 'ytick.major.size': 1.8,
    'xtick.color': '#5f5e58', 'ytick.color': '#5f5e58',
    'xtick.labelcolor': '#1f1f1e', 'ytick.labelcolor': '#1f1f1e',
    'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 1.8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
}):
    fig, (ax_b, ax_t) = plt.subplots(1, 2, figsize=(TEMP_W_PT / 72.0, TEMP_H_PT / 72.0),
                                     gridspec_kw={'width_ratios': [0.85, 1.3]})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.847, bottom=0.271, wspace=0.24)
    # (a) pooled box plots
    for m, (nut, lab, color, _, _) in enumerate(TEMP_STYLE):
        v = np.concatenate([TEMP_SERIES[k][nut] for k in TEMP_LIQ]).astype(float)
        bp = ax_b.boxplot([v], positions=[m], widths=0.55, whis=(0, 100), showfliers=False,
                          patch_artist=True, manage_ticks=False)
        bp['boxes'][0].set(facecolor=mpl.colors.to_rgba(color, 0.18), edgecolor=color, lw=0.6)
        bp['medians'][0].set(color=color, lw=1.0)
        for part in ('whiskers', 'caps'):
            for ln in bp[part]:
                ln.set(color=color, lw=0.6)
    ax_b.set_xticks(range(3)); ax_b.set_xticklabels([t[1] for t in TEMP_STYLE])
    ax_b.tick_params(axis='x', length=0)
    ax_b.set_xlim(-0.5, 2.5); ax_b.set_ylim(0, 1.95)
    ax_b.yaxis.set_major_locator(mticker.FixedLocator([0, 1.0]))
    ax_b.set_ylabel('MAE')   # unit (g/100 ml) given in the caption
    ax_b.set_title(r'$\bf{(a)}$ All temperatures', loc='left', pad=2.0)
    # (b) fitted trend per nutrient: OLS on all 14 measurements, MAE = beverage offset + quadratic in
    # temperature (shared by both beverages). Curve: prediction for the mean of the
    # two beverages (offset averaged); band: its 95% confidence interval (t, n-p = 10
    # dof). Points: each measurement shifted by its beverage's offset to the mean
    # level (component-plus-residual), so they scatter about the fitted curve.
    from scipy import stats as _st
    _T = np.concatenate([TEMP_SERIES[k]['temp'] for k in TEMP_LIQ]).astype(float)
    _L = np.concatenate([np.full(len(TEMP_SERIES[k]['temp']), float(i))
                         for i, k in enumerate(TEMP_LIQ)])
    _tc = lambda t: (np.asarray(t, float) - 85.0) / 30.0
    _X = np.column_stack([np.ones_like(_T), _L - 0.5, _tc(_T), _tc(_T) ** 2])
    _tg = np.linspace(_T.min(), _T.max(), 200)
    _Xg = np.column_stack([np.ones_like(_tg), np.zeros_like(_tg), _tc(_tg), _tc(_tg) ** 2])
    _dof = len(_T) - _X.shape[1]
    _tq = _st.t.ppf(0.975, _dof)
    _XtXi = np.linalg.inv(_X.T @ _X)
    for nut, lab, color, mk, ls in TEMP_STYLE:
        y = np.concatenate([TEMP_SERIES[k][nut] for k in TEMP_LIQ]).astype(float)
        beta = _XtXi @ _X.T @ y
        res = y - _X @ beta
        s2 = res @ res / _dof
        fit = _Xg @ beta
        se = np.sqrt(s2 * np.einsum('ij,jk,ik->i', _Xg, _XtXi, _Xg))
        ax_t.fill_between(_tg, np.clip(fit - _tq * se, 0, None), fit + _tq * se,
                          color=color, alpha=0.16, lw=0, zorder=1)
        ax_t.plot(_tg, np.clip(fit, 0, None), color=color, ls=ls, lw=0.9, zorder=2, label=lab)
        y_adj = y - beta[1] * (_L - 0.5)
        ax_t.plot(_T, y_adj, ls='none', marker=mk, ms=2.6,
                  color=color, mec='white', mew=0.35, zorder=3)
    ax_t.set_xlabel('Temperature (°F)', labelpad=1.0)
    ax_t.set_xticks([60, 80, 100, 120]); ax_t.set_xlim(52, 124)
    ax_t.set_ylim(0, 1.85)
    ax_t.yaxis.set_major_locator(mticker.FixedLocator([0, 0.5, 1.0, 1.5]))
    ax_t.set_title(r'$\bf{(b)}$ Fit, mean of all beverages', loc='left', pad=2.0)
    hl = [Line2D([], [], color=c, ls=ls, lw=0.9, marker=mk, ms=3.0, mec='white', mew=0.4)
          for _, _, c, mk, ls in TEMP_STYLE]
    ax_t.legend(hl, [t[1] for t in TEMP_STYLE], loc='upper right', ncol=3, frameon=False,
                handlelength=1.5, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.0)
    for ax in (ax_b, ax_t):
        ax.grid(axis='y', linestyle='-', linewidth=0.3, color='#ecebe7', zorder=0)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)

    _temp_stem = 'temperature_mae_by_temp'
    fig.savefig(FIGURES_DIR / f'{_temp_stem}.pdf', pad_inches=0.0)
    fig.savefig(FIGURES_DIR / f'{_temp_stem}.png', dpi=600, pad_inches=0.0)
    print(f'  Saved: {FIGURES_DIR / (_temp_stem + ".pdf")} '
          f'({TEMP_W_PT:.0f} x {TEMP_H_PT:.0f} pt, no rescale)')
    plt.close(fig)
