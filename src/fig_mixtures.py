"""Fig. 6: ICOT-ens on mixtures, ID and OOD.

(a)-(c) coffee, tea and milk mixtures of increasing complexity: true vs. ID- and
OOD-predicted carbohydrate, fat and protein; (d) polar additive combinations (aqueous,
then electrolyte): mean per-capture MAE per step.
OOD = ICOT-ens under LOCO (0.5 phys-GBM + 0.5 ICOT-RF, seeds 4-6, each capture's prediction
averaged over the seeds); ID = ICOT-ens under block ID (last 20% of each class in acquisition
order, seeds 1-3, averaged over the seeds).
Reads results/phys_models/v21_cal_s1 and results/icot_rf/full_cal_s{4,5,6} (LOCO) and
results/icot_ens_splits/idblock (block ID).

Usage: python fig_mixtures.py
Output: figures/progression_comparisons.pdf, results/fig_mixtures_values.csv
"""
import glob
import re
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import paths
from class_info import formal_mapping as DISPLAY_NAME_MAP
from seed_results import load

FIGURES_DIR = paths.FIGURES


def _rows(names, y, p):
    return pd.DataFrame({'class_name': names, 'true_carb': y[:, 0], 'true_fat': y[:, 1], 'true_protein': y[:, 2],
                         'pred_carb': p[:, 0], 'pred_fat': p[:, 1], 'pred_protein': p[:, 2]})


# OOD: ICOT-ens LOCO, seed-averaged per capture
_gbm = load('phys_models/v21_cal_s1', 'pred_gbm')
_rf = [load(f'icot_rf/full_cal_s{s}', 'pred') for s in (4, 5, 6)]
OOD_DF = pd.concat([_rows([c] * len(_gbm[c][0]), _gbm[c][0],
                          .5 * _gbm[c][1] + .5 * np.mean([r[c][1] for r in _rf], 0)) for c in _gbm],
                   ignore_index=True)
# ID: ICOT-ens block ID, seeds 1-3 (same test captures for every seed), seed-averaged
_ds = [np.load(sorted(glob.glob(f'{paths.RESULTS}/icot_ens_splits/idblock/fold_*_s{s}.npz'))[0], allow_pickle=True)
       for s in (1, 2, 3)]
assert all((d['names'] == _ds[0]['names']).all() for d in _ds)
ID_DF = _rows(_ds[0]['names'].astype(str), _ds[0]['y'], np.mean([d['pred_ens'] for d in _ds], 0))


def _ci_lookup(dct, key):
    low = str(key).lower()
    for k, v in dct.items():
        if str(k).lower() == low: return v
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Mixture progressions, panels (a)-(c)
# ══════════════════════════════════════════════════════════════════════════════
print('[fig] mixture progressions')

formal_mapping = DISPLAY_NAME_MAP

def classify_sample_complexity(label):
    if 'Coffee' in label and 'Milk' in label and 'Sugar' in label: return 3, 'coffee'
    if 'Coffee' in label and 'Milk' in label: return 2, 'coffee'
    if 'Coffee' in label: return 1, 'coffee'
    if 'Tea' in label and 'Milk' in label and 'Sugar' in label: return 3, 'tea'
    if 'Tea' in label and 'Milk' in label: return 2, 'tea'
    if 'Tea' in label: return 1, 'tea'
    if ('milk_' in label.lower() or 'milk' in label.lower()) and 'Sugar' in label: return 2, 'milk'
    if 'milk_' in label.lower() or label.lower() == 'milk': return 1, 'milk'
    if 'Sugar' in label and 'Cup' in label: return 2, 'water'
    if label == 'Water': return 1, 'water'
    return 1, 'other'

def compute_nutrient_metrics(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2)
    return {
        'mae_overall': float(np.mean(np.abs(y_true - y_pred))),
        'r2_overall': float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }

progressions = {
    'Coffee Progression': ['Coffee_8sp', 'Coffee_8sp_Milk_800', 'Coffee_8sp_Milk_800_Sugar_2Cup'],
    'Tea Progression':    ['Tea_6Bags', 'Tea_6Bags_Milk_400', 'Tea_6Bags_Milk_400_Sugar_1Cup'],
    'Milk Progression':   ['milk_2', 'milk_2_Sugar_2Cup'],
}

id_df_prog   = ID_DF.copy()
loco_df_prog = OOD_DF.copy()
if 'class_name' not in loco_df_prog.columns:
    loco_df_prog['class_name'] = loco_df_prog['heldout_class'] if 'heldout_class' in loco_df_prog.columns else ''

for _df in [id_df_prog, loco_df_prog]:
    for c in ['true_carb','true_fat','true_protein','pred_carb','pred_fat','pred_protein']:
        _df[c] = pd.to_numeric(_df[c], errors='coerce')
    _df.dropna(subset=['true_carb','true_fat','true_protein','pred_carb','pred_fat','pred_protein'], inplace=True)
    _df['class_name'] = _df['class_name'].astype(str)

progression_results = []
for progression_name, sample_labels in progressions.items():
    for label in sample_labels:
        id_cls_mask  = id_df_prog[id_df_prog['class_name'] == label]
        ood_cls_mask = loco_df_prog[loco_df_prog['class_name'] == label]
        if len(id_cls_mask) == 0 or len(ood_cls_mask) == 0: continue
        true_id  = id_cls_mask[['true_carb','true_fat','true_protein']].to_numpy(dtype=float)
        pred_id  = id_cls_mask[['pred_carb','pred_fat','pred_protein']].to_numpy(dtype=float)
        true_ood = ood_cls_mask[['true_carb','true_fat','true_protein']].to_numpy(dtype=float)
        pred_ood = ood_cls_mask[['pred_carb','pred_fat','pred_protein']].to_numpy(dtype=float)
        complexity, _ = classify_sample_complexity(label)
        true_nutrients = np.mean(true_id, axis=0)
        for regime, pred_n in [('ID', np.mean(pred_id, axis=0)), ('OOD', np.mean(pred_ood, axis=0))]:
            progression_results.append({
                'progression': progression_name, 'label': label, 'complexity': complexity,
                'regime': regime,
                'true_carb': true_nutrients[0], 'pred_carb': pred_n[0],
                'true_fat':  true_nutrients[1], 'pred_fat':  pred_n[1],
                'true_protein': true_nutrients[2], 'pred_protein': pred_n[2],
            })

df_progressions = pd.DataFrame(progression_results)

_CLASS_ALIAS_MAP_27 = {}

_CLASS_TO_DISPLAY_27 = {}
for _raw_key, _class_name in _CLASS_ALIAS_MAP_27.items():
    _disp = DISPLAY_NAME_MAP.get(_raw_key)
    if _disp:
        _CLASS_TO_DISPLAY_27[str(_class_name)] = _disp

def _to_display_name_27(label):
    key = str(label)
    if key in _CLASS_TO_DISPLAY_27: return _CLASS_TO_DISPLAY_27[key]
    if key in DISPLAY_NAME_MAP: return DISPLAY_NAME_MAP[key]
    v = _ci_lookup(_CLASS_TO_DISPLAY_27, key)
    if v is not None: return v
    v = _ci_lookup(DISPLAY_NAME_MAP, key)
    if v is not None: return v
    return key

def _force_wrap_label(s, width=11):
    s = str(s).replace('_', ' ').replace(' with ', '\nwith ').replace(' and ', '\nand ')
    s = re.sub(r'\s+', ' ', s).strip()
    out_lines = []
    for chunk in s.split('\n'):
        if len(chunk) <= width:
            out_lines.append(chunk)
        else:
            out_lines.extend(textwrap.wrap(chunk, width=width, break_long_words=True))
    return '\n'.join(out_lines)

# Plot deferred: panels (a)-(c) of the combined figure are drawn further down,
# once the polar-additive series for panel (d) is also available.



# ══════════════════════════════════════════════════════════════════════════════
# Electrolyte groups (aggregation only)
# ══════════════════════════════════════════════════════════════════════════════


id_df_elec   = ID_DF.copy()
ood_df_elec  = OOD_DF.copy()
if 'class_name' not in ood_df_elec.columns:
    ood_df_elec['class_name'] = ood_df_elec['heldout_class'] if 'heldout_class' in ood_df_elec.columns else ''

numeric_cols_elec = ['true_carb','pred_carb','true_fat','pred_fat','true_protein','pred_protein']
for df_e, split in [(id_df_elec, 'ID'), (ood_df_elec, 'OOD')]:
    df_e['class_name'] = df_e['class_name'].astype(str)
    for c in numeric_cols_elec:
        df_e[c] = pd.to_numeric(df_e[c], errors='coerce')
    df_e.dropna(subset=numeric_cols_elec, inplace=True)

def electrolyte_group(class_name):
    s = str(class_name).lower()
    if 'genelectrolyte' in s: return 'Electrolyte'
    if 'salt' in s and ('water' in s or s.startswith('salt_') or s.startswith('water_')): return 'Water with Salt Sugar'
    if 'sugar' in s and 'salt' not in s and ('water' in s or s.startswith('sugar_') or s.startswith('water_')): return 'Water with Sugar'
    return None

for df_e, split in [(id_df_elec, 'ID'), (ood_df_elec, 'OOD')]:
    df_e['electrolyte_group'] = df_e['class_name'].map(electrolyte_group)
    df_e['regime'] = split

id_elec  = id_df_elec[id_df_elec['electrolyte_group'].notna()].copy()
ood_elec = ood_df_elec[ood_df_elec['electrolyte_group'].notna()].copy()

group_order_elec = ['Water with Salt Sugar', 'Water with Sugar', 'Electrolyte']
label_key_elec   = {'Water with Salt Sugar': 'water_salt_sugar', 'Water with Sugar': 'water_sugar', 'Electrolyte': 'electrolyte'}

rows_elec = []
for grp in group_order_elec:
    for regime, df_split in [('ID', id_elec), ('OOD', ood_elec)]:
        g = df_split[df_split['electrolyte_group'] == grp]
        if g.empty: continue
        rows_elec.append({
            'progression': 'Electrolyte Progression', 'label': label_key_elec[grp],
            'complexity': group_order_elec.index(grp) + 1, 'regime': regime,
            'true_carb': float(g['true_carb'].mean()), 'pred_carb': float(g['pred_carb'].mean()),
            'true_fat':  float(g['true_fat'].mean()),  'pred_fat':  float(g['pred_fat'].mean()),
            'true_protein': float(g['true_protein'].mean()), 'pred_protein': float(g['pred_protein'].mean()),
        })

df_progressions_elec = pd.DataFrame(rows_elec)

_DISPLAY_OVERRIDES_ELEC = {
    'water_salt_sugar': 'Water with Salt + Sugar',
    'water_sugar': 'Water with Sugar',
    'electrolyte': 'Electrolyte',
}

def _to_display_name_elec(label):
    key = str(label)
    if key in _DISPLAY_OVERRIDES_ELEC: return _DISPLAY_OVERRIDES_ELEC[key]
    if key in _CLASS_TO_DISPLAY_27: return _CLASS_TO_DISPLAY_27[key]
    if key in DISPLAY_NAME_MAP: return DISPLAY_NAME_MAP[key]
    return key

def _force_wrap_label_elec(s, width=10):
    s = str(s).replace('_',' ').replace(' with ','\nwith ').replace(' and ','\nand ')
    s = re.sub(r'\s+', ' ', s).strip()
    out_lines = []
    for chunk in s.split('\n'):
        if len(chunk) <= width: out_lines.append(chunk)
        else: out_lines.extend(textwrap.wrap(chunk, width=width, break_long_words=True))
    return '\n'.join(out_lines)

# The per-nutrient electrolyte panels drawn here were never saved (the block
# ended in plt.close), so the plotting is removed; only the aggregation above
# is needed, and it feeds panel (d) of the combined figure below.



# ══════════════════════════════════════════════════════════════════════════════
# Polar additives, panel (d)
# ══════════════════════════════════════════════════════════════════════════════


id_df_29  = ID_DF.copy()
ood_df_29 = OOD_DF.copy()

for df_29, regime in [(id_df_29, 'ID'), (ood_df_29, 'OOD')]:
    df_29['class_name'] = df_29['class_name'].astype(str) if 'class_name' in df_29.columns else (df_29['heldout_class'].astype(str) if 'heldout_class' in df_29.columns else pd.Series([''] * len(df_29)))
    for c in numeric_cols_elec:
        df_29[c] = pd.to_numeric(df_29[c], errors='coerce')
    df_29.dropna(subset=numeric_cols_elec, inplace=True)

def progression_step_29(class_name):
    s = str(class_name).lower()
    if 'genelectrolyte' in s:
        m = re.search(r'sugar[_-]?(\d+)cup', s)
        if m:
            cups = int(m.group(1))
            return f'Electrolyte+Sugar ({cups} {"Cup" if cups==1 else "Cups"})'
        return 'Electrolyte'
    if ('water' in s or s.startswith('water_')) and 'salt' in s and 'sugar' in s: return 'Water+Salt+Sugar'
    if ('water' in s or s.startswith('water_')) and 'salt' in s and 'sugar' not in s: return 'Water+Salt'
    if 'sugar' in s and 'salt' not in s and ('water' in s or s.startswith('sugar_') or s.startswith('water_')): return 'Water+Sugar'
    if s == 'water' or (s.startswith('water_') and 'salt' not in s and 'sugar' not in s): return 'Water'
    return None

def step_formal_label_29(step):
    _map = {
        'Water': 'Water', 'Water+Sugar': 'Water +\nSucrose',
        'Water+Salt': 'Water +\nSalt', 'Water+Salt+Sugar': 'Water + Salt\n+ Sucrose',
        'Electrolyte': 'Electrolyte\nDrink',
    }
    if step in _map: return _map[step]
    m = re.search(r'\((\d+)\s+Cup', step)
    if m and step.startswith('Electrolyte+Sugar'):
        cups = int(m.group(1)); pct = 2.22 * cups
        return f'Electrolyte Drink\n+ {pct:.2f}% Sucrose'
    return step

for df_29, regime in [(id_df_29, 'ID'), (ood_df_29, 'OOD')]:
    df_29['step'] = df_29['class_name'].map(progression_step_29)
    df_29['regime'] = regime

all_prog_29 = pd.concat([
    id_df_29[id_df_29['step'].notna()].copy(),
    ood_df_29[ood_df_29['step'].notna()].copy()
], ignore_index=True)
all_prog_29 = all_prog_29.dropna(subset=numeric_cols_elec)
all_prog_29 = all_prog_29[~all_prog_29['step'].isin(['Water', 'Water+Sugar'])].copy()

base_steps_29 = ['Water+Salt', 'Water+Salt+Sugar', 'Electrolyte']
electrolyte_extra_29 = sorted(
    [s for s in all_prog_29['step'].dropna().unique() if s.startswith('Electrolyte+Sugar')],
    key=lambda x: int(re.search(r'\((\d+)\s+Cup', x).group(1)) if re.search(r'\((\d+)\s+Cup', x) else 999,
)
step_order_29 = [s for s in base_steps_29 if s in set(all_prog_29['step'])] + \
                [s for s in electrolyte_extra_29 if s not in base_steps_29]
step_labels_formal_29 = [step_formal_label_29(s) for s in step_order_29]
step_index_29 = {k: i for i, k in enumerate(step_order_29)}

all_prog_29['mae_overall_row'] = np.mean(np.abs(
    all_prog_29[['true_carb','true_fat','true_protein']].to_numpy() -
    all_prog_29[['pred_carb','pred_fat','pred_protein']].to_numpy()
), axis=1)
plot_df_29 = (all_prog_29.groupby(['regime','step'])['mae_overall_row'].mean().reset_index())
plot_df_29['step_idx'] = plot_df_29['step'].map(step_index_29)
plot_df_29 = plot_df_29.sort_values(['regime','step_idx'])

# ══════════════════════════════════════════════════════════════════════════════
# COMBINED FIGURE: mixture progressions (a-c) + polar additives (d)
# ══════════════════════════════════════════════════════════════════════════════
# Formerly two floats: a 1138 pt wide progression figure squeezed into a 516 pt
# figure* (0.45x, so its 8.5 pt type printed at ~4 pt) and a raster electrolyte
# panel at 0.75 column. Merged into one \textwidth figure emitted at 516 pt so
# nothing is rescaled. The original styling is kept throughout -- grey "True"
# bars with black edges, per-nutrient fills for ID, the same fill hatched for
# OOD, wrapped horizontal category labels, and the banded electrolyte panel with
# its point annotations -- only the type sizes and the wrap width are retuned for
# the narrower panels.
PROG_W_PT, PROG_H_PT = 516.0, 82.0

colors_prog = ['#5A9BD5', '#F4A460', '#90C790']

# Panels (a)-(c) plot the identical eight formulations, so spelling the full names
# out three times cost ~37% of the figure height to triplicated text. Each panel is
# a set of progressions, so a step is labelled by what it adds; the group it belongs
# to is read off the separators and the caption. This also restores the original
# horizontal tick labels, which the full names could not keep at this panel width.
# Each tick carries the full cumulative mixture. Set on one rotated line rather
# than wrapped horizontally: a left panel is ~90 pt across 8 ticks, i.e. ~11 pt per
# label, while "Milk+Suc" needs ~17 pt at this size -- horizontal full names would
# require ~2.7 pt type. Rotating lets successive labels stack diagonally, so the
# clearance between them is set by the 40-degree offset rather than by tick pitch.
# One label per progression, wrapped onto two centred lines and placed under the
# middle of its group rather than on each bar. Per-bar labels could only ever be
# the increments ("+Milk", "+Suc.") because a single bar is ~12 pt wide while
# "Milk+Suc" renders at 17.6 pt -- but a whole group spans ~35 pt, so the full
# cumulative name fits there with room to spare, and at larger type.
# (centre_x, label) with groups at ticks 0-2, 3-5, 6-7.
PROG_GROUP_LABELS = [
    (1.0, 'Coffee+\nMilk+Suc'),
    (4.0, 'Tea+\nMilk+Suc'),
    (6.5, 'Milk+\nSuc'),
]
ELEC_SHORT = ['Water\n+Salt', 'Water\n+Salt\n+Suc.', 'Elec.\nDrink',
              'Elec.\n+2.22%', 'Elec.\n+4.44%']
nutrients_prog = ['carb', 'fat', 'protein']
nutrient_names_prog = ['Carbohydrates', 'Fat', 'Protein']
panel_tags_prog = ['(a)', '(b)', '(c)']

zone_cfg_29 = {
    'aqueous':     {'label': 'Aqueous',     'span': (-0.55, 1.5),
                    'face': '#eaf3ec', 'text_color': '#2d6a4f'},
    'electrolyte': {'label': 'Electrolyte', 'span': (1.5, 4.45),
                    'face': '#fdf2e3', 'text_color': '#9c6b1f'},
}

plot_df_29 = plot_df_29.sort_values(['regime', 'step_idx'])
n_steps_29 = len(step_order_29)

with mpl.rc_context({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    # Three sizes only: 6.5 panel titles, 6.0 axis labels, 5.0 for every
    # subordinate element (ticks, legends, group labels, zone captions, point
    # annotations). This previously used eight different sizes from 4.0 to 6.5.
    'font.size': 6, 'axes.labelsize': 6, 'axes.titlesize': 6.5,
    'xtick.labelsize': 5.0, 'ytick.labelsize': 5.0, 'legend.fontsize': 5.0,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 1.6, 'ytick.major.size': 1.6,
    'xtick.major.pad': 1.2, 'ytick.major.pad': 1.2, 'axes.labelpad': 1.6,
    'hatch.linewidth': 0.3,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
}):
    fig = plt.figure(figsize=(PROG_W_PT / 72.0, PROG_H_PT / 72.0))
    gs_p = fig.add_gridspec(1, 4, width_ratios=[0.89, 0.89, 0.89, 1.0],
                            left=0.052, right=0.995, top=0.875, bottom=0.225,
                            wspace=0.34)

    for i_n, (nutrient, nutrient_name, color) in enumerate(
            zip(nutrients_prog, nutrient_names_prog, colors_prog)):
        ax = fig.add_subplot(gs_p[0, i_n])
        labels_p, true_p, id_p, ood_p = [], [], [], []
        for prog_name in progressions:
            d_id = df_progressions[(df_progressions['progression'] == prog_name) &
                                   (df_progressions['regime'] == 'ID')].sort_values('complexity')
            d_ood = df_progressions[(df_progressions['progression'] == prog_name) &
                                    (df_progressions['regime'] == 'OOD')].sort_values('complexity')
            if len(d_id) == 0: continue
            for _, row in d_id.iterrows():
                labels_p.append(row['label']); true_p.append(row[f'true_{nutrient}'])
                id_p.append(row[f'pred_{nutrient}'])
            for _, row in d_ood.iterrows():
                ood_p.append(row[f'pred_{nutrient}'])
        n = min(len(labels_p), len(true_p), len(id_p), len(ood_p))
        labels_p, true_p, id_p, ood_p = labels_p[:n], true_p[:n], id_p[:n], ood_p[:n]
        x_pos = np.arange(n); wp = 0.25
        ax.bar(x_pos - wp, np.abs(true_p), wp, label='True', color='#D9D9D9',
               alpha=0.95, edgecolor='black', linewidth=0.3)
        ax.bar(x_pos,      np.abs(id_p),   wp, label='ID', color=color,
               alpha=0.88, edgecolor='black', linewidth=0.3)
        ax.bar(x_pos + wp, np.abs(ood_p),  wp, label='OOD', color=color,
               alpha=0.88, edgecolor='black', linewidth=0.3, hatch='///')
        ax.set_ylabel(f'{nutrient_name} (g/100 ml)')
        ax.set_title(f'{panel_tags_prog[i_n]} {nutrient_name} Prediction', pad=2.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([])
        for _gx, _glab in PROG_GROUP_LABELS:
            ax.text(_gx, -0.045, _glab, transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=5.0, linespacing=1.0)
        # Separators mark the coffee / tea / milk progressions. They run past the
        # axis into the tick-label band so each group's labels are isolated too.
        for cut in (2.5, 5.5):
            ax.axvline(cut, color='#9a9a9a', linewidth=0.45, ymin=-0.34, ymax=1.0,
                       zorder=1, clip_on=False)
        ax.tick_params(axis='x', pad=1.5)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.grid(alpha=0.28, axis='y', linewidth=0.35)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # (d) polar additives -- original banded styling
    ax_29 = fig.add_subplot(gs_p[0, 3])
    for z, cfg in zone_cfg_29.items():
        x0, x1 = cfg['span']
        ax_29.axvspan(x0, x1, color=cfg['face'], zorder=0)
        ax_29.text((x0 + x1) / 2, 0.965, cfg['label'], ha='center', va='top',
                   fontsize=5.0, color=cfg['text_color'], fontstyle='italic',
                   transform=ax_29.get_xaxis_transform(), zorder=6)

    palette_29 = {
        'ID':  {'color': '#1a6faf', 'marker': 'o', 'ls': '-',  'label': 'ID'},
        'OOD': {'color': '#c0392b', 'marker': 's', 'ls': '--', 'label': 'OOD'},
    }
    for regime in ['ID', 'OOD']:
        d = plot_df_29[plot_df_29['regime'] == regime].sort_values('step_idx')
        if d.empty: continue
        x = d['step_idx'].to_numpy(); y = d['mae_overall_row'].to_numpy()
        cfg = palette_29[regime]
        ax_29.plot(x, y, marker=cfg['marker'], ms=2.6, lw=0.9, color=cfg['color'],
                   ls=cfg['ls'], markeredgecolor='white', markeredgewidth=0.35,
                   label=cfg['label'], zorder=4)
        for xi, yi in zip(x, y):
            yoff = 3.0                    # both above: OOD > ID, so labels never collide
            va = 'bottom'
            ax_29.annotate(f'{yi:.3f}', xy=(xi, yi), xytext=(0, yoff),
                           textcoords='offset points', ha='center', va=va,
                           fontsize=5.0, color=cfg['color'], zorder=5)

    x_id_map = {r['step_idx']: r['mae_overall_row']
                for _, r in plot_df_29[plot_df_29['regime'] == 'ID'].iterrows()}
    x_ood_map = {r['step_idx']: r['mae_overall_row']
                 for _, r in plot_df_29[plot_df_29['regime'] == 'OOD'].iterrows()}
    common_x = sorted(set(x_id_map) & set(x_ood_map))
    if common_x:
        cx = np.array(common_x)
        ax_29.fill_between(cx, [x_id_map[xi] for xi in common_x],
                           [x_ood_map[xi] for xi in common_x],
                           alpha=0.10, color='#7f7f7f', zorder=2)

    ax_29.set_xticks(np.arange(n_steps_29))
    ax_29.set_xticklabels(ELEC_SHORT[:n_steps_29], rotation=0, ha='center',
                          linespacing=0.95)
    ax_29.set_xlim(-0.55, n_steps_29 - 0.45)
    _y29 = plot_df_29['mae_overall_row'].max()
    ax_29.set_ylim(0, _y29 * 1.34)
    ax_29.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    ax_29.set_ylabel('MAE (g/100 ml)')
    ax_29.set_title('(d) Polar Additive Sensitivity', pad=2.5)
    ax_29.grid(axis='y', alpha=0.32, linewidth=0.4, zorder=0)
    ax_29.spines['top'].set_visible(False); ax_29.spines['right'].set_visible(False)
    # Anchored just under the zone captions, centred in the free band above the traces
    # (at the left it sat on the first OOD label).
    leg_29 = ax_29.legend(frameon=True, loc='upper center', bbox_to_anchor=(0.47, 0.88),
                          framealpha=0.92,
                          edgecolor='#c8c8c8', borderpad=0.3, handlelength=1.6,
                          handletextpad=0.4, labelspacing=0.25)
    leg_29.get_frame().set_linewidth(0.4)

    # Legend lives inside panel (a): as a figure-level legend it sat across the
    # top band and collided with panel (b)'s title once the figure was shortened.
    _ax_a = fig.axes[0]
    _h_p, _l_p = _ax_a.get_legend_handles_labels()
    _leg_p = _ax_a.legend(_h_p, _l_p, loc='upper left', ncol=1, frameon=True,
                          framealpha=0.9, edgecolor='#c8c8c8', borderpad=0.25,
                          handlelength=1.2, handletextpad=0.35, labelspacing=0.2)
    _leg_p.get_frame().set_linewidth(0.4)

    _prog_stem = 'progression_comparisons'
    fig.savefig(FIGURES_DIR / f'{_prog_stem}.pdf', pad_inches=0.0)
    fig.savefig(FIGURES_DIR / f'{_prog_stem}.png', dpi=600, pad_inches=0.0)
    print(f'  Saved: {FIGURES_DIR / (_prog_stem + ".pdf")} '
          f'({PROG_W_PT:.0f} x {PROG_H_PT:.0f} pt, no rescale)')
    plt.close(fig)

df_progressions.to_csv(paths.RESULTS / 'fig_mixtures_values.csv', index=False)
pd.set_option('display.width', 200)
print(df_progressions.round(3).to_string(index=False))
print(plot_df_29.round(3).to_string(index=False))
