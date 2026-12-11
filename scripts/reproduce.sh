#!/usr/bin/env bash
# Reproduces every result of the paper, in order. Run from the repository root after
# downloading the dataset (see README). Steps are serial here; on a cluster, run the
# per-fold loops as job arrays (each iteration is independent).
#
# Compute: the single ICOT network needs a GPU (about 2.3 GPU-hours per LOCO fold);
# everything else runs on CPU (ICOT-RF: minutes per fold on 8 cores).
set -euo pipefail
cd "$(dirname "$0")/../src"

python prepare_data.py                                    # cache + metadata from the Zenodo record

# Single ICOT network (Sec. VI-A, Fig. 5, Table II single-network row, Table IV)
python train_icot_id.py
for k in $(seq 0 55); do ICOT_LOCO_CLASS_IDX=$k python train_icot_loco.py; done

# ICOT-ens components: ICOT-RF (seeds 1-6) and phys-GBM
for s in 1 2 3 4 5 6; do python icot_rf.py --config full --input cal --folds 0-55 --seed $s; done
python phys_models.py --folds 0-55 --seed 1

# Recipe table (Table III): other networks in the ICOT-RF slot and ICOT-RF without mixing (seeds 4-6)
for s in 4 5 6; do
  for b in A0 A1 A8 D_mlp; do python icot_rf.py --backbone $b --input cal --folds 0-55 --seed $s; done
  python icot_rf.py --config nomix --input cal --folds 0-55 --seed $s
done

# Baselines on LOCO + random ID, and on block ID, T3, T4
python baselines.py --calib 1
for sp in idblock t3 t4; do python baselines.py --calib 1 --split $sp; done

# ICOT-ens on the other splits (13 folds x 3 seeds)
for i in $(seq 0 38); do python icot_ens_splits.py --index $i; done
python icot_ens_splits.py --summarize

# Factorial ablation (Table IV): 69 split folds per group
for g in core rest; do for i in $(seq 0 68); do python ablation.py --group $g --index $i; done; done
python ablation.py --params
python ablation.py --summarize
python ablation_stats.py

# Supplement: interventions on ICOT-RF + nested fusion weight; swaps on T3/T4 + leave-one-session-out
python rf_interventions_nested.py
python rf_interventions_nested.py --summarize
for i in $(seq 0 146); do python splits_extra.py --index $i; done
python splits_extra.py --summarize
python mixing_check.py
if [ -n "${ICOT_TEMP:-}" ]; then                         # thermal captures, not in the released dataset
  for l in 0.666 2.22; do python temperature_eval.py --sugar_label $l; done
fi

# Interventions (Table V)
python interventions.py --run single_network
python interventions.py --run single_network --merge
python interventions_id.py --run single_network
python interventions_stats.py

# Threats to validity and inference cost
python air_drift.py
python drift_injection.py --folds 0-55
python drift_injection.py --summarize
python session_shift.py
python separability.py
python sessions.py
python edge_cost.py --acc

# Tables and numbers quoted in the text
python table_main.py
python table_splits.py
python t2_milk_cells.py
python ground_truth_groups.py
python single_network_numbers.py
python swap_table.py
python table_supplement.py

# Figures
python fig_spectra_pca.py
python fig_single_network.py
python fig_mixtures.py
