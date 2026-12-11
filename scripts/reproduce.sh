#!/usr/bin/env bash
# Reproduces every result of the paper, in order. Run from the repository root after
# downloading the dataset (see README). Steps are serial here; on a cluster, run the
# per-fold loops as job arrays (each iteration is independent).
#
# Compute: everything runs on CPU (ICOT-RF: minutes per fold on 8 cores). The single ICOT
# network, removed from the paper in the revision, is trained only if ICOT_SINGLE is set
# (GPU, about 2.3 GPU-hours per LOCO fold).
set -euo pipefail
cd "$(dirname "$0")/../src"

python prepare_data.py                                    # cache + metadata from the Zenodo record

# ICOT-ens components: ICOT-RF (seeds 1-6) and phys-GBM
for s in 1 2 3 4 5 6; do python icot_rf.py --config full --input cal --folds 0-55 --seed $s; done
python phys_models.py --folds 0-55 --seed 1

# Fig. 6a: other networks in the ICOT-RF slot and ICOT-RF without mixing (seeds 4-6);
# linear-magnitude mixing control (round 3, review3.py)
for s in 4 5 6; do
  for b in A0 A1 A8 D_mlp; do python icot_rf.py --backbone $b --input cal --folds 0-55 --seed $s; done
  python icot_rf.py --config nomix --input cal --folds 0-55 --seed $s
  python icot_rf.py --config linmix --input cal --folds 0-55 --seed $s
done

# Baselines on LOCO + random ID, and on block ID, T3, T4
python baselines.py --calib 1
for sp in idblock t3 t4; do python baselines.py --calib 1 --split $sp; done

# ICOT-ens on the other splits (13 folds x 3 seeds)
for i in $(seq 0 38); do python icot_ens_splits.py --index $i; done
python icot_ens_splits.py --summarize

# Factorial ablation (Fig. 6b; Table S-X for reference): 69 split folds per group
for g in core rest; do for i in $(seq 0 68); do python ablation.py --group $g --index $i; done; done
python ablation.py --params
python ablation.py --summarize
python ablation_stats.py

# Interventions on ICOT-RF (Table IV, Table S-III) + nested fusion weight (Table S-IV);
# driver accuracy of ICOT-RF (Sec. VI-C, Table S-I); no retraining
python rf_interventions_nested.py
python rf_interventions_nested.py --summarize
python rf_driver_acc.py
python rf_driver_acc.py --summarize

# Round 3: clean nested weight, phys-GBM on mixed spectra, leave-one-session-out over 19 sessions
for i in $(seq 0 280); do python review3.py --index $i; done
python review3.py --summarize

# Round 4 (Table III): every baseline under leave-one-session-out (T5 column), phys-GBM + mixing
# on all splits; --summarize also reads the review3.py G outputs (LOCO row)
for i in $(seq 0 50); do python review4.py --index $i; done
python review4.py --summarize

# Swaps on T3/T4 + leave-one-session-out on the multi-session classes (reference tables, not in the
# submitted paper); mixing (Table I; per-mixture Table S-II for reference)
for i in $(seq 0 146); do python splits_extra.py --index $i; done
python splits_extra.py --summarize
python mixing_check.py
if [ -n "${ICOT_TEMP:-}" ]; then                         # thermal captures, not in the released dataset
  for l in 0.666 2.22; do python temperature_eval.py --sugar_label $l; done
fi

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
python baseline_refs.py
python table_splits.py
python t2_milk_cells.py
python ground_truth_groups.py
python swap_table.py
python table_supplement.py

# Figures
python fig_spectra_pca.py                                 # Figs. 2 and 3
python fig_ablation.py                                    # Fig. 6 (after swap_table.py, review3.py, ablation.py)
python fig_mixtures.py                                    # Fig. 7

# Not used in the paper: the original single ICOT network (removed in the revision)
if [ -n "${ICOT_SINGLE:-}" ]; then
  python train_icot_id.py
  for k in $(seq 0 55); do ICOT_LOCO_CLASS_IDX=$k python train_icot_loco.py; done
  python interventions.py --run single_network
  python interventions.py --run single_network --merge
  python interventions_id.py --run single_network
  python interventions_stats.py
  python single_network_numbers.py
  python fig_single_network.py
fi
