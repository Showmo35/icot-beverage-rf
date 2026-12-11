# ICOT: Composition-Aware Macronutrient Estimation in Beverages via Multi-Channel OFDM RF Sensing

This repository holds the code for the paper *Composition-Aware Macronutrient Estimation in Beverages via Multi-Channel OFDM RF Sensing* (I. A. Showmik and K. Srinivasan, submitted to the IEEE Internet of Things Journal). It contains only what produces the paper's results.

**Dataset:** ICOT Beverage RF Dataset, version 2, Zenodo, [doi:10.5281/zenodo.25027292](https://doi.org/10.5281/zenodo.25027292). It holds the 29,210 beverage captures the paper's models were trained on and 1,185 air references, all measured with a WARP v3 SDR over the eleven 2.4 GHz channels. All 56 classes are trained on and reported. Version 1 lacks the 790 chocolate-milk captures and cannot reproduce the paper.

## Setup

1. Install the dependencies:
   ```bash
   python -m venv .venv && source .venv/bin/activate      # Python 3.10
   pip install -r requirements.txt
   ```
2. Download `ICOT_Beverage_RF_v2.zip` from the Zenodo record and extract it into `data/`, so that `data/ICOT_Beverage_RF_v2/metadata/captures.csv` exists.
3. Build the caches:
   ```bash
   cd src && python prepare_data.py
   ```

Two environment variables override the default locations:
- `ICOT_DATA`: the extracted dataset (default `data/ICOT_Beverage_RF_v2`).
- `ICOT_WORK`: where caches, trained models, results, and figures are written (default `work/`).

`prepare_data.py` checks the class table against the dataset metadata. It then writes the preprocessed arrays to `work/cache/`. The captures are read in the same order as the original loader, so the seeded splits reproduce the paper's exactly.

## Reproducing the paper

`scripts/reproduce.sh` runs every step in order. All scripts live in `src/` and are run from there. Table and figure numbers refer to the revised paper; "S-" numbers refer to its supplementary material.

| Paper | Script(s) | Output (`work/`) |
|---|---|---|
| Preprocessing (Sec. IV; Suppl. Sec. S-I) | `prepare_data.py`, `data_utils.py` | `cache/arrays_calib{0,1}.npz` |
| ICOT-RF and phys-GBM, i.e. ICOT-ens (Sec. III-C, III-D) | `icot_rf.py` (seeds 1–6), `phys_models.py` | `results/icot_rf/`, `results/phys_models/` |
| Fig. 2 (sucrose spectra), Fig. 3 (PCA: caffeinated, carbonated, sucrose) | `fig_spectra_pca.py` | `figures/standalone_sugar_additives_all11_channels.pdf`, `figures/pca_3panel.pdf` |
| Table I (mixing linearity, group medians); Table S-II (per mixture) | `mixing_check.py` | `results/mixing_check_groups.csv`, `results/mixing_check.csv` |
| Table II (dataset sessions) | `sessions.py` | `results/sessions.csv` |
| Baselines (Table III) | `baselines.py` | `results/e3_calib1_*` |
| Table III, OOD-LOCO columns; ICOT-ens vs. phys-GBM | `table_main.py` | `results/table_main.csv`, `results/ens_per_class.csv` |
| Table III, training-mean row; phys-GBM averaged with each baseline; per-nutrient R² (Sec. VI-A) | `baseline_refs.py` | `results/review3_baselines.csv` |
| Table III, block ID / T3 / T4 columns | `icot_ens_splits.py`, `baselines.py --split`, `table_splits.py` | `results/table_splits.csv` |
| T2 (unseen milk fat × sucrose combinations) | `t2_milk_cells.py` | `results/t2_milk_cells.csv` |
| Error by ground-truth source; per-serving error (Sec. VI-A) | `ground_truth_groups.py` | `results/ground_truth_groups.csv` |
| Table IV (other networks in the ICOT-RF slot; no mixing; one member) | `icot_rf.py --backbone`, `icot_rf.py --config nomix`, `swap_table.py` | `results/swap_table.csv` |
| Interventions on ICOT-RF (Table V, Table S-III) | `rf_interventions_nested.py` | `results/rf_extras_interv.csv` |
| Driver accuracy of ICOT-RF (Sec. VI-C; Tup. column of Table S-I) | `rf_driver_acc.py` | `results/rf_driver_acc.csv` |
| Fig. 6 (ICOT-ens on mixtures; OOD = LOCO seeds 4–6, ID = block ID seeds 1–3) | `fig_mixtures.py` | `figures/progression_comparisons.pdf`, `results/fig_mixtures_values.csv` |
| Inference cost (Sec. VI-D) | `edge_cost.py` | `results/edge_cost.csv`, `results/i3_int8_acc.csv` |
| Thermal test (Sec. VI-D, Table S-VIII) | `temperature_eval.py` (needs `ICOT_TEMP`) | `results/temp_eval_<label>.csv` |
| Threats to validity (Sec. VII) | `air_drift.py`, `drift_injection.py`, `session_shift.py`, `separability.py` | `results/air_drift.json`, `results/drift_injection/`, … |
| Round-3 analyses (Sec. VI-A, VI-B, VII; Table S-IX): clean nested fusion weight, phys-GBM on mixed spectra, leave-one-session-out over all 19 sessions, linear-magnitude mixing control | `review3.py` (with `icot_rf.py --config linmix`) | `results/review3/`, `results/review3_{nested,gbmmix,linmix}.csv`, `results/review3_loso19.csv.gz` |
| Nested fusion weight, earlier variant (Table S-IV) | `rf_interventions_nested.py` | `results/rf_extras_nested.csv` |
| Recipe swaps on T3/T4 (Table S-V); sessions (Tables S-VI, S-VII) | `splits_extra.py`, `table_main.py`, `sessions.py` | `results/splits_extra_{swap,loso}.csv` |
| Factorial ablation of the compact encoder (Table S-X) | `ablation.py`, `ablation_stats.py` | `results/e1/` |
| Supplementary tables S-I to S-X (LaTeX) | `table_supplement.py` | `results/appendix_per_class.tex`, `results/supp_tables.tex` |

Table VI (comparison with prior RF liquid-sensing systems) is compiled from the literature and has no script.

Round-3 analyses (`review3.py`, run as an index array, then `--summarize`; no change to the ICOT-ens recipe; LOCO MAE in g/100 ml):
- **Clean nested fusion weight (N2):** per LOCO fold, the weight of phys-GBM is chosen on training classes that no ICOT-RF member saw in training or early stopping (one member per inner group, phys-GBM refit without the group): 0.500, p = 0.0016 vs. phys-GBM. It replaces the earlier variant of `rf_interventions_nested.py`, which chose the weight on the members' early-stopping classes (0.514).
- **phys-GBM on mixed spectra (G):** phys-GBM trained on the same dB blends as ICOT-RF (0.513).
- **Leave-one-session-out over 19 sessions (S):** every capture of one session held out; ICOT-ens 0.640 vs. phys-GBM 0.712.
- **Linear-magnitude mixing (L):** `icot_rf.py --config linmix` blends linear magnitudes instead of dB (control for the mixing rule); `review3.py --summarize` compares it with the full recipe.

`baseline_refs.py` and `rf_driver_acc.py` only read saved predictions and models (no training): `baseline_refs.py` needs the per-capture LOCO predictions that `baselines.py` writes to `results/e3_calib1_loco_preds.npz`; `rf_driver_acc.py` reloads the saved ICOT-RF members of seeds 4–6.

**Not used in the paper.** The original single ICOT network was removed from the paper in the revision. Its scripts are kept for reference and are not needed for any reported result: `train_icot_id.py`, `train_icot_loco.py`, `icot_model.py`, `icot_data.py`, `model_layers.py`, `fig_single_network.py` (formerly Fig. 5), `interventions.py`, `interventions_id.py`, `interventions_stats.py` (interventions on the single network; Table V now reports ICOT-RF), and `single_network_numbers.py`. `table_main.py` adds a single-network row only if its runs exist in `work/runs/single_network/`.

Shared modules:
- `paths.py`: file locations.
- `class_info.py`: per-class labels and display names.
- `canonical_audit.csv`: the L0–L3 tuple of each class.
- `splits.py`: LOCO, block ID, T3, and T4.
- `seed_results.py`, `loco_stats.py`: reading results and computing statistics.

## Notes

- **Compute:**
  - ICOT-RF, phys-GBM, the ablation, and the baselines run on CPU.
  - The per-fold loops are independent. The scripts take `--folds`, `--index` or `--shard`, so the loops can run as cluster job arrays.
  - The single ICOT network (not in the paper) needs a GPU: one LOCO fold takes about 2.3 GPU-hours. `scripts/reproduce.sh` trains it only if `ICOT_SINGLE` is set.
- **Seeds:** Table III reports ICOT-ens and ICOT-RF on seeds 4–6 in the LOCO columns and on seeds 1–3 in the block ID, T3 and T4 columns. Seeds 1–3 were used to choose the pairing and the equal weights. `table_main.py` also reports all six seeds.
- **ICOT-phys:** `phys_models.py` and `icot_ens_splits.py` also train ICOT-phys, a variant that is not reported. It is kept so that each run, including its random-number stream, is the one that produced the paper's numbers. phys-GBM itself is deterministic.
- **Temperature:** the thermal captures are not part of the released dataset. `temperature_eval.py` reads them from the folder named by `ICOT_TEMP`; `scripts/reproduce.sh` skips this step when it is unset.
- **Chocolate milk:** a regular class, trained on and reported like the other 55 (56 LOCO folds).
- **Class keys:** the code identifies classes by internal keys (e.g. `milk_2_Sugar_3Cup`). `class_info.CLASS_ID` maps each key to the dataset's `class_id`.

## License and citation

The code is released under the MIT License (`LICENSE`) and the dataset under CC BY 4.0. If you use either, please cite the paper and the dataset (`CITATION.cff`).
