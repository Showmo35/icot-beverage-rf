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

`scripts/reproduce.sh` runs every step in order. All scripts live in `src/` and are run from there.

| Paper | Script(s) | Output (`work/`) |
|---|---|---|
| Preprocessing (Sec. IV) | `prepare_data.py`, `data_utils.py` | `cache/arrays_calib{0,1}.npz` |
| Single ICOT network (Sec. III, VI-A) | `train_icot_id.py`, `train_icot_loco.py` (`icot_model.py`, `icot_data.py`) | `runs/single_network/` |
| ICOT-RF and phys-GBM, i.e. ICOT-ens (Sec. III-E) | `icot_rf.py` (seeds 1–6), `phys_models.py` | `results/icot_rf/`, `results/phys_models/` |
| Baselines (Table II) | `baselines.py` | `results/e3_calib1_*` |
| Table II, OOD-LOCO columns; ICOT-ens vs. phys-GBM | `table_main.py` | `results/table_main.csv` |
| Table II, block ID / T3 / T4 columns | `icot_ens_splits.py`, `baselines.py --split`, `table_splits.py` | `results/table_splits.csv` |
| T2 (unseen milk fat × sucrose combinations) | `t2_milk_cells.py` | `results/t2_milk_cells.csv` |
| Error by ground-truth source; per-serving error | `ground_truth_groups.py` | `results/ground_truth_groups.csv` |
| Recipe table, Table III (other networks in the ICOT-RF slot; no mixing; one member) | `icot_rf.py --backbone`, `icot_rf.py --config nomix`, `swap_table.py` | `results/swap_table.csv` |
| Factorial ablation (Table IV) | `ablation.py`, `ablation_stats.py` | `results/e1/` |
| Interventions (Table V) | `interventions.py`, `interventions_id.py`, `interventions_stats.py` | `results/e2_single_network_*` |
| Single-network numbers (Sec. VI-A, VI-E) | `single_network_numbers.py` | `results/single_network_numbers.json` |
| Inference cost (Sec. VI-E) | `edge_cost.py` | `results/edge_cost.csv`, `results/i3_int8_acc.csv` |
| Sessions (Table I, Sec. V) | `sessions.py` | `results/sessions.csv` |
| Threats to validity (Sec. VII) | `air_drift.py`, `drift_injection.py`, `session_shift.py`, `separability.py` | `results/air_drift.json`, `results/drift_injection/`, … |
| Supplement: interventions on ICOT-RF; nested fusion weight | `rf_interventions_nested.py` | `results/rf_extras_{interv,nested}.csv` |
| Supplement: recipe swaps on T3/T4; leave-one-session-out | `splits_extra.py` | `results/splits_extra_{swap,loso}.csv` |
| Supplement: linearity of dB mixing on real mixtures | `mixing_check.py` | `results/mixing_check.csv` |
| Supplement: temperature | `temperature_eval.py` (needs `ICOT_TEMP`) | `results/temp_eval_<label>.csv` |
| Supplementary tables | `table_supplement.py` | `results/supp_tables.tex` |
| Fig. 2 | `fig_spectra_pca.py` | `figures/standalone_sugar_additives_all11_channels.pdf`, `figures/pca_2panel.pdf` |
| Fig. 5 | `fig_single_network.py` | `figures/id_performance.pdf` |
| Fig. 6 | `fig_mixtures.py` | `figures/progression_comparisons.pdf` |

Shared modules:
- `paths.py`: file locations.
- `class_info.py`: per-class labels and display names.
- `canonical_audit.csv`: the L0–L3 tuple of each class.
- `splits.py`: LOCO, block ID, T3, and T4.
- `seed_results.py`, `loco_stats.py`: reading results and computing statistics.
- `model_layers.py`: positional encoding.

## Notes

- **Compute:**
  - The single ICOT network needs a GPU: one LOCO fold takes about 2.3 GPU-hours.
  - ICOT-RF, phys-GBM, the ablation, and the baselines run on CPU.
  - The per-fold loops are independent. `train_icot_loco.py` takes `ICOT_LOCO_CLASS_IDX`, and the other scripts take `--folds` or `--index`, so the loops can run as cluster job arrays.
- **Seeds:** Table II reports ICOT-ens and ICOT-RF on seeds 4–6 in the LOCO columns and on seeds 1–3 in the block ID, T3 and T4 columns. Seeds 1–3 were used to choose the pairing and the equal weights. `table_main.py` also reports all six seeds.
- **ICOT-phys:** `phys_models.py` and `icot_ens_splits.py` also train ICOT-phys, a variant that is not reported. It is kept so that each run, including its random-number stream, is the one that produced the paper's numbers. phys-GBM itself is deterministic.
- **Temperature:** the thermal captures are not part of the released dataset. `temperature_eval.py` reads them from the folder named by `ICOT_TEMP`; `scripts/reproduce.sh` skips this step when it is unset.
- **Chocolate milk:** a regular class, trained on and reported like the other 55 (56 LOCO folds).
- **Class keys:** the code identifies classes by internal keys (e.g. `milk_2_Sugar_3Cup`). `class_info.CLASS_ID` maps each key to the dataset's `class_id`.

## License and citation

The code is released under the MIT License (`LICENSE`) and the dataset under CC BY 4.0. If you use either, please cite the paper and the dataset (`CITATION.cff`).
