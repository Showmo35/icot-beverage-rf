"""Single ICOT network, leave-one-class-out evaluation. Not used in the paper (removed in the
revision); table_main.py adds its row only if these runs exist.

For each of the 56 classes, the network is trained on the other 55 and tested on the
held-out class. Early stopping uses 10% of the training captures (stratified by class).
Set ICOT_LOCO_CLASS_IDX=k to run one fold (e.g. as a job-array task); finished folds are
skipped.

Usage: python train_icot_loco.py           (all folds; paper: ICOT_SEED=1, the default)
       ICOT_LOCO_CLASS_IDX=k python train_icot_loco.py
Output: runs/single_network/loco/<class>/{predictions.csv, summary.csv, model_<class>.h5}
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf

import paths
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import pickle

from icot_model import build_icot_with_canonical_supervision
from icot_data import load_all_data_with_canonical

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 80)
print("ICOT with Canonical Supervision: Leave-One-Class-Out Evaluation")
print("=" * 80)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPUs available: {tf.config.list_physical_devices('GPU')}")
print("=" * 80)

# ============================================================
# Configuration
# ============================================================

DATA_FOLDER = None   # captures are read from the Zenodo dataset (paths.DATA)
OUTPUT_DIR = os.environ.get('ICOT_OUTPUT_DIR', str(paths.RUNS / 'single_network' / 'loco'))
USE_CALIBRATION = os.environ.get('ICOT_USE_CALIBRATION', '1') == '1'   # paper preprocessing
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"OUTPUT_DIR      : {OUTPUT_DIR}")
print(f"USE_CALIBRATION : {USE_CALIBRATION}")

# Early stopping holds out VAL_FRAC of the TRAINING captures (stratified by class);
# the test captures are used only for the final evaluation.
VAL_FRAC = float(os.environ.get('ICOT_VAL_FRAC', '0.1'))
_seed_env = os.environ.get('ICOT_SEED', '1').strip()
tf.keras.utils.set_random_seed(int(_seed_env))
print(f"VAL_FRAC        : {VAL_FRAC}   SEED: {_seed_env}")


def make_es_split(X_tr, y_tr, names_tr, seed=42):
    """Return (X_fit, y_fit, X_es, y_es) for early stopping."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(X_tr))
    fit_idx, es_idx = train_test_split(idx, test_size=VAL_FRAC, random_state=seed,
                                       stratify=np.asarray(names_tr))
    pick = lambda d, i: {k: v[i] for k, v in d.items()}
    return X_tr[fit_idx], pick(y_tr, fit_idx), X_tr[es_idx], pick(y_tr, es_idx)

# Define the held-out test classes
# Leave empty [] to perform LOCO on ALL classes
# Updated to train only on remaining 26 classes that haven't been completed yet
TEST_CLASSES = []

# Training hyperparameters
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
PATIENCE = 20
EMBEDDING_DIM = 16  # Dimension for learned embeddings

# Adaptive loss weight parameters
WARMUP_EPOCHS = 20  # Epochs used to transition weights
ALPHA_START = 0.5   # Initial nutrient weight
ALPHA_END = 1.0     # Final nutrient weight
GAMMA_START = 1.0   # Initial canonical weight
GAMMA_END = 0.5     # Final canonical weight


def train_with_adaptive_weights(model, X_train, y_train, X_test, y_test,
                                warmup_epochs, alpha_start, alpha_end,
                                gamma_start, gamma_end, total_epochs,
                                batch_size, learning_rate, patience):
    """
    Train model with gradually changing loss weights by training in stages.
    Each stage uses fixed weights, but weights change across stages.
    """
    epochs_per_stage = 5
    num_stages = (warmup_epochs // epochs_per_stage) + 1
    remaining_epochs = total_epochs - warmup_epochs

    all_history = []
    weight_schedule = []

    print(f"\n  Adaptive training: {num_stages} warmup stages + final stage")
    print(f"  Epochs per stage: {epochs_per_stage}")

    # Warmup stages with changing weights
    for stage in range(num_stages):
        progress = min((stage * epochs_per_stage) / warmup_epochs, 1.0)
        alpha_current = alpha_start + (alpha_end - alpha_start) * progress
        gamma_current = gamma_start - (gamma_start - gamma_end) * progress

        print(f"\n  Stage {stage+1}/{num_stages+1}: α={alpha_current:.3f}, γ={gamma_current:.3f}")

        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss={
                'l0_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                'l1_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                'l2_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                'l3_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                'nutrients': 'mae'
            },
            loss_weights={
                'l0_logits': gamma_current,
                'l1_logits': gamma_current,
                'l2_logits': gamma_current,
                'l3_logits': gamma_current,
                'nutrients': alpha_current
            },
            metrics={
                'l0_logits': ['accuracy'],
                'l1_logits': ['accuracy'],
                'l2_logits': ['accuracy'],
                'l3_logits': ['accuracy'],
                'nutrients': ['mae']
            }
        )

        weight_schedule.append({
            'stage': stage + 1,
            'epochs': epochs_per_stage,
            'alpha': alpha_current,
            'gamma': gamma_current
        })

        history = model.fit(
            X_train,
            {
                'l0_logits': y_train['l0'],
                'l1_logits': y_train['l1'],
                'l2_logits': y_train['l2'],
                'l3_logits': y_train['l3'],
                'nutrients': y_train['nutrients']
            },
            validation_data=(
                X_test,
                {
                    'l0_logits': y_test['l0'],
                    'l1_logits': y_test['l1'],
                    'l2_logits': y_test['l2'],
                    'l3_logits': y_test['l3'],
                    'nutrients': y_test['nutrients']
                }
            ),
            epochs=epochs_per_stage,
            batch_size=batch_size,
            verbose=2
        )
        all_history.append(history.history)

    # Final stage with target weights
    print(f"\n  Stage {num_stages+1}/{num_stages+1} (Final): α={alpha_end:.3f}, γ={gamma_end:.3f}")

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            'l0_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            'l1_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            'l2_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            'l3_logits': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            'nutrients': 'mae'
        },
        loss_weights={
            'l0_logits': gamma_end,
            'l1_logits': gamma_end,
            'l2_logits': gamma_end,
            'l3_logits': gamma_end,
            'nutrients': alpha_end
        },
        metrics={
            'l0_logits': ['accuracy'],
            'l1_logits': ['accuracy'],
            'l2_logits': ['accuracy'],
            'l3_logits': ['accuracy'],
            'nutrients': ['mae']
        }
    )

    weight_schedule.append({
        'stage': num_stages + 1,
        'epochs': remaining_epochs,
        'alpha': alpha_end,
        'gamma': gamma_end
    })

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=patience,
        restore_best_weights=True, verbose=1
    )

    history = model.fit(
        X_train,
        {
            'l0_logits': y_train['l0'],
            'l1_logits': y_train['l1'],
            'l2_logits': y_train['l2'],
            'l3_logits': y_train['l3'],
            'nutrients': y_train['nutrients']
        },
        validation_data=(
            X_test,
            {
                'l0_logits': y_test['l0'],
                'l1_logits': y_test['l1'],
                'l2_logits': y_test['l2'],
                'l3_logits': y_test['l3'],
                'nutrients': y_test['nutrients']
            }
        ),
        epochs=remaining_epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=2
    )
    all_history.append(history.history)

    return all_history, weight_schedule

# ============================================================
# Load Data with Canonical Labels
# ============================================================

print("\n[Step 1/4] Loading OFDM data with canonical labels...")
result = load_all_data_with_canonical(
    data_folder=DATA_FOLDER,
    embedding_dim=EMBEDDING_DIM,
    test_size=0.2,
    random_state=42,
    use_ingredient_aware=True,
    use_calibration=USE_CALIBRATION
)

(X_train_full, X_test_full, y_nutr_train_full, y_nutr_test_full, 
 names_train_full, names_test_full,
 canonical_train_full, canonical_test_full, canonical_meta) = result

# Combine train and test for LOCO splitting
X_ofdm = np.concatenate([X_train_full, X_test_full], axis=0)
y_nutrients = np.concatenate([y_nutr_train_full, y_nutr_test_full], axis=0)
y_class_names = np.concatenate([names_train_full, names_test_full], axis=0)
canonical_l0 = np.concatenate([canonical_train_full['l0'], canonical_test_full['l0']], axis=0)
canonical_l1 = np.concatenate([canonical_train_full['l1'], canonical_test_full['l1']], axis=0)
canonical_l2 = np.concatenate([canonical_train_full['l2'], canonical_test_full['l2']], axis=0)
canonical_l3 = np.concatenate([canonical_train_full['l3'], canonical_test_full['l3']], axis=0)

print(f"\n[Step 2/4] Canonical structure metadata:")
print(f"  L0 classes (water for all beverages): {canonical_meta['n_l0']}")
print(f"  L1 classes (subtype: carbonated, juice, coffee, tea, milk, protein, etc.): {canonical_meta['n_l1']}")
print(f"  L2 classes (added emulsion / electrolyte): {canonical_meta['n_l2']}")
print(f"  L3 classes (ingredient2: sugar, none): {canonical_meta['n_l3']}")

unique_classes, class_counts = np.unique(y_class_names, return_counts=True)
print(f"\n[Step 3/4] Dataset Summary:")
print(f"  Total samples: {len(y_class_names)}")
print(f"  Unique classes: {len(unique_classes)}")
for cls, count in zip(unique_classes[:10], class_counts[:10]):
    print(f"    {cls}: {count} samples")
if len(unique_classes) > 10:
    print(f"    ... and {len(unique_classes) - 10} more classes")

# ============================================================
# Determine classes to perform LOCO on
# ============================================================

# If TEST_CLASSES is empty, perform LOCO on all classes
if len(TEST_CLASSES) == 0:
    classes_to_test = list(unique_classes)
    print(f"\n[Step 4/4] TEST_CLASSES is empty - performing LOCO on ALL {len(classes_to_test)} classes")
else:
    classes_to_test = TEST_CLASSES
    print(f"\n[Step 4/4] Performing LOCO on {len(classes_to_test)} specified classes")
    # Check if test classes exist in dataset
    for test_cls in classes_to_test:
        if test_cls not in unique_classes:
            print(f"\nERROR: Test class '{test_cls}' not found in dataset!")
            print(f"Available classes: {list(unique_classes)}")
            exit(1)

# ------------------------------------------------------------------
# Optional sharding for SLURM job arrays.
#   ICOT_LOCO_CLASS_IDX = index into classes_to_test (e.g. $SLURM_ARRAY_TASK_ID)
# Each LOCO iteration is independent (train on all classes except one), so the
# 56 iterations can run as 56 parallel array tasks instead of sequentially.
# Unset (the default) = run every class in one process, exactly as before.
# ------------------------------------------------------------------
_shard_env = os.environ.get('ICOT_LOCO_CLASS_IDX', '')
IS_SHARD = _shard_env.strip() != ''
if IS_SHARD:
    _shard_idx = int(_shard_env)
    if _shard_idx >= len(classes_to_test):
        print(f"[SHARD] index {_shard_idx} >= {len(classes_to_test)} classes - nothing to do.")
        raise SystemExit(0)
    classes_to_test = [classes_to_test[_shard_idx]]
    print(f"[SHARD] task {_shard_idx} -> single class: {classes_to_test[0]}")

print("=" * 80)

# Store all results
all_results = []

# ============================================================
# Perform LOCO for each test class individually
# ============================================================

for class_idx, test_class in enumerate(classes_to_test):
    print(f"\n{'='*80}")
    print(f"LOCO ITERATION {class_idx + 1}/{len(classes_to_test)}")
    print(f"TEST CLASS: {test_class}")
    print(f"Training on all classes EXCEPT: {test_class}")
    print(f"{'='*80}")
    
    # Skip if already trained (check with sanitized class name)
    test_class_clean = test_class.replace('/', '_').replace(' ', '_')
    output_path = os.path.join(OUTPUT_DIR, test_class_clean)
    if os.path.exists(output_path):
        print(f"\n⚠️  Results already exist for {test_class} at {output_path}")
        print(f"   Skipping to avoid overwriting existing results...")
        continue
    
    # Create train/test split for this specific class
    test_mask = y_class_names == test_class
    train_mask = ~test_mask
    
    X_train = X_ofdm[train_mask]
    X_test = X_ofdm[test_mask]
    y_nutr_train = y_nutrients[train_mask]
    y_nutr_test = y_nutrients[test_mask]
    names_train = y_class_names[train_mask]
    names_test = y_class_names[test_mask]
    
    # Canonical labels for train/test
    y_train = {
        'nutrients': y_nutr_train,
        'l0': canonical_l0[train_mask],
        'l1': canonical_l1[train_mask],
        'l2': canonical_l2[train_mask],
        'l3': canonical_l3[train_mask],
    }
    
    y_test = {
        'nutrients': y_nutr_test,
        'l0': canonical_l0[test_mask],
        'l1': canonical_l1[test_mask],
        'l2': canonical_l2[test_mask],
        'l3': canonical_l3[test_mask],
    }
    
    print(f"\n  Training samples: {len(X_train)} ({len(np.unique(names_train))} classes)")
    print(f"  Test samples: {len(X_test)} (from {test_class})")
    print(f"\n  Training classes (first 10):")
    for cls in sorted(np.unique(names_train))[:10]:
        count = np.sum(names_train == cls)
        print(f"    {cls}: {count} samples")
    if len(np.unique(names_train)) > 10:
        print(f"    ... and {len(np.unique(names_train)) - 10} more classes")
    
    # Build model
    print(f"\n  Building ICOT model with canonical supervision...")
    model = build_icot_with_canonical_supervision(
        n_l0=canonical_meta['n_l0'],
        n_l1=canonical_meta['n_l1'],
        n_l2=canonical_meta['n_l2'],
        n_l3=canonical_meta['n_l3'],
        n_nutrients=3,
        d_model=256,
        d_canonical_embed=EMBEDDING_DIM,
        n_heads=8,
        n_layers=4,
        ff_dim=1024,
        dropout=0.3
    )

    # Train model with adaptive loss weighting
    print(f"\n  Training model (max {EPOCHS} epochs with adaptive weighting)...")
    X_fit, y_fit, X_es, y_es = make_es_split(X_train, y_train, names_train)
    print(f"  early-stopping split: fit={len(X_fit)} es={len(X_es)} (test unseen during training)")
    all_history, weight_schedule = train_with_adaptive_weights(
        model=model,
        X_train=X_fit,
        y_train=y_fit,
        X_test=X_es,
        y_test=y_es,
        warmup_epochs=WARMUP_EPOCHS,
        alpha_start=ALPHA_START,
        alpha_end=ALPHA_END,
        gamma_start=GAMMA_START,
        gamma_end=GAMMA_END,
        total_epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        patience=PATIENCE
    )

    total_epochs_trained = sum(len(h['loss']) for h in all_history)
    
    # Create output directory for this specific test class
    test_class_clean = test_class.replace('/', '_').replace(' ', '_')
    class_output_dir = os.path.join(OUTPUT_DIR, test_class_clean)
    os.makedirs(class_output_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(class_output_dir, f'model_{test_class_clean}.h5')
    model.save_weights(model_path)
    print(f"\n  Model saved: {model_path}")
    
    # Predict
    print(f"\n  Evaluating on test set ({test_class})...")
    predictions = model.predict(X_test, verbose=0)
    
    # Extract predictions (handle dict or list/tuple outputs)
    if isinstance(predictions, dict):
        predictions_map = predictions
    else:
        predictions_map = dict(zip(model.output_names, predictions))
    
    y_l0_logits_pred = predictions_map['l0_logits']
    y_l1_logits_pred = predictions_map['l1_logits']
    y_l2_logits_pred = predictions_map['l2_logits']
    y_l3_logits_pred = predictions_map['l3_logits']
    y_nutr_pred = predictions_map['nutrients']
    
    # Convert logits to class predictions
    y_l0_pred = np.argmax(y_l0_logits_pred, axis=-1)
    y_l1_pred = np.argmax(y_l1_logits_pred, axis=-1)
    y_l2_pred = np.argmax(y_l2_logits_pred, axis=-1)
    y_l3_pred = np.argmax(y_l3_logits_pred, axis=-1)
    
    # Evaluate nutrients
    mae_carb = mean_absolute_error(y_nutr_test[:, 0], y_nutr_pred[:, 0])
    mae_fat = mean_absolute_error(y_nutr_test[:, 1], y_nutr_pred[:, 1])
    mae_protein = mean_absolute_error(y_nutr_test[:, 2], y_nutr_pred[:, 2])
    mae_overall = np.mean([mae_carb, mae_fat, mae_protein])
    
    r2_carb = r2_score(y_nutr_test[:, 0], y_nutr_pred[:, 0])
    r2_fat = r2_score(y_nutr_test[:, 1], y_nutr_pred[:, 1])
    r2_protein = r2_score(y_nutr_test[:, 2], y_nutr_pred[:, 2])
    
    # Evaluate canonical predictions
    acc_l0 = accuracy_score(y_test['l0'], y_l0_pred)
    acc_l1 = accuracy_score(y_test['l1'], y_l1_pred)
    acc_l2 = accuracy_score(y_test['l2'], y_l2_pred)
    acc_l3 = accuracy_score(y_test['l3'], y_l3_pred)
    
    print(f"\n{'='*80}")
    print(f"RESULTS FOR TEST CLASS: {test_class}")
    print(f"{'='*80}")
    print(f"  Nutrient MAE:")
    print(f"    Carbohydrates: {mae_carb:.4f}")
    print(f"    Fat: {mae_fat:.4f}")
    print(f"    Protein: {mae_protein:.4f}")
    print(f"    Overall: {mae_overall:.4f}")
    print(f"\n  Nutrient R²:")
    print(f"    Carbohydrates: {r2_carb:.4f}")
    print(f"    Fat: {r2_fat:.4f}")
    print(f"    Protein: {r2_protein:.4f}")
    print(f"\n  Canonical Prediction Accuracy:")
    print(f"    L0 (base): {acc_l0:.4f}")
    print(f"    L1 (subtype): {acc_l1:.4f}")
    print(f"    L2 (ingredient1): {acc_l2:.4f}")
    print(f"    L3 (ingredient2): {acc_l3:.4f}")
    print(f"\n  Epochs trained: {total_epochs_trained}")
    print(f"{'='*80}")
    
    # Store results for this class
    results_summary = {
        'test_class': test_class,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'n_train_classes': len(np.unique(names_train)),
        'mae_carb': mae_carb,
        'mae_fat': mae_fat,
        'mae_protein': mae_protein,
        'mae_overall': mae_overall,
        'r2_carb': r2_carb,
        'r2_fat': r2_fat,
        'r2_protein': r2_protein,
        'acc_l0': acc_l0,
        'acc_l1': acc_l1,
        'acc_l2': acc_l2,
        'acc_l3': acc_l3,
        'epochs_trained': total_epochs_trained
    }
    all_results.append(results_summary)
    
    # Save detailed predictions
    results_df = pd.DataFrame({
        'sample_idx': np.arange(len(y_nutr_test)),
        'class_name': names_test,
        'true_l0': y_test['l0'],
        'pred_l0': y_l0_pred,
        'true_l1': y_test['l1'],
        'pred_l1': y_l1_pred,
        'true_l2': y_test['l2'],
        'pred_l2': y_l2_pred,
        'true_l3': y_test['l3'],
        'pred_l3': y_l3_pred,
        'true_carb': y_nutr_test[:, 0],
        'pred_carb': y_nutr_pred[:, 0],
        'true_fat': y_nutr_test[:, 1],
        'pred_fat': y_nutr_pred[:, 1],
        'true_protein': y_nutr_test[:, 2],
        'pred_protein': y_nutr_pred[:, 2],
        'error_carb': np.abs(y_nutr_test[:, 0] - y_nutr_pred[:, 0]),
        'error_fat': np.abs(y_nutr_test[:, 1] - y_nutr_pred[:, 1]),
        'error_protein': np.abs(y_nutr_test[:, 2] - y_nutr_pred[:, 2]),
    })
    predictions_path = os.path.join(class_output_dir, 'predictions.csv')
    results_df.to_csv(predictions_path, index=False)
    print(f"\nPredictions saved: {predictions_path}")
    
    # Save training history
    history_path = os.path.join(class_output_dir, 'history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump({'training_history': all_history, 'weight_schedule': weight_schedule}, f)
    print(f"Training history saved: {history_path}")
    
    # Save individual class summary
    summary_df = pd.DataFrame([results_summary])
    summary_path = os.path.join(class_output_dir, 'summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved: {summary_path}")
    
    # Clear model from memory
    del model
    tf.keras.backend.clear_session()

# ============================================================
# Save aggregated results
# ============================================================

# Array-shard runs each hold a single class, so they must NOT write the shared
# cross-class summary (56 tasks would race on the same file). Aggregate after
# the array completes with:  python3 aggregate_loco.py
if IS_SHARD:
    print("\n[SHARD] done. Skipping cross-class aggregation; "
          "run aggregate_loco.py once the whole array has finished.")
    raise SystemExit(0)

# Save all results in one file
all_results_df = pd.DataFrame(all_results)
all_results_path = os.path.join(OUTPUT_DIR, 'loco_all_classes_summary.csv')
all_results_df.to_csv(all_results_path, index=False)
print(f"\n{'='*80}")
print(f"All LOCO results saved: {all_results_path}")
print(f"{'='*80}")

# Print aggregate statistics
print(f"\nAGGREGATE STATISTICS ACROSS ALL {len(classes_to_test)} CLASSES:")
print(f"{'='*80}")

# Check if mae_overall exists in dataframe (may be missing in older runs)
if 'mae_overall' in all_results_df.columns:
    print(f"  Average MAE Overall: {all_results_df['mae_overall'].mean():.4f} ± {all_results_df['mae_overall'].std():.4f}")
else:
    # Calculate from components if missing
    mae_overall_mean = all_results_df[['mae_carb', 'mae_fat', 'mae_protein']].mean(axis=1).mean()
    mae_overall_std = all_results_df[['mae_carb', 'mae_fat', 'mae_protein']].mean(axis=1).std()
    print(f"  Average MAE Overall: {mae_overall_mean:.4f} ± {mae_overall_std:.4f}")

if 'r2_carb' in all_results_df.columns:
    print(f"  Average R² Carb: {all_results_df['r2_carb'].mean():.4f} ± {all_results_df['r2_carb'].std():.4f}")
if 'r2_fat' in all_results_df.columns:
    print(f"  Average R² Fat: {all_results_df['r2_fat'].mean():.4f} ± {all_results_df['r2_fat'].std():.4f}")
if 'r2_protein' in all_results_df.columns:
    print(f"  Average R² Protein: {all_results_df['r2_protein'].mean():.4f} ± {all_results_df['r2_protein'].std():.4f}")
    
if 'acc_l0' in all_results_df.columns:
    print(f"\n  Average Canonical Accuracy:")
    print(f"    L0 (base): {all_results_df['acc_l0'].mean():.4f} ± {all_results_df['acc_l0'].std():.4f}")
if 'acc_l1' in all_results_df.columns:
    print(f"    L1 (subtype): {all_results_df['acc_l1'].mean():.4f} ± {all_results_df['acc_l1'].std():.4f}")
if 'acc_l2' in all_results_df.columns:
    print(f"    L2 (ingredient1): {all_results_df['acc_l2'].mean():.4f} ± {all_results_df['acc_l2'].std():.4f}")
if 'acc_l3' in all_results_df.columns:
    print(f"    L3 (ingredient2): {all_results_df['acc_l3'].mean():.4f} ± {all_results_df['acc_l3'].std():.4f}")

print(f"\nAll results saved in: {OUTPUT_DIR}/")
print("=" * 80)
