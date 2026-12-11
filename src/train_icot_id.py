"""Single ICOT network, in-distribution evaluation. Not used in the paper (removed in the
revision); kept for reference.

Stratified random 80/20 split of the captures (seed 42). Early stopping uses 10% of the
training captures (stratified by class); the test captures are used only for the final
evaluation. Loss weights follow a staged warmup: canonical supervision first, then
nutrient regression (Sec. III-C).

Usage: python train_icot_id.py            (paper: ICOT_SEED=1, the default)
Output: runs/single_network/id/{model_id.h5, predictions_id.csv, id_summary.csv}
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
print("ICOT with Canonical Supervision: In-Distribution Evaluation")
print("=" * 80)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPUs available: {tf.config.list_physical_devices('GPU')}")
print("=" * 80)

# ============================================================
# Configuration
# ============================================================

DATA_FOLDER = None   # captures are read from the Zenodo dataset (paths.DATA)
OUTPUT_DIR = os.environ.get('ICOT_OUTPUT_DIR', str(paths.RUNS / 'single_network' / 'id'))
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

    print(f"\nAdaptive training: {num_stages} warmup stages + final stage")
    print(f"Epochs per stage: {epochs_per_stage}")

    # Warmup stages with changing weights
    for stage in range(num_stages):
        progress = min((stage * epochs_per_stage) / warmup_epochs, 1.0)
        alpha_current = alpha_start + (alpha_end - alpha_start) * progress
        gamma_current = gamma_start - (gamma_start - gamma_end) * progress

        print(f"\nStage {stage+1}/{num_stages+1}: α={alpha_current:.3f}, γ={gamma_current:.3f}")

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
    print(f"\nStage {num_stages+1}/{num_stages+1} (Final): α={alpha_end:.3f}, γ={gamma_end:.3f}")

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

(X_train, X_test, y_nutr_train, y_nutr_test,
 names_train, names_test,
 canonical_train, canonical_test, canonical_meta) = result

print(f"\n[Step 2/4] Canonical structure metadata:")
print(f"  L0 classes (water for all beverages): {canonical_meta['n_l0']}")
print(f"  L1 classes (subtype: carbonated, juice, coffee, tea, milk, protein, etc.): {canonical_meta['n_l1']}")
print(f"  L2 classes (added emulsion / electrolyte): {canonical_meta['n_l2']}")
print(f"  L3 classes (ingredient2: sugar, none): {canonical_meta['n_l3']}")

train_unique, train_counts = np.unique(names_train, return_counts=True)
test_unique, test_counts = np.unique(names_test, return_counts=True)
print(f"\n[Step 3/4] Dataset Summary:")
print(f"  Training samples: {len(names_train)}")
print(f"  Test samples: {len(names_test)}")
print(f"  Unique train classes: {len(train_unique)}")
print(f"  Unique test classes: {len(test_unique)}")

print(f"\n  Training classes (first 10):")
for cls, count in zip(train_unique[:10], train_counts[:10]):
    print(f"    {cls}: {count} samples")
if len(train_unique) > 10:
    print(f"    ... and {len(train_unique) - 10} more classes")

print("=" * 80)

# ============================================================
# Build and Train ID Model
# ============================================================

print("\n[Step 4/4] Building ICOT model with canonical supervision...")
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

y_train = {
    'nutrients': y_nutr_train,
    'l0': canonical_train['l0'],
    'l1': canonical_train['l1'],
    'l2': canonical_train['l2'],
    'l3': canonical_train['l3'],
}

y_test = {
    'nutrients': y_nutr_test,
    'l0': canonical_test['l0'],
    'l1': canonical_test['l1'],
    'l2': canonical_test['l2'],
    'l3': canonical_test['l3'],
}

print(f"\nTraining model (max {EPOCHS} epochs with adaptive weighting)...")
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

# Save model
model_path = os.path.join(OUTPUT_DIR, 'model_id.h5')
model.save_weights(model_path)
print(f"\nModel saved: {model_path}")

# Predict
print("\nEvaluating on ID test set...")
predictions = model.predict(X_test, verbose=0)

if isinstance(predictions, dict):
    predictions_map = predictions
else:
    predictions_map = dict(zip(model.output_names, predictions))

y_l0_logits_pred = predictions_map['l0_logits']
y_l1_logits_pred = predictions_map['l1_logits']
y_l2_logits_pred = predictions_map['l2_logits']
y_l3_logits_pred = predictions_map['l3_logits']
y_nutr_pred = predictions_map['nutrients']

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
print("ID EVALUATION RESULTS")
print(f"{'='*80}")
print("Nutrient MAE:")
print(f"  Carbohydrates: {mae_carb:.4f}")
print(f"  Fat: {mae_fat:.4f}")
print(f"  Protein: {mae_protein:.4f}")
print(f"  Overall: {mae_overall:.4f}")
print("\nNutrient R²:")
print(f"  Carbohydrates: {r2_carb:.4f}")
print(f"  Fat: {r2_fat:.4f}")
print(f"  Protein: {r2_protein:.4f}")
print("\nCanonical Prediction Accuracy:")
print(f"  L0 (base): {acc_l0:.4f}")
print(f"  L1 (subtype): {acc_l1:.4f}")
print(f"  L2 (ingredient1): {acc_l2:.4f}")
print(f"  L3 (ingredient2): {acc_l3:.4f}")
print(f"\nEpochs trained: {total_epochs_trained}")
print(f"{'='*80}")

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
predictions_path = os.path.join(OUTPUT_DIR, 'predictions_id.csv')
results_df.to_csv(predictions_path, index=False)
print(f"\nPredictions saved: {predictions_path}")

# Save training history and weight schedule
history_path = os.path.join(OUTPUT_DIR, 'history_id.pkl')
with open(history_path, 'wb') as f:
    pickle.dump({'training_history': all_history, 'weight_schedule': weight_schedule}, f)
print(f"Training history saved: {history_path}")

# Save summary
summary = {
    'split': 'id',
    'n_train': len(X_train),
    'n_test': len(X_test),
    'n_train_classes': len(np.unique(names_train)),
    'n_test_classes': len(np.unique(names_test)),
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
    'epochs_trained': total_epochs_trained,
}

summary_df = pd.DataFrame([summary])
summary_path = os.path.join(OUTPUT_DIR, 'id_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"Summary saved: {summary_path}")

print(f"\nAll results saved in: {OUTPUT_DIR}/")
print("=" * 80)
