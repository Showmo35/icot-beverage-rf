"""Canonical level labels (L0-L3) and the data split used by the single ICOT network.

Each class maps to a canonical tuple string 'L0_L1_L2_L3' (canonical_audit.csv), e.g.
'water_coffee_milk1_sugar': L0 water, L1 coffee, L2 milk1, L3 sugar.
"""

import numpy as np
from data_utils import load_ofdm_data, canonical_label


def parse_canonical_levels(canonical_label):
    """
    Parse canonical label into hierarchical levels (L0, L1, L2, L3).
    
    Args:
        canonical_label: String like "caffeinated_coffee_sugar_milk1"
        
    Returns:
        tuple: (l0, l1, l2, l3) where each is a string or None
    """
    parts = canonical_label.lower().split('_')
    
    l0 = parts[0] if len(parts) > 0 else None
    l1 = parts[1] if len(parts) > 1 else None
    l2 = parts[2] if len(parts) > 2 else None
    l3 = parts[3] if len(parts) > 3 else None
    
    return l0, l1, l2, l3


def create_canonical_level_labels(y_class_names):
    """
    Extract canonical level labels (L0, L1, L2, L3) for all samples.
    
    Args:
        y_class_names: Array of class names (N,)
        
    Returns:
        canonical_labels: Dictionary with:
            - 'l0': array of L0 labels (base)
            - 'l1': array of L1 labels (subtype)  
            - 'l2': array of L2 labels (ingredient1)
            - 'l3': array of L3 labels (ingredient2)
            - 'l0_vocab': sorted unique L0 labels
            - 'l1_vocab': sorted unique L1 labels
            - 'l2_vocab': sorted unique L2 labels
            - 'l3_vocab': sorted unique L3 labels
            - 'l0_to_idx': mapping from L0 label to index
            - 'l1_to_idx': mapping from L1 label to index
            - 'l2_to_idx': mapping from L2 label to index
            - 'l3_to_idx': mapping from L3 label to index
            - 'n_l0': number of unique L0 classes
            - 'n_l1': number of unique L1 classes
            - 'n_l2': number of unique L2 classes
            - 'n_l3': number of unique L3 classes
    """
    print("\n=== Creating Canonical Level Labels ===")
    
    # Map class names to canonical labels
    canonical_strs = [canonical_label(name) for name in y_class_names]
    
    # Parse into levels
    levels_parsed = [parse_canonical_levels(c) for c in canonical_strs]
    
    l0_list = [l[0] for l in levels_parsed]
    l1_list = [l[1] for l in levels_parsed]
    l2_list = [l[2] for l in levels_parsed]
    l3_list = [l[3] for l in levels_parsed]
    
    # Get unique vocabularies (excluding None)
    l0_vocab = sorted(set([x for x in l0_list if x is not None]))
    l1_vocab = sorted(set([x for x in l1_list if x is not None]))
    l2_vocab = sorted(set([x for x in l2_list if x is not None]))
    l3_vocab = sorted(set([x for x in l3_list if x is not None]))
    
    # Add "none" token for missing values.
    # NOTE: "none" is also a literal token inside the canonical strings
    # (e.g. "water_coffee_none_none"), so appending it unconditionally used to
    # put it in the vocab TWICE. The dict comprehension below keeps only the
    # last index, leaving an unreachable orphan class that was never a target
    # and inflating n_l* by one. Only append when it isn't already present.
    if 'none' not in l0_vocab: l0_vocab = l0_vocab + ['none']
    if 'none' not in l1_vocab: l1_vocab = l1_vocab + ['none']
    if 'none' not in l2_vocab: l2_vocab = l2_vocab + ['none']
    if 'none' not in l3_vocab: l3_vocab = l3_vocab + ['none']
    
    # Create mappings
    l0_to_idx = {label: idx for idx, label in enumerate(l0_vocab)}
    l1_to_idx = {label: idx for idx, label in enumerate(l1_vocab)}
    l2_to_idx = {label: idx for idx, label in enumerate(l2_vocab)}
    l3_to_idx = {label: idx for idx, label in enumerate(l3_vocab)}
    
    # Convert to indices (use "none" for None values)
    l0_indices = np.array([l0_to_idx.get(x, l0_to_idx['none']) for x in l0_list], dtype=np.int32)
    l1_indices = np.array([l1_to_idx.get(x, l1_to_idx['none']) for x in l1_list], dtype=np.int32)
    l2_indices = np.array([l2_to_idx.get(x, l2_to_idx['none']) for x in l2_list], dtype=np.int32)
    l3_indices = np.array([l3_to_idx.get(x, l3_to_idx['none']) for x in l3_list], dtype=np.int32)
    
    print(f"\nCanonical Level Statistics:")
    print(f"  L0 (base):        {len(l0_vocab)} unique values - {l0_vocab}")
    print(f"  L1 (subtype):     {len(l1_vocab)} unique values - {l1_vocab}")
    print(f"  L2 (ingredient1): {len(l2_vocab)} unique values - {l2_vocab}")
    print(f"  L3 (ingredient2): {len(l3_vocab)} unique values - {l3_vocab}")
    
    # Show example
    if len(y_class_names) > 0:
        idx = 0
        print(f"\nExample: {y_class_names[idx]}")
        print(f"  Canonical: {canonical_strs[idx]}")
        print(f"  L0 (base): {l0_list[idx]} -> class {l0_indices[idx]}")
        print(f"  L1 (subtype): {l1_list[idx]} -> class {l1_indices[idx]}")
        print(f"  L2 (ingredient1): {l2_list[idx]} -> class {l2_indices[idx]}")
        print(f"  L3 (ingredient2): {l3_list[idx]} -> class {l3_indices[idx]}")
    
    return {
        'l0': l0_indices,
        'l1': l1_indices,
        'l2': l2_indices,
        'l3': l3_indices,
        'l0_vocab': l0_vocab,
        'l1_vocab': l1_vocab,
        'l2_vocab': l2_vocab,
        'l3_vocab': l3_vocab,
        'l0_to_idx': l0_to_idx,
        'l1_to_idx': l1_to_idx,
        'l2_to_idx': l2_to_idx,
        'l3_to_idx': l3_to_idx,
        'n_l0': len(l0_vocab),
        'n_l1': len(l1_vocab),
        'n_l2': len(l2_vocab),
        'n_l3': len(l3_vocab),
    }


def load_all_data_with_canonical(data_folder='Data_Folder', embedding_dim=16, 
                                 test_size=0.2, random_state=42,
                                 use_ingredient_aware=True, use_calibration=False):
    """
    Complete data loading pipeline WITH canonical level labels.
    
    EFFICIENT VERSION: Only loads OFDM data and canonical labels (no ingredient embeddings).
    
    Returns:
        X_train, X_test: OFDM signals (N, 11, 64)
        y_nutr_train, y_nutr_test: Nutrients (N, 3)
        names_train, names_test: Class names (N,)
        canonical_labels_train: Dictionary with L0, L1, L2, L3 for training
        canonical_labels_test: Dictionary with L0, L1, L2, L3 for testing
        canonical_metadata: Dictionary with vocabularies and mappings
    """
    from sklearn.model_selection import train_test_split
    
    # Load OFDM data only (no ingredient embeddings)
    print("\n[CANONICAL LOADER] Loading OFDM data and nutrients...")
    X_ofdm, y_class_names, y_nutrients = load_ofdm_data(data_folder, use_calibration=use_calibration)
    
    # Extract canonical labels from class names
    print("[CANONICAL LOADER] Extracting canonical level labels...")
    canonical_metadata = create_canonical_level_labels(y_class_names)
    
    # Create train/test split
    print(f"[CANONICAL LOADER] Creating train/test split (test_size={test_size})...")
    X_train, X_test, y_nutr_train, y_nutr_test, names_train, names_test, l0_train, l0_test, l1_train, l1_test, l2_train, l2_test, l3_train, l3_test = train_test_split(
        X_ofdm,
        y_nutrients,
        y_class_names,
        canonical_metadata['l0'],
        canonical_metadata['l1'],
        canonical_metadata['l2'],
        canonical_metadata['l3'],
        test_size=test_size,
        random_state=random_state,
        stratify=y_class_names
    )
    
    canonical_labels_train = {
        'l0': l0_train,
        'l1': l1_train,
        'l2': l2_train,
        'l3': l3_train,
    }
    
    canonical_labels_test = {
        'l0': l0_test,
        'l1': l1_test,
        'l2': l2_test,
        'l3': l3_test,
    }
    
    print(f"\n[CANONICAL LOADER] Data loading complete:")
    print(f"  Training set: {len(X_train)} samples from {len(np.unique(names_train))} classes")
    print(f"  Test set: {len(X_test)} samples from {len(np.unique(names_test))} classes")
    print(f"  Canonical structure:")
    print(f"    L0 (base): {canonical_metadata['n_l0']} classes")
    print(f"    L1 (subtype): {canonical_metadata['n_l1']} classes")
    print(f"    L2 (ingredient1): {canonical_metadata['n_l2']} classes")
    print(f"    L3 (ingredient2): {canonical_metadata['n_l3']} classes")
    
    return (X_train, X_test, y_nutr_train, y_nutr_test, 
            names_train, names_test, 
            canonical_labels_train, canonical_labels_test, canonical_metadata)


