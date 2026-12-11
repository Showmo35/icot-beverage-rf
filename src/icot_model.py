"""Single ICOT network with canonical supervision (not used in the paper; removed in the revision).

Transformer encoder over the 11 x 64 OFDM grid (704 tokens, two-axis positional encoding)
-> global feature h -> canonical heads L0-L3 -> soft canonical embeddings, concatenated with
h -> nutrient regressor. Canonical labels are used only in the training loss.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Lambda, LayerNormalization, Embedding, Concatenate
)
from tensorflow.keras.models import Model


from model_layers import PositionalEncoding2D


def build_icot_with_canonical_supervision(
    n_channels=11,
    n_subcarriers=64,
    n_l0=2,  # number of L0 (solvent) categories
    n_l1=15,  # number of L1 (base matrix) categories
    n_l2=8,  # number of L2 (added emulsion / electrolyte) categories
    n_l3=3,  # number of L3 (non-ionic solute) categories
    n_nutrients=3,
    d_model=256,
    d_canonical_embed=16,  # embedding dimension per canonical level
    n_heads=8,
    n_layers=4,
    ff_dim=1024,
    dropout=0.3,
    canonical_supervision_weight=0.5
):
    """
    Build ICOT with Canonical Mapping Supervision.
    
    The model explicitly learns hierarchical beverage structure:
    - L0: Base category (water for all beverages in current mapping)
    - L1: Subtype (e.g., coffee, tea, milk1, milk2, carbonated, juice)
    - L2: Added emulsion or electrolyte (e.g., milk1, salt)
    - L3: Second additive ingredient (e.g., sugar, none)
    
    During training:
    - Ground truth L0, L1, L2, L3 are provided
    - Model learns to predict these from OFDM signal
    - Predictions are embedded and used for nutrient estimation
    
    During testing:
    - L0, L1, L2, L3 are predicted from OFDM signal
    - Predicted canonical structure guides nutrient estimation
    
    Args:
        n_channels: Number of OFDM channels (11)
        n_subcarriers: Number of subcarriers per channel (64)
        n_l0: Number of unique L0 (base) classes
        n_l1: Number of unique L1 (subtype) classes
        n_l2: Number of unique L2 (ingredient1) classes
        n_l3: Number of unique L3 (ingredient2) classes
        n_nutrients: Number of nutrients to predict (3)
        d_model: Transformer embedding dimension
        d_canonical_embed: Embedding dimension per canonical level
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        ff_dim: Feed-forward network dimension
        dropout: Dropout rate
        canonical_supervision_weight: Weight for canonical loss (γ)
        
    Returns:
        model: Keras model with outputs: l0_logits, l1_logits, l2_logits, l3_logits, nutrients
    """
    
    # ========================================================================
    # Input
    # ========================================================================
    ofdm_input = Input(shape=(n_channels, n_subcarriers), name='ofdm_input')
    
    # ========================================================================
    # 1. Patch Embedding
    # ========================================================================
    x = Lambda(lambda t: tf.expand_dims(t, axis=-1), name='expand_dims')(ofdm_input)
    x = Dense(d_model, name='patch_embedding')(x)  # (batch, C, S, d_model)
    
    # ========================================================================
    # 2. Positional Encoding (2D)
    # ========================================================================
    x = PositionalEncoding2D(d_model, n_channels, n_subcarriers, name='pos_encoding')(x)
    
    # ========================================================================
    # 3. Reshape to Sequence for Transformer
    # ========================================================================
    seq_len = n_channels * n_subcarriers
    x = Lambda(
        lambda t: tf.reshape(t, [-1, seq_len, d_model]),
        name='reshape_to_sequence'
    )(x)  # (batch, 704, d_model)
    
    # ========================================================================
    # 4. Transformer Encoder (4 layers)
    # ========================================================================
    for i in range(n_layers):
        # Multi-head self-attention
        attn_output = tf.keras.layers.MultiHeadAttention(
            num_heads=n_heads,
            key_dim=d_model // n_heads,
            dropout=dropout,
            name=f'mha_layer{i}'
        )(x, x)
        x = LayerNormalization(epsilon=1e-6, name=f'ln1_layer{i}')(x + attn_output)
        
        # Feed-forward network
        ffn = tf.keras.Sequential([
            Dense(ff_dim, activation='gelu'),
            Dropout(dropout),
            Dense(d_model)
        ], name=f'ffn_layer{i}')
        ffn_output = ffn(x)
        x = LayerNormalization(epsilon=1e-6, name=f'ln2_layer{i}')(x + ffn_output)
    
    # ========================================================================
    # 5. Global Average Pooling
    # ========================================================================
    z_global = Lambda(
        lambda t: tf.reduce_mean(t, axis=1),
        name='global_avg_pool'
    )(x)  # (batch, d_model)
    
    # ========================================================================
    # 6. CANONICAL MAPPING PREDICTION HEADS
    # ========================================================================
    # Shared dense layer for canonical prediction
    z_canonical = Dense(256, activation='relu', name='canonical_dense1')(z_global)
    z_canonical = Dropout(dropout)(z_canonical)
    z_canonical = Dense(128, activation='relu', name='canonical_dense2')(z_canonical)
    z_canonical = Dropout(dropout)(z_canonical)
    
    # Predict each level (L0, L1, L2, L3)
    l0_logits = Dense(n_l0, name='l0_logits')(z_canonical)
    l1_logits = Dense(n_l1, name='l1_logits')(z_canonical)
    l2_logits = Dense(n_l2, name='l2_logits')(z_canonical)
    l3_logits = Dense(n_l3, name='l3_logits')(z_canonical)
    
    # Softmax for classification
    l0_pred = Lambda(lambda x: tf.nn.softmax(x), name='l0_pred')(l0_logits)
    l1_pred = Lambda(lambda x: tf.nn.softmax(x), name='l1_pred')(l1_logits)
    l2_pred = Lambda(lambda x: tf.nn.softmax(x), name='l2_pred')(l2_logits)
    l3_pred = Lambda(lambda x: tf.nn.softmax(x), name='l3_pred')(l3_logits)
    
    # ========================================================================
    # 7. CANONICAL EMBEDDINGS
    # ========================================================================
    # Create embeddings from predicted distributions
    # Each level gets a learnable embedding matrix
    
    # Embedding matrices (one per level)
    l0_embed_layer = Dense(d_canonical_embed, name='l0_embedding')
    l1_embed_layer = Dense(d_canonical_embed, name='l1_embedding')
    l2_embed_layer = Dense(d_canonical_embed, name='l2_embedding')
    l3_embed_layer = Dense(d_canonical_embed, name='l3_embedding')
    
    l0_embed = l0_embed_layer(l0_pred)  # (batch, d_canonical_embed)
    l1_embed = l1_embed_layer(l1_pred)
    l2_embed = l2_embed_layer(l2_pred)
    l3_embed = l3_embed_layer(l3_pred)
    
    # Concatenate canonical embeddings
    canonical_embedding = Concatenate(name='canonical_embedding')([
        l0_embed, l1_embed, l2_embed, l3_embed
    ])  # (batch, 4 * d_canonical_embed)
    
    # ========================================================================
    # 8. FEATURE FUSION FOR NUTRIENT PREDICTION
    # ========================================================================
    # Combine: global features + canonical embedding
    z_combined = Concatenate(name='feature_fusion')([
        z_global,              # (batch, d_model=256)
        canonical_embedding,   # (batch, 4*d_canonical_embed=64)
    ])  # Total: 256 + 64 = 320
    
    # ========================================================================
    # 9. NUTRIENT PREDICTION HEAD
    # ========================================================================
    z_nutrient = Dense(128, activation='relu', name='nutrient_dense1')(z_combined)
    z_nutrient = Dropout(dropout)(z_nutrient)
    z_nutrient = Dense(64, activation='relu', name='nutrient_dense2')(z_nutrient)
    z_nutrient = Dropout(dropout)(z_nutrient)
    
    nutrient_pred = Dense(n_nutrients, name='nutrient_output')(z_nutrient)
    
    # ========================================================================
    # Build Model
    # ========================================================================
    model = Model(
        inputs=ofdm_input,
        outputs={
            # Canonical mapping outputs
            'l0_logits': l0_logits,
            'l1_logits': l1_logits,
            'l2_logits': l2_logits,
            'l3_logits': l3_logits,
            # Nutrient output
            'nutrients': nutrient_pred,
        },
        name='ICOT_CanonicalSupervision'
    )
    
    return model
