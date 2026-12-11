"""Two-axis learnable positional encoding of the single ICOT network (not used in the paper)."""

import tensorflow as tf


class PositionalEncoding2D(tf.keras.layers.Layer):
    """2D Positional Encoding for OFDM channels and subcarriers"""
    def __init__(self, d_model, n_channels, n_subcarriers, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.n_channels = n_channels
        self.n_subcarriers = n_subcarriers
        
    def build(self, input_shape):
        # Learnable positional encodings
        self.pos_channel = self.add_weight(
            name='pos_channel',
            shape=(self.n_channels, self.d_model),
            initializer='glorot_uniform',
            trainable=True
        )
        self.pos_subcarrier = self.add_weight(
            name='pos_subcarrier',
            shape=(self.n_subcarriers, self.d_model),
            initializer='glorot_uniform',
            trainable=True
        )
        super().build(input_shape)
    
    def call(self, x):
        # x shape: (batch, channels, subcarriers, d_model)
        batch_size = tf.shape(x)[0]
        
        # Broadcast channel positions: (1, C, 1, d_model)
        pos_c = tf.reshape(self.pos_channel, [1, self.n_channels, 1, self.d_model])
        pos_c = tf.tile(pos_c, [batch_size, 1, self.n_subcarriers, 1])
        
        # Broadcast subcarrier positions: (1, 1, S, d_model)
        pos_s = tf.reshape(self.pos_subcarrier, [1, 1, self.n_subcarriers, self.d_model])
        pos_s = tf.tile(pos_s, [batch_size, self.n_channels, 1, 1])
        
        return x + pos_c + pos_s
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'n_channels': self.n_channels,
            'n_subcarriers': self.n_subcarriers
        })
        return config


