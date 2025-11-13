# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import numpy as np
# from spektral.layers import GATConv, GlobalAttentionPool


# class SpatialTemporalGraphLayer(keras.layers.Layer):
#     """
#     Custom layer to construct spatial-temporal graphs from video features
#     """

#     def __init__(self, spatial_k=4, temporal_k=2, **kwargs):
#         super().__init__(**kwargs)
#         self.spatial_k = spatial_k
#         self.temporal_k = temporal_k

#     def build(self, input_shape):
#         # input_shape: (batch, time, height, width, channels) or (batch, time, features)
#         super().build(input_shape)

#     def call(self, features):
#         """
#         Args:
#             features: [B, T, H, W, C] or [B, T, D]
#         Returns:
#             node_features: [B*T*N, D]
#             adjacency: [B*T*N, B*T*N] sparse adjacency matrix
#         """
#         # Handle different input shapes
#         if len(features.shape) == 5:
#             B, T, H, W, C = features.shape
#             # Flatten spatial dimensions to nodes
#             features = tf.reshape(features, [B, T, H * W, C])
#             N = H * W
#         else:
#             B, T, D = features.shape
#             N = 1
#             features = tf.expand_dims(features, 2)  # [B, T, 1, D]

#         # Flatten to [B*T*N, D]
#         B, T, N, D = features.shape
#         node_features = tf.reshape(features, [B * T * N, D])

#         return node_features, (B, T, N, D)


# class TemporalGATLayer(keras.layers.Layer):
#     """
#     Temporal Graph Attention Network layer using Spektral
#     """

#     def __init__(self, channels=128, num_heads=4, dropout=0.3, **kwargs):
#         super().__init__(**kwargs)
#         self.channels = channels
#         self.num_heads = num_heads
#         self.dropout_rate = dropout

#         # Spektral GAT layer
#         self.gat = GATConv(
#             channels=channels,
#             attn_heads=num_heads,
#             concat_heads=True,
#             dropout_rate=dropout,
#             activation='relu'
#         )

#         self.layer_norm = layers.LayerNormalization()
#         self.dropout = layers.Dropout(dropout)

#     def build(self, input_shape):
#         super().build(input_shape)

#     def call(self, inputs, training=False):
#         """
#         Args:
#             inputs: [node_features, adjacency_matrix]
#         Returns:
#             Updated node features
#         """
#         x, adj = inputs

#         # Apply GAT
#         x_out = self.gat([x, adj], training=training)

#         # Normalization and dropout
#         x_out = self.layer_norm(x_out)
#         x_out = self.dropout(x_out, training=training)

#         # Residual connection if possible
#         if x.shape[-1] == x_out.shape[-1]:
#             x_out = x_out + x

#         return x_out


# class MultiHeadTemporalGAT(keras.layers.Layer):
#     """
#     Multi-layer Temporal GAT
#     """

#     def __init__(self, hidden_dim=128, output_dim=256,
#                  num_layers=3, num_heads=4, dropout=0.3, **kwargs):
#         super().__init__(**kwargs)

#         self.num_layers = num_layers
#         self.hidden_dim = hidden_dim
#         self.output_dim = output_dim

#         # Input projection
#         self.input_proj = layers.Dense(hidden_dim, activation='relu')

#         # GAT layers
#         self.gat_layers = []
#         for i in range(num_layers):
#             self.gat_layers.append(
#                 TemporalGATLayer(
#                     channels=hidden_dim,
#                     num_heads=num_heads,
#                     dropout=dropout
#                 )
#             )

#         # Output projection
#         self.output_proj = keras.Sequential([
#             layers.Dense(output_dim, activation='relu'),
#             layers.Dropout(dropout)
#         ])

#     def call(self, node_features, adjacency, shape_info, training=False):
#         """
#         Args:
#             node_features: [B*T*N, D]
#             adjacency: Adjacency matrix
#             shape_info: (B, T, N, D_orig)
#         Returns:
#             features: [B, T, N, D']
#         """
#         # Input projection
#         x = self.input_proj(node_features)

#         # Apply GAT layers
#         for gat_layer in self.gat_layers:
#             x = gat_layer([x, adjacency], training=training)

#         # Output projection
#         x = self.output_proj(x)

#         # Reshape back to [B, T, N, D']
#         B, T, N, D_orig = shape_info
#         x = tf.reshape(x, [B, T, N, -1])

#         return x


# def create_adjacency_matrix(shape_info, spatial_k=4, temporal_k=2):
#     """
#     Create spatial-temporal adjacency matrix

#     Args:
#         shape_info: (B, T, N, D)
#         spatial_k: Number of spatial neighbors
#         temporal_k: Number of temporal connections
#     Returns:
#         Sparse adjacency matrix
#     """
#     B, T, N, D = shape_info
#     total_nodes = B * T * N

#     # For simplicity, create fully connected graph within each frame
#     # and temporal connections across frames
#     # In practice, you'd use K-NN based on feature similarity

#     # Create identity matrix + temporal connections
#     adjacency = np.eye(total_nodes, dtype=np.float32)

#     # Add temporal connections (connect same spatial node across time)
#     for b in range(B):
#         for t in range(T - temporal_k):
#             for n in range(N):
#                 for k in range(1, temporal_k + 1):
#                     src = b * T * N + t * N + n
#                     dst = b * T * N + (t + k) * N + n
#                     adjacency[src, dst] = 1.0
#                     adjacency[dst, src] = 1.0  # Undirected

#     return tf.convert_to_tensor(adjacency, dtype=tf.float32)


# 3

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import numpy as np


# class SpatialTemporalGraphLayer(keras.layers.Layer):
#     """
#     Custom layer to construct spatial-temporal graphs from video features
#     """

#     def __init__(self, spatial_k=4, temporal_k=2, **kwargs):
#         super().__init__(**kwargs)
#         self.spatial_k = spatial_k
#         self.temporal_k = temporal_k

#     def call(self, features):
#         """
#         Args:
#             features: [B, T, H, W, C] or [B, T, N, D] or [B, T, D]
#         Returns:
#             node_features: [B*T*N, D]
#             shape_info: (B, T, N, D)
#         """
#         # Get original shape
#         original_shape = tf.shape(features)

#         # Handle different input shapes
#         if len(features.shape) == 5:
#             # Input: [B, T, H, W, C]
#             B = original_shape[0]
#             T = original_shape[1]
#             H = original_shape[2]
#             W = original_shape[3]
#             C = original_shape[4]

#             # Flatten spatial dimensions to nodes
#             features = tf.reshape(features, [B, T, H * W, C])
#             N = H * W
#             D = C

#         elif len(features.shape) == 4:
#             # Input: [B, T, N, D]
#             B = original_shape[0]
#             T = original_shape[1]
#             N = original_shape[2]
#             D = original_shape[3]
#             # Already in correct format

#         elif len(features.shape) == 3:
#             # Input: [B, T, D]
#             B = original_shape[0]
#             T = original_shape[1]
#             D = original_shape[2]

#             # Add spatial dimension (treat entire frame as single node)
#             features = tf.expand_dims(features, 2)  # [B, T, 1, D]
#             N = 1

#         else:
#             raise ValueError(f"Unsupported input shape: {features.shape}")

#         # Now features should be [B, T, N, D]
#         # Flatten to [B*T*N, D] for graph processing
#         node_features = tf.reshape(features, [B * T * N, D])

#         # Return flattened features and shape info for reconstruction
#         shape_info = (B, T, N, D)

#         return node_features, shape_info


# class TemporalGATLayer(keras.layers.Layer):
#     """
#     Temporal Graph Attention Network layer
#     Note: Using simple Dense layers instead of Spektral GAT for compatibility
#     """

#     def __init__(self, channels=128, num_heads=4, dropout=0.3, **kwargs):
#         super().__init__(**kwargs)
#         self.channels = channels
#         self.num_heads = num_heads
#         self.dropout_rate = dropout

#         # Multi-head attention mechanism (simplified)
#         self.attention_heads = []
#         for _ in range(num_heads):
#             self.attention_heads.append(
#                 keras.Sequential([
#                     layers.Dense(channels, activation='relu'),
#                     layers.Dropout(dropout)
#                 ])
#             )

#         self.layer_norm = layers.LayerNormalization()
#         self.dropout = layers.Dropout(dropout)
#         self.output_proj = layers.Dense(channels * num_heads)

#     def call(self, x, training=False):
#         """
#         Args:
#             x: [N, D] node features
#         Returns:
#             Updated node features [N, D']
#         """
#         # Apply each attention head
#         head_outputs = []
#         for head in self.attention_heads:
#             head_out = head(x, training=training)
#             head_outputs.append(head_out)

#         # Concatenate heads
#         x_out = tf.concat(head_outputs, axis=-1)

#         # Project and normalize
#         x_out = self.output_proj(x_out)
#         x_out = self.layer_norm(x_out)
#         x_out = self.dropout(x_out, training=training)

#         return x_out


# class MultiHeadTemporalGAT(keras.layers.Layer):
#     """
#     Multi-layer Temporal GAT
#     """

#     def __init__(self, hidden_dim=128, output_dim=256,
#                  num_layers=3, num_heads=4, dropout=0.3, **kwargs):
#         super().__init__(**kwargs)

#         self.num_layers = num_layers
#         self.hidden_dim = hidden_dim
#         self.output_dim = output_dim

#         # Input projection
#         self.input_proj = layers.Dense(hidden_dim, activation='relu')

#         # GAT layers
#         self.gat_layers = []
#         for i in range(num_layers):
#             self.gat_layers.append(
#                 TemporalGATLayer(
#                     channels=hidden_dim,
#                     num_heads=num_heads,
#                     dropout=dropout
#                 )
#             )

#         # Output projection
#         self.output_proj = keras.Sequential([
#             layers.Dense(output_dim, activation='relu'),
#             layers.Dropout(dropout)
#         ])

#     def call(self, node_features, shape_info, training=False):
#         """
#         Args:
#             node_features: [B*T*N, D]
#             shape_info: (B, T, N, D_orig)
#         Returns:
#             features: [B, T, N, D']
#         """
#         # Input projection
#         x = self.input_proj(node_features)

#         # Apply GAT layers
#         for gat_layer in self.gat_layers:
#             x = gat_layer(x, training=training)

#         # Output projection
#         x = self.output_proj(x)

#         # Reshape back to [B, T, N, D']
#         B, T, N, D_orig = shape_info
#         x = tf.reshape(x, [B, T, N, self.output_dim])

#         return x


# def create_adjacency_matrix(shape_info, spatial_k=4, temporal_k=2):
#     """
#     Create spatial-temporal adjacency matrix

#     Simplified version: Creates identity + temporal connections
#     For full implementation with K-NN, see extended version
#     """
#     B, T, N, D = shape_info
#     total_nodes = B * T * N

#     # Create identity matrix (self-loops)
#     adjacency = np.eye(total_nodes, dtype=np.float32)

#     # Add temporal connections
#     for b in range(B):
#         for t in range(T - temporal_k):
#             for n in range(N):
#                 for k in range(1, min(temporal_k + 1, T - t)):
#                     src_idx = b * T * N + t * N + n
#                     dst_idx = b * T * N + (t + k) * N + n

#                     if src_idx < total_nodes and dst_idx < total_nodes:
#                         adjacency[src_idx, dst_idx] = 1.0
#                         adjacency[dst_idx, src_idx] = 1.0  # Undirected

#     return tf.convert_to_tensor(adjacency, dtype=tf.float32)


# 3

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class SpatialTemporalGraphLayer(keras.layers.Layer):
    def __init__(self, spatial_k=4, temporal_k=2, **kwargs):
        super().__init__(**kwargs)
        self.spatial_k = spatial_k
        self.temporal_k = temporal_k

    def call(self, features):
        original_shape = tf.shape(features)
        if len(features.shape) == 5:
            B, T, H, W, C = original_shape[0], original_shape[1], original_shape[2], original_shape[3], original_shape[4]
            features = tf.reshape(features, [B, T, H * W, C])
            N, D = H * W, C
        elif len(features.shape) == 4:
            B, T, N, D = original_shape[0], original_shape[1], original_shape[2], original_shape[3]
        elif len(features.shape) == 3:
            B, T, D = original_shape[0], original_shape[1], original_shape[2]
            features = tf.expand_dims(features, 2)
            N = 1
        else:
            raise ValueError(f"Unsupported input shape: {features.shape}")

        node_features = tf.reshape(features, [B * T * N, D])
        shape_info = (B, T, N, D)
        return node_features, shape_info


class TemporalGATLayer(keras.layers.Layer):
    def __init__(self, channels=128, num_heads=4, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.num_heads = num_heads
        self.dropout_rate = dropout
        self.attention_heads = [keras.Sequential([
            layers.Dense(channels, activation='relu'),
            layers.Dropout(dropout)
        ]) for _ in range(num_heads)]
        self.layer_norm = layers.LayerNormalization()
        self.dropout = layers.Dropout(dropout)
        self.output_proj = layers.Dense(channels * num_heads)

    def call(self, x, **kwargs):
        training = kwargs.get('training', False)
        head_outputs = [head(x, training=training)
                        for head in self.attention_heads]
        x_out = tf.concat(head_outputs, axis=-1)
        x_out = self.output_proj(x_out)
        x_out = self.layer_norm(x_out)
        x_out = self.dropout(x_out, training=training)
        return x_out


class MultiHeadTemporalGAT(keras.layers.Layer):
    def __init__(self, hidden_dim=128, output_dim=256,
                 num_layers=3, num_heads=4, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.input_proj = layers.Dense(hidden_dim, activation='relu')
        self.gat_layers = [TemporalGATLayer(channels=hidden_dim,
                                            num_heads=num_heads,
                                            dropout=dropout)
                           for _ in range(num_layers)]
        self.output_proj = keras.Sequential([
            layers.Dense(output_dim, activation='relu'),
            layers.Dropout(dropout)
        ])
        self.output_dim = output_dim

    def call(self, node_features, shape_info, **kwargs):
        training = kwargs.get('training', False)
        x = self.input_proj(node_features)
        for gat_layer in self.gat_layers:
            x = gat_layer(x, training=training)
        x = self.output_proj(x, training=training)
        B, T, N, _ = shape_info
        x = tf.reshape(x, [B, T, N, self.output_dim])
        return x


# def create_adjacency_matrix(shape_info, spatial_k=4, temporal_k=2):
#     B, T, N, D = shape_info
#     total_nodes = B * T * N
#     adjacency = tf.eye(total_nodes, dtype=np.float32)
#     for b in range(B):
#         for t in range(T - temporal_k):
#             for n in range(N):
#                 for k in range(1, min(temporal_k + 1, T - t)):
#                     src = b * T * N + t * N + n
#                     dst = b * T * N + (t + k) * N + n
#                     adjacency[src, dst] = adjacency[dst, src] = 1.0
#     return tf.convert_to_tensor(adjacency)


def create_adjacency_matrix(shape_info, spatial_k=4, temporal_k=2):
    B, T, N, D = shape_info
    total_nodes = B * T * N
    return tf.eye(total_nodes, dtype=tf.float32)
