# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# from .graph_layers import (
#     SpatialTemporalGraphLayer,
#     MultiHeadTemporalGAT,
#     create_adjacency_matrix
# )
# from .ssl_tasks import MultiTaskSSL


# class HybridAnomalyDetector(keras.Model):
#     """
#     Hybrid model: Temporal Graph Attention + Self-Supervised Learning
#     """

#     def __init__(self, config):
#         super().__init__()

#         self.config = config

#         # Graph construction
#         self.graph_layer = SpatialTemporalGraphLayer(
#             spatial_k=config['spatial_k'],
#             temporal_k=config['temporal_k']
#         )

#         # Temporal GAT
#         self.tgat = MultiHeadTemporalGAT(
#             hidden_dim=config['hidden_dim'],
#             output_dim=config['output_dim'],
#             num_layers=config['num_gat_layers'],
#             num_heads=config['num_heads'],
#             dropout=config['dropout']
#         )

#         # Self-supervised learning
#         self.ssl_module = MultiTaskSSL(
#             hidden_dim=config['ssl_hidden_dim']
#         )

#         # Temporal aggregation (LSTM)
#         self.temporal_lstm = layers.Bidirectional(
#             layers.LSTM(
#                 config['lstm_hidden_dim'],
#                 return_sequences=True,
#                 dropout=config['dropout']
#             )
#         )

#         # Anomaly prediction head
#         self.anomaly_head = keras.Sequential([
#             layers.Dense(128, activation='relu'),
#             layers.Dropout(config['dropout']),
#             layers.Dense(64, activation='relu'),
#             layers.Dense(1, activation='sigmoid')
#         ])

#         # Loss trackers
#         self.anomaly_loss_tracker = keras.metrics.Mean(name='anomaly_loss')
#         self.ssl_loss_tracker = keras.metrics.Mean(name='ssl_loss')
#         self.total_loss_tracker = keras.metrics.Mean(name='total_loss')

#     def call(self, inputs, training=False):
#         """
#         Args:
#             inputs: [B, T, ...] ResNet features
#         Returns:
#             anomaly_scores: [B, T]
#         """
#         features = inputs

#         # Handle different shapes
#         if len(features.shape) == 5:
#             B, T, H, W, C = features.shape
#         elif len(features.shape) == 3:
#             B, T, D = features.shape
#             # Add dummy spatial dimension
#             features = tf.expand_dims(features, 2)  # [B, T, 1, D]

#         # Construct graph
#         node_features, shape_info = self.graph_layer(features)

#         # Create adjacency matrix
#         adjacency = create_adjacency_matrix(
#             shape_info,
#             self.config['spatial_k'],
#             self.config['temporal_k']
#         )

#         # Apply Temporal GAT
#         graph_features = self.tgat(
#             node_features,
#             adjacency,
#             shape_info,
#             training=training
#         )  # [B, T, N, D']

#         # Aggregate spatial nodes
#         B, T, N, D = graph_features.shape
#         aggregated = tf.reduce_mean(graph_features, axis=2)  # [B, T, D']

#         # Temporal LSTM
#         lstm_out = self.temporal_lstm(
#             aggregated, training=training)  # [B, T, H*2]

#         # Predict anomaly scores
#         anomaly_scores = self.anomaly_head(lstm_out, training=training)
#         anomaly_scores = tf.squeeze(anomaly_scores, axis=-1)  # [B, T]

#         # Compute SSL losses during training
#         if training:
#             ssl_losses = self.ssl_module(graph_features, training=True)
#             return anomaly_scores, ssl_losses
#         else:
#             return anomaly_scores

#     def train_step(self, data):
#         """Custom training step"""
#         features, labels = data

#         with tf.GradientTape() as tape:
#             # Forward pass
#             anomaly_scores, ssl_losses = self(features, training=True)

#             # Anomaly loss (normal frames should have score ~0)
#             target_scores = tf.zeros_like(anomaly_scores)
#             anomaly_loss = tf.keras.losses.binary_crossentropy(
#                 target_scores, anomaly_scores
#             )
#             anomaly_loss = tf.reduce_mean(anomaly_loss)

#             # SSL loss (weighted sum)
#             ssl_loss = 0.0
#             for task_name, task_loss in ssl_losses.items():
#                 weight = self.config['ssl_weights'].get(task_name, 0.2)
#                 ssl_loss += weight * task_loss

#             # Total loss
#             total_loss = (self.config['lambda_anomaly'] * anomaly_loss +
#                           self.config['lambda_ssl'] * ssl_loss)

#         # Compute gradients
#         gradients = tape.gradient(total_loss, self.trainable_variables)

#         # Clip gradients
#         gradients, _ = tf.clip_by_global_norm(gradients, 1.0)

#         # Update weights
#         self.optimizer.apply_gradients(
#             zip(gradients, self.trainable_variables))

#         # Update metrics
#         self.anomaly_loss_tracker.update_state(anomaly_loss)
#         self.ssl_loss_tracker.update_state(ssl_loss)
#         self.total_loss_tracker.update_state(total_loss)

#         return {
#             'loss': self.total_loss_tracker.result(),
#             'anomaly_loss': self.anomaly_loss_tracker.result(),
#             'ssl_loss': self.ssl_loss_tracker.result()
#         }

#     def test_step(self, data):
#         """Custom test step"""
#         features, labels = data

#         # Forward pass (no SSL)
#         anomaly_scores = self(features, training=False)

#         # Compute loss
#         target_scores = tf.zeros_like(anomaly_scores)
#         loss = tf.keras.losses.binary_crossentropy(
#             target_scores, anomaly_scores
#         )
#         loss = tf.reduce_mean(loss)

#         return {'loss': loss}

#     @property
#     def metrics(self):
#         return [
#             self.total_loss_tracker,
#             self.anomaly_loss_tracker,
#             self.ssl_loss_tracker
#         ]

# ###############################################################3

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# from .graph_layers import (
#     SpatialTemporalGraphLayer,
#     MultiHeadTemporalGAT,
#     create_adjacency_matrix
# )
# from .ssl_tasks import MultiTaskSSL


# class HybridAnomalyDetector(keras.Model):
#     """
#     Hybrid model: Temporal Graph Attention + Self-Supervised Learning
#     """

#     def __init__(self, config):
#         super().__init__()

#         self.config = config

#         # Graph construction
#         self.graph_layer = SpatialTemporalGraphLayer(
#             spatial_k=config['spatial_k'],
#             temporal_k=config['temporal_k']
#         )

#         # Temporal GAT
#         self.tgat = MultiHeadTemporalGAT(
#             hidden_dim=config['hidden_dim'],
#             output_dim=config['output_dim'],
#             num_layers=config['num_gat_layers'],
#             num_heads=config['num_heads'],
#             dropout=config['dropout']
#         )

#         # Self-supervised learning - FIXED: Pass output_dim as input_dim
#         self.ssl_module = MultiTaskSSL(
#             input_dim=config['output_dim'],  # This is the dimension after TGAT
#             hidden_dim=config['ssl_hidden_dim']
#         )

#         # Temporal aggregation (LSTM)
#         self.temporal_lstm = layers.Bidirectional(
#             layers.LSTM(
#                 config['lstm_hidden_dim'],
#                 return_sequences=True,
#                 dropout=config['dropout']
#             )
#         )

#         # Anomaly prediction head
#         self.anomaly_head = keras.Sequential([
#             layers.Dense(128, activation='relu'),
#             layers.Dropout(config['dropout']),
#             layers.Dense(64, activation='relu'),
#             layers.Dense(1, activation='sigmoid')
#         ])

#         # Loss trackers
#         self.anomaly_loss_tracker = keras.metrics.Mean(name='anomaly_loss')
#         self.ssl_loss_tracker = keras.metrics.Mean(name='ssl_loss')
#         self.total_loss_tracker = keras.metrics.Mean(name='total_loss')

#     def call(self, features, training=False):
#         # Handle input shape and ensure 4D: [B, T, N, D]
#         if len(features.shape) == 5:
#             # [B, T, H, W, C]
#             shape = tf.shape(features)
#             B, T = shape[0], shape[1]
#             H, W, C = shape[2], shape[3], shape[4]
#             features_reshaped = tf.reshape(features, [B, T, H * W, C])
#         elif len(features.shape) == 3:
#             # [B, T, D]
#             shape = tf.shape(features)
#             B, T, D = shape[0], shape[1], shape[2]
#             features_reshaped = tf.expand_dims(features, 2)  # [B, T, 1, D]
#         elif len(features.shape) == 4:
#             # [B, T, N, D] already
#             shape = tf.shape(features)
#             features_reshaped = features
#         else:
#             raise ValueError("Unexpected input shape for features")

#         # Construct graph
#         node_features, shape_info = self.graph_layer(features_reshaped)
#         # shape_info should always be computed with tf.shape()

#         # Optionally, create adjacency (if you need it, and be sure it uses tf ops only)
#         # adjacency = create_adjacency_matrix(shape_info, self.config['spatial_k'], self.config['temporal_k'])

#         # Temporal GAT
#         # Pass training as a kwarg if you want dropout, etc.
#         graph_features = self.tgat(
#             node_features, shape_info, training=training)

#         # Aggregate spatial nodes: [B, T, N, D'] → [B, T, D']
#         B = tf.shape(graph_features)[0]
#         T = tf.shape(graph_features)[1]
#         N = tf.shape(graph_features)[2]
#         D = tf.shape(graph_features)[3]
#         aggregated = tf.reduce_mean(
#             graph_features, axis=2)  # reduce over nodes

#         # Temporal LSTM: [B, T, D']
#         lstm_out = self.temporal_lstm(
#             aggregated, training=training)  # [B, T, H*2]

#         # Predict anomaly scores
#         anomaly_scores = self.anomaly_head(
#             lstm_out, training=training)  # [B, T, 1]
#         anomaly_scores = tf.squeeze(anomaly_scores, axis=-1)  # [B, T]

#         # Compute SSL losses during training
#         if training:
#             ssl_losses = self.ssl_module(graph_features, training=True)
#             return anomaly_scores, ssl_losses
#         else:
#             # Make a dummy forward pass through ssl_module with training=False to build variables
#             _ = self.ssl_module(graph_features, training=False)
#             return anomaly_scores

#     def train_step(self, data):
#         """Custom training step"""
#         features, labels = data

#         with tf.GradientTape() as tape:
#             # Forward pass
#             anomaly_scores, ssl_losses = self(features, training=True)

#             # Anomaly loss (normal frames should have score ~0)
#             target_scores = tf.zeros_like(anomaly_scores)
#             anomaly_loss = tf.keras.losses.binary_crossentropy(
#                 target_scores, anomaly_scores
#             )
#             anomaly_loss = tf.reduce_mean(anomaly_loss)

#             # SSL loss (weighted sum)
#             ssl_loss = 0.0
#             for task_name, task_loss in ssl_losses.items():
#                 weight = self.config['ssl_weights'].get(task_name, 0.2)
#                 ssl_loss += weight * task_loss

#             # Total loss
#             total_loss = (self.config['lambda_anomaly'] * anomaly_loss +
#                           self.config['lambda_ssl'] * ssl_loss)

#         # Compute gradients
#         gradients = tape.gradient(total_loss, self.trainable_variables)

#         # Clip gradients
#         gradients, _ = tf.clip_by_global_norm(gradients, 1.0)

#         # Update weights
#         self.optimizer.apply_gradients(
#             zip(gradients, self.trainable_variables))

#         # Update metrics
#         self.anomaly_loss_tracker.update_state(anomaly_loss)
#         self.ssl_loss_tracker.update_state(ssl_loss)
#         self.total_loss_tracker.update_state(total_loss)

#         return {
#             'loss': self.total_loss_tracker.result(),
#             'anomaly_loss': self.anomaly_loss_tracker.result(),
#             'ssl_loss': self.ssl_loss_tracker.result()
#         }

#     def test_step(self, data):
#         """Custom test step"""
#         features, labels = data

#         # Forward pass (no SSL)
#         anomaly_scores = self(features, training=False)

#         # Compute loss
#         target_scores = tf.zeros_like(anomaly_scores)
#         loss = tf.keras.losses.binary_crossentropy(
#             target_scores, anomaly_scores
#         )
#         loss = tf.reduce_mean(loss)

#         return {'loss': loss}

#     @property
#     def metrics(self):
#         return [
#             self.total_loss_tracker,
#             self.anomaly_loss_tracker,
#             self.ssl_loss_tracker
#         ]

# 3

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from .graph_layers import (
    SpatialTemporalGraphLayer,
    MultiHeadTemporalGAT,
    create_adjacency_matrix
)
from .ssl_tasks import MultiTaskSSL


class HybridAnomalyDetector(keras.Model):
    """
    Hybrid model: Temporal Graph Attention + Self-Supervised Learning
    """

    def __init__(self, config):
        super().__init__()

        self.config = config

        # Graph construction
        self.graph_layer = SpatialTemporalGraphLayer(
            spatial_k=config['spatial_k'],
            temporal_k=config['temporal_k']
        )

        # Temporal GAT
        self.tgat = MultiHeadTemporalGAT(
            hidden_dim=config['hidden_dim'],
            output_dim=config['output_dim'],
            num_layers=config['num_gat_layers'],
            num_heads=config['num_heads'],
            dropout=config['dropout']
        )

        # Self-supervised learning
        self.ssl_module = MultiTaskSSL(
            input_dim=config['output_dim'],  # This is the dimension after TGAT
            hidden_dim=config['ssl_hidden_dim']
        )

        # Temporal aggregation (LSTM)
        self.temporal_lstm = layers.Bidirectional(
            layers.LSTM(
                config['lstm_hidden_dim'],
                return_sequences=True,
                dropout=config['dropout']
            )
        )

        # Anomaly prediction head
        self.anomaly_head = keras.Sequential([
            layers.Dense(128, activation='relu'),
            layers.Dropout(config['dropout']),
            layers.Dense(64, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])

        # Loss trackers
        self.anomaly_loss_tracker = keras.metrics.Mean(name='anomaly_loss')
        self.ssl_loss_tracker = keras.metrics.Mean(name='ssl_loss')
        self.total_loss_tracker = keras.metrics.Mean(name='total_loss')

        # 🚀 Automatically build weights during initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Builds all submodules by performing a dummy forward pass.
        Ensures that weights exist immediately after model creation.
        """
        clip_length = self.config['clip_length']
        feature_dim = self.config['feature_dim']

        dummy_input = tf.random.normal(
            [1, clip_length, feature_dim], dtype=tf.float32
        )

        # Forward pass through call() once to build all submodules
        _ = self(dummy_input, training=False)

    def call(self, features, training=False):
        # Handle input shape and ensure 4D: [B, T, N, D]
        if len(features.shape) == 5:
            # [B, T, H, W, C]
            shape = tf.shape(features)
            B, T = shape[0], shape[1]
            H, W, C = shape[2], shape[3], shape[4]
            features_reshaped = tf.reshape(features, [B, T, H * W, C])
        elif len(features.shape) == 3:
            # [B, T, D]
            shape = tf.shape(features)
            features_reshaped = tf.expand_dims(features, 2)  # [B, T, 1, D]
        elif len(features.shape) == 4:
            features_reshaped = features
        else:
            raise ValueError("Unexpected input shape for features")

        # Construct graph
        node_features, shape_info = self.graph_layer(features_reshaped)

        # Temporal GAT
        graph_features = self.tgat(
            node_features, shape_info, training=training)

        # Aggregate spatial nodes: [B, T, N, D'] → [B, T, D']
        aggregated = tf.reduce_mean(graph_features, axis=2)

        # Temporal LSTM
        lstm_out = self.temporal_lstm(aggregated, training=training)

        # Predict anomaly scores
        anomaly_scores = self.anomaly_head(lstm_out, training=training)
        anomaly_scores = tf.squeeze(anomaly_scores, axis=-1)

        if training:
            ssl_losses = self.ssl_module(graph_features, training=True)
            return anomaly_scores, ssl_losses
        else:
            # Ensure SSL module variables are also built
            _ = self.ssl_module(graph_features, training=False)
            return anomaly_scores

    # def train_step(self, data):
    #     x = data[0] if isinstance(data, (tuple, list)) else data

    #     # Cast input to float32 for stable loss computations
    #     x = tf.cast(x, tf.float32)

    #     with tf.GradientTape() as tape:
    #         # Forward pass
    #         anomaly_scores, ssl_losses = self(x, training=True)
    #         anomaly_scores = tf.cast(anomaly_scores, tf.float32)

    #         # --- Compute anomaly loss (normal frames expected to have 0) ---
    #         target_scores = tf.zeros_like(anomaly_scores, dtype=tf.float32)
    #         anomaly_loss = tf.reduce_mean(
    #             tf.keras.losses.binary_crossentropy(
    #                 target_scores, anomaly_scores)
    #         )

    #         # --- Compute SSL loss ---
    #         ssl_loss = tf.constant(0.0, dtype=tf.float32)
    #         for task_name, task_loss in ssl_losses.items():
    #             weight = tf.cast(self.config['ssl_weights'].get(
    #                 task_name, 0.2), tf.float32)
    #             ssl_loss += weight * tf.cast(task_loss, tf.float32)

    #         lambda_anomaly = tf.cast(self.config['lambda_anomaly'], tf.float32)
    #         lambda_ssl = tf.cast(self.config['lambda_ssl'], tf.float32)
    #         total_loss = lambda_anomaly * anomaly_loss + lambda_ssl * ssl_loss

    #         # ✅ Scale loss for mixed precision
    #         scaled_loss = self.optimizer.get_scaled_loss(total_loss)

    #     # --- Compute gradients on scaled loss ---
    #     scaled_grads = tape.gradient(scaled_loss, self.trainable_variables)

    #     # ✅ Unscale before applying
    #     grads = self.optimizer.get_unscaled_gradients(scaled_grads)

    #     # Replace None grads (safety)
    #     grads = [tf.zeros_like(v) if g is None else g for g, v in zip(
    #         grads, self.trainable_variables)]

    #     # Apply gradients
    #     self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

    #     return {
    #         "loss": total_loss,
    #         "anomaly_loss": anomaly_loss,
    #         "ssl_loss": ssl_loss
    #     }

    def train_step(self, data):
        """
        Custom training step for Hybrid Anomaly Detector.
        Handles supervised anomaly loss + self-supervised auxiliary tasks.
        """
        clips, labels = data  # unpack (x, y)

        with tf.GradientTape() as tape:
            # Forward pass through the model
            outputs = self(clips, training=True)

            # Extract loss components
            anomaly_loss = self.compiled_loss(
                labels, outputs["anomaly_output"])
            # optional self-supervised loss
            ssl_loss = outputs.get("ssl_loss", 0.0)

            # Total weighted loss
            total_loss = (
                self.config.get("lambda_anomaly", 1.0) * anomaly_loss +
                self.config.get("lambda_ssl", 0.5) * ssl_loss
            )

        # Compute gradients normally (no mixed-precision scaling)
        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        # Update training metrics
        self.compiled_metrics.update_state(labels, outputs["anomaly_output"])

        # Update custom trackers if defined
        if hasattr(self, "anomaly_loss_tracker"):
            self.anomaly_loss_tracker.update_state(anomaly_loss)
        if hasattr(self, "ssl_loss_tracker"):
            self.ssl_loss_tracker.update_state(ssl_loss)
        if hasattr(self, "total_loss_tracker"):
            self.total_loss_tracker.update_state(total_loss)

        # Return metrics dictionary for logging
        return {
            "loss": self.total_loss_tracker.result() if hasattr(self, "total_loss_tracker") else total_loss,
            "anomaly_loss": self.anomaly_loss_tracker.result() if hasattr(self, "anomaly_loss_tracker") else anomaly_loss,
            "ssl_loss": self.ssl_loss_tracker.result() if hasattr(self, "ssl_loss_tracker") else ssl_loss,
        }

    def test_step(self, data):
        """Custom validation step — computes total, anomaly, and SSL losses properly"""
        x, _ = data
        x = tf.cast(x, tf.float32)

        # Forward pass (no SSL in evaluation mode)
        anomaly_scores = self(x, training=False)
        anomaly_scores = tf.cast(anomaly_scores, tf.float32)

        # Compute anomaly loss
        target_scores = tf.zeros_like(anomaly_scores, dtype=tf.float32)
        anomaly_loss = tf.reduce_mean(
            tf.keras.losses.binary_crossentropy(target_scores, anomaly_scores)
        )

        # Validation has no SSL tasks, so ssl_loss = 0
        ssl_loss = tf.constant(0.0, dtype=tf.float32)

        lambda_anomaly = tf.cast(self.config['lambda_anomaly'], tf.float32)
        lambda_ssl = tf.cast(self.config['lambda_ssl'], tf.float32)

        total_loss = lambda_anomaly * anomaly_loss + lambda_ssl * ssl_loss

        # ✅ Update metric trackers
        self.total_loss_tracker.update_state(total_loss)
        self.anomaly_loss_tracker.update_state(anomaly_loss)
        self.ssl_loss_tracker.update_state(ssl_loss)

        # ✅ Return dict (Keras will log `val_total_loss`, `val_anomaly_loss`, etc.)
        return {
            "total_loss": self.total_loss_tracker.result(),
            "anomaly_loss": self.anomaly_loss_tracker.result(),
            "ssl_loss": self.ssl_loss_tracker.result(),
        }

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.anomaly_loss_tracker,
            self.ssl_loss_tracker
        ]
