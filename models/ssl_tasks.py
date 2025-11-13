# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# class ArrowOfTimeTask(keras.layers.Layer):
#     """Task 1: Predict temporal direction"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.lstm = layers.LSTM(hidden_dim, return_sequences=False)
#         self.classifier = keras.Sequential([
#             layers.Dense(64, activation='relu'),
#             layers.Dropout(0.3),
#             layers.Dense(2, activation='softmax')  # Binary: forward/backward
#         ])

#     def call(self, features, training=False):
#         """
#         Args:
#             features: [B, T, D]
#         Returns:
#             logits: [B, 2]
#         """
#         h = self.lstm(features, training=training)
#         logits = self.classifier(h, training=training)
#         return logits


# class MotionIrregularityTask(keras.layers.Layer):
#     """Task 2: Distinguish consecutive vs intermittent pairs"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.encoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             layers.Dropout(0.3),
#             layers.Dense(64, activation='relu')
#         ])

#         self.classifier = layers.Dense(2, activation='softmax')

#     def call(self, frame_pairs, training=False):
#         """
#         Args:
#             frame_pairs: [B, 2, D]
#         Returns:
#             logits: [B, 2]
#         """
#         B = tf.shape(frame_pairs)[0]
#         D = tf.shape(frame_pairs)[2]

#         # Flatten pairs
#         paired = tf.reshape(frame_pairs, [B, 2 * D])

#         # Encode and classify
#         encoded = self.encoder(paired, training=training)
#         logits = self.classifier(encoded)

#         return logits


# class FeatureReconstructionTask(keras.layers.Layer):
#     """Task 3: Reconstruct middle frame"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.encoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             layers.Dropout(0.3)
#         ])

#         self.decoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             # layers.Dense(None)  # Will be set in build
#         ])

#     def build(self, input_shape):
#         # input_shape: [(B, D), (B, D)]
#         D = input_shape[0][-1]
#         self.encoder.layers[0].units = 128
#         self.decoder.layers[-1].units = D
#         super().build(input_shape)

#     def call(self, inputs, training=False):
#         """
#         Args:
#             inputs: [frame_t_minus, frame_t_plus]
#         Returns:
#             reconstructed: [B, D]
#         """
#         frame_t_minus, frame_t_plus = inputs

#         # Concatenate
#         concat = tf.concat([frame_t_minus, frame_t_plus], axis=1)

#         # Encode and decode
#         encoded = self.encoder(concat, training=training)
#         reconstructed = self.decoder(encoded, training=training)

#         return reconstructed


# class ContrastiveLearningTask(keras.layers.Layer):
#     """Task 4: NT-Xent contrastive loss"""

#     def __init__(self, projection_dim=128, temperature=0.07, **kwargs):
#         super().__init__(**kwargs)
#         self.temperature = temperature

#         self.projection = keras.Sequential([
#             layers.Dense(projection_dim, activation='relu'),
#             layers.Dense(projection_dim)
#         ])

#     def call(self, features_1, features_2, training=False):
#         """
#         Args:
#             features_1, features_2: [B, D] augmented views
#         Returns:
#             loss: Scalar contrastive loss
#         """
#         # Project
#         z1 = self.projection(features_1, training=training)
#         z2 = self.projection(features_2, training=training)

#         # Normalize
#         z1 = tf.math.l2_normalize(z1, axis=1)
#         z2 = tf.math.l2_normalize(z2, axis=1)

#         B = tf.shape(z1)[0]

#         # Concatenate
#         z = tf.concat([z1, z2], axis=0)  # [2B, D]

#         # Similarity matrix
#         sim_matrix = tf.matmul(z, z, transpose_b=True) / self.temperature

#         # Mask out self-similarity
#         mask = tf.eye(2 * B, dtype=tf.bool)
#         sim_matrix = tf.where(mask, -1e9, sim_matrix)

#         # Labels: positive pairs
#         labels = tf.concat([
#             tf.range(B, 2 * B),
#             tf.range(0, B)
#         ], axis=0)

#         # NT-Xent loss
#         loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
#             labels=labels,
#             logits=sim_matrix
#         )

#         return tf.reduce_mean(loss)


# class MultiTaskSSL(keras.layers.Layer):
#     """Combined Multi-Task Self-Supervised Learning"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.arrow_of_time = ArrowOfTimeTask(hidden_dim)
#         self.motion_irregular = MotionIrregularityTask(hidden_dim)
#         self.reconstruction = FeatureReconstructionTask(hidden_dim)
#         self.contrastive = ContrastiveLearningTask(hidden_dim)

#     def call(self, features, training=False):
#         """
#         Args:
#             features: [B, T, N, D] or [B, T, D]
#         Returns:
#             Dictionary of SSL losses
#         """
#         if not training:
#             return {}

#         # Flatten spatial if needed
#         if len(features.shape) == 4:
#             B, T, N, D = features.shape
#             features = tf.reduce_mean(features, axis=2)  # [B, T, D]
#         else:
#             B, T, D = features.shape

#         losses = {}

#         # Task 1: Arrow of Time
#         forward_seq = features
#         backward_seq = tf.reverse(features, axis=[1])

#         forward_logits = self.arrow_of_time(forward_seq, training=training)
#         backward_logits = self.arrow_of_time(backward_seq, training=training)

#         forward_labels = tf.ones([B], dtype=tf.int32)
#         backward_labels = tf.zeros([B], dtype=tf.int32)

#         loss_arrow = tf.keras.losses.sparse_categorical_crossentropy(
#             forward_labels, forward_logits
#         ) + tf.keras.losses.sparse_categorical_crossentropy(
#             backward_labels, backward_logits
#         )
#         losses['arrow_of_time'] = tf.reduce_mean(loss_arrow)

#         # Task 2: Motion Irregularity (if enough frames)
#         if T >= 3:
#             consecutive_pairs = tf.stack(
#                 [features[:, 0], features[:, 1]], axis=1)
#             intermittent_pairs = tf.stack(
#                 [features[:, 0], features[:, -1]], axis=1)

#             cons_logits = self.motion_irregular(
#                 consecutive_pairs, training=training)
#             interm_logits = self.motion_irregular(
#                 intermittent_pairs, training=training)

#             cons_labels = tf.ones([B], dtype=tf.int32)
#             interm_labels = tf.zeros([B], dtype=tf.int32)

#             loss_motion = tf.keras.losses.sparse_categorical_crossentropy(
#                 cons_labels, cons_logits
#             ) + tf.keras.losses.sparse_categorical_crossentropy(
#                 interm_labels, interm_logits
#             )
#             losses['motion_irregularity'] = tf.reduce_mean(loss_motion)

#         # Task 3: Reconstruction (if enough frames)
#         if T >= 3:
#             frame_t_minus = tf.reshape(features[:, :-2], [-1, D])
#             frame_t = tf.reshape(features[:, 1:-1], [-1, D])
#             frame_t_plus = tf.reshape(features[:, 2:], [-1, D])

#             reconstructed = self.reconstruction(
#                 [frame_t_minus, frame_t_plus],
#                 training=training
#             )

#             loss_recon = tf.reduce_mean(
#                 tf.keras.losses.mse(frame_t, reconstructed)
#             )
#             losses['reconstruction'] = loss_recon

#         # Task 4: Contrastive Learning
#         mid_frame = features[:, T // 2]
#         view1 = mid_frame + tf.random.normal(tf.shape(mid_frame), stddev=0.1)
#         view2 = mid_frame + tf.random.normal(tf.shape(mid_frame), stddev=0.1)

#         loss_contrastive = self.contrastive(view1, view2, training=training)
#         losses['contrastive'] = loss_contrastive

#         return losses

# 3

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers


# class ArrowOfTimeTask(keras.layers.Layer):
#     """Task 1: Predict temporal direction"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.lstm = layers.LSTM(hidden_dim, return_sequences=False)
#         self.classifier = keras.Sequential([
#             layers.Dense(64, activation='relu'),
#             layers.Dropout(0.3),
#             layers.Dense(2, activation='softmax')  # Binary: forward/backward
#         ])

#     def call(self, features, training=False):
#         """
#         Args:
#             features: [B, T, D]
#         Returns:
#             logits: [B, 2]
#         """
#         h = self.lstm(features, training=training)
#         logits = self.classifier(h, training=training)
#         return logits


# class MotionIrregularityTask(keras.layers.Layer):
#     """Task 2: Distinguish consecutive vs intermittent pairs"""

#     def __init__(self, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.encoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             layers.Dropout(0.3),
#             layers.Dense(64, activation='relu')
#         ])

#         self.classifier = layers.Dense(2, activation='softmax')

#     def call(self, frame_pairs, training=False):
#         """
#         Args:
#             frame_pairs: [B, 2, D]
#         Returns:
#             logits: [B, 2]
#         """
#         B = tf.shape(frame_pairs)[0]
#         D = tf.shape(frame_pairs)[2]

#         # Flatten pairs
#         paired = tf.reshape(frame_pairs, [B, 2 * D])

#         # Encode and classify
#         encoded = self.encoder(paired, training=training)
#         logits = self.classifier(encoded)

#         return logits


# class FeatureReconstructionTask(keras.layers.Layer):
#     """Task 3: Reconstruct middle frame"""

#     def __init__(self, input_dim, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.input_dim = input_dim
#         self.hidden_dim = hidden_dim

#         # Encoder: takes concatenated features [2*D] -> hidden_dim
#         self.encoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             layers.Dropout(0.3)
#         ])

#         # Decoder: hidden_dim -> D (reconstruct original feature)
#         self.decoder = keras.Sequential([
#             layers.Dense(hidden_dim, activation='relu'),
#             layers.Dense(input_dim)  # Reconstruct to original dimension
#         ])

#     def call(self, inputs, training=False):
#         """
#         Args:
#             inputs: [frame_t_minus, frame_t_plus]
#                 frame_t_minus: [B, D]
#                 frame_t_plus: [B, D]
#         Returns:
#             reconstructed: [B, D]
#         """
#         frame_t_minus, frame_t_plus = inputs

#         # Concatenate neighbors
#         concat = tf.concat([frame_t_minus, frame_t_plus], axis=1)

#         # Encode and decode
#         encoded = self.encoder(concat, training=training)
#         reconstructed = self.decoder(encoded, training=training)

#         return reconstructed


# class ContrastiveLearningTask(keras.layers.Layer):
#     """Task 4: NT-Xent contrastive loss"""

#     def __init__(self, projection_dim=128, temperature=0.07, **kwargs):
#         super().__init__(**kwargs)
#         self.temperature = temperature

#         self.projection = keras.Sequential([
#             layers.Dense(projection_dim, activation='relu'),
#             layers.Dense(projection_dim)
#         ])

#     def call(self, features_1, features_2, training=False):
#         """
#         Args:
#             features_1, features_2: [B, D] augmented views
#         Returns:
#             loss: Scalar contrastive loss
#         """
#         # Project
#         z1 = self.projection(features_1, training=training)
#         z2 = self.projection(features_2, training=training)

#         # Normalize
#         z1 = tf.math.l2_normalize(z1, axis=1)
#         z2 = tf.math.l2_normalize(z2, axis=1)

#         B = tf.shape(z1)[0]

#         # Concatenate
#         z = tf.concat([z1, z2], axis=0)  # [2B, D]

#         # Similarity matrix
#         sim_matrix = tf.matmul(z, z, transpose_b=True) / self.temperature

#         # Mask out self-similarity
#         mask = tf.eye(2 * B, dtype=tf.bool)
#         sim_matrix = tf.where(mask, -1e9, sim_matrix)

#         # Labels: positive pairs
#         labels = tf.concat([
#             tf.range(B, 2 * B),
#             tf.range(0, B)
#         ], axis=0)

#         # NT-Xent loss
#         loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
#             labels=labels,
#             logits=sim_matrix
#         )

#         return tf.reduce_mean(loss)


# class MultiTaskSSL(keras.layers.Layer):
#     """Combined Multi-Task Self-Supervised Learning"""

#     def __init__(self, input_dim, hidden_dim=128, **kwargs):
#         super().__init__(**kwargs)

#         self.input_dim = input_dim
#         self.hidden_dim = hidden_dim

#         # Initialize all SSL tasks
#         self.arrow_of_time = ArrowOfTimeTask(hidden_dim)
#         self.motion_irregular = MotionIrregularityTask(hidden_dim)
#         self.reconstruction = FeatureReconstructionTask(input_dim, hidden_dim)
#         self.contrastive = ContrastiveLearningTask(hidden_dim)

#     def call(self, features, training=False):
#         """
#         Args:
#             features: [B, T, N, D] or [B, T, D]
#         Returns:
#             Dictionary of SSL losses
#         """
#         if not training:
#             return {}

#         # Flatten spatial if needed
#         if len(features.shape) == 4:
#             B, T, N, D = features.shape
#             features = tf.reduce_mean(features, axis=2)  # [B, T, D]
#         else:
#             B, T, D = features.shape

#         losses = {}

#         # Task 1: Arrow of Time
#         forward_seq = features
#         backward_seq = tf.reverse(features, axis=[1])

#         forward_logits = self.arrow_of_time(forward_seq, training=training)
#         backward_logits = self.arrow_of_time(backward_seq, training=training)

#         forward_labels = tf.ones([B], dtype=tf.int32)
#         backward_labels = tf.zeros([B], dtype=tf.int32)

#         loss_arrow = tf.keras.losses.sparse_categorical_crossentropy(
#             forward_labels, forward_logits
#         ) + tf.keras.losses.sparse_categorical_crossentropy(
#             backward_labels, backward_logits
#         )
#         losses['arrow_of_time'] = tf.reduce_mean(loss_arrow)

#         # Task 2: Motion Irregularity (if enough frames)
#         if T >= 3:
#             consecutive_pairs = tf.stack(
#                 [features[:, 0], features[:, 1]], axis=1)
#             intermittent_pairs = tf.stack(
#                 [features[:, 0], features[:, -1]], axis=1)

#             cons_logits = self.motion_irregular(
#                 consecutive_pairs, training=training)
#             interm_logits = self.motion_irregular(
#                 intermittent_pairs, training=training)

#             cons_labels = tf.ones([B], dtype=tf.int32)
#             interm_labels = tf.zeros([B], dtype=tf.int32)

#             loss_motion = tf.keras.losses.sparse_categorical_crossentropy(
#                 cons_labels, cons_logits
#             ) + tf.keras.losses.sparse_categorical_crossentropy(
#                 interm_labels, interm_logits
#             )
#             losses['motion_irregularity'] = tf.reduce_mean(loss_motion)

#         # Task 3: Reconstruction (if enough frames)
#         if T >= 3:
#             frame_t_minus = tf.reshape(features[:, :-2], [-1, D])
#             frame_t = tf.reshape(features[:, 1:-1], [-1, D])
#             frame_t_plus = tf.reshape(features[:, 2:], [-1, D])

#             reconstructed = self.reconstruction(
#                 [frame_t_minus, frame_t_plus],
#                 training=training
#             )

#             loss_recon = tf.reduce_mean(
#                 tf.keras.losses.mse(frame_t, reconstructed)
#             )
#             losses['reconstruction'] = loss_recon

#         # Task 4: Contrastive Learning
#         mid_frame = features[:, T // 2]
#         view1 = mid_frame + tf.random.normal(tf.shape(mid_frame), stddev=0.1)
#         view2 = mid_frame + tf.random.normal(tf.shape(mid_frame), stddev=0.1)

#         loss_contrastive = self.contrastive(view1, view2, training=training)
#         losses['contrastive'] = loss_contrastive

#         return losses


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ArrowOfTimeTask(keras.layers.Layer):
    def __init__(self, hidden_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.lstm = layers.LSTM(hidden_dim, return_sequences=False)
        self.classifier = keras.Sequential([
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(2, activation='softmax')
        ])

    def call(self, features, training=False):
        h = self.lstm(features, training=training)
        logits = self.classifier(h, training=training)
        return logits


class MotionIrregularityTask(keras.layers.Layer):
    def __init__(self, hidden_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.encoder = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu')
        ])
        self.classifier = layers.Dense(2, activation='softmax')

    def call(self, frame_pairs, training=False):
        B = tf.shape(frame_pairs)[0]
        D = tf.shape(frame_pairs)[2]
        paired = tf.reshape(frame_pairs, [B, 2 * D])
        encoded = self.encoder(paired, training=training)
        logits = self.classifier(encoded)
        return logits


class FeatureReconstructionTask(keras.layers.Layer):
    def __init__(self, input_dim, hidden_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        # self.input_dim = 256
        self.hidden_dim = hidden_dim
        self.encoder = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dropout(0.3)
        ])
        self.decoder = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(input_dim)
        ])

    def call(self, inputs, training=False):
        print("""""""""""""""""""""""""""""""")
        tf.print("Inputs shape:", tf.shape(inputs))

        print("""""""""""""""""""""""""""""""")
        frame_t_minus, frame_t_plus = inputs
        concat = tf.concat([frame_t_minus, frame_t_plus], axis=1)
        encoded = self.encoder(concat, training=training)
        reconstructed = self.decoder(encoded, training=training)
        return reconstructed


class ContrastiveLearningTask(keras.layers.Layer):
    def __init__(self, projection_dim=128, temperature=0.07, **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature
        self.projection = keras.Sequential([
            layers.Dense(projection_dim, activation='relu'),
            layers.Dense(projection_dim)
        ])

    def call(self, features_1, features_2, training=False):
        z1 = self.projection(features_1, training=training)
        z2 = self.projection(features_2, training=training)
        z1 = tf.math.l2_normalize(z1, axis=1)
        z2 = tf.math.l2_normalize(z2, axis=1)
        B = tf.shape(z1)[0]
        z = tf.concat([z1, z2], axis=0)  # [2B, D]
        sim_matrix = tf.matmul(z, z, transpose_b=True) / self.temperature
        mask = tf.eye(2 * B, dtype=tf.bool)
        # sim_matrix = tf.where(mask, -1e9, sim_matrix)
        sim_matrix = tf.where(
            mask, tf.constant(-1e9, dtype=sim_matrix.dtype), sim_matrix)
        labels = tf.concat([
            tf.range(B, 2 * B),
            tf.range(0, B)
        ], axis=0)
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels,
            logits=sim_matrix
        )
        return tf.reduce_mean(loss)


class MultiTaskSSL(keras.layers.Layer):
    def __init__(self, input_dim, hidden_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.arrow_of_time = ArrowOfTimeTask(hidden_dim)
        self.motion_irregular = MotionIrregularityTask(hidden_dim)
        self.reconstruction = FeatureReconstructionTask(input_dim, hidden_dim)
        self.contrastive = ContrastiveLearningTask(hidden_dim)

    def call(self, features, training=False):
        if not training:
            return {}

        # --- Change 1: Always use tf.shape for dynamic sizes ---
        if len(features.shape) == 4:
            dyn_shape = tf.shape(features)
            B = dyn_shape[0]
            T = dyn_shape[1]
            D = dyn_shape[3]
            features = tf.reduce_mean(features, axis=2)  # [B, T, D]
        else:
            dyn_shape = tf.shape(features)
            B = dyn_shape[0]
            T = dyn_shape[1]
            D = dyn_shape[2]

        losses = {}

        # Arrow of Time
        forward_seq = features
        backward_seq = tf.reverse(features, axis=[1])
        forward_logits = self.arrow_of_time(forward_seq, training=training)
        backward_logits = self.arrow_of_time(backward_seq, training=training)
        forward_labels = tf.ones([B], dtype=tf.int32)   # --- Change 2 ---
        backward_labels = tf.zeros([B], dtype=tf.int32)  # --- Change 2 ---
        loss_arrow = tf.keras.losses.sparse_categorical_crossentropy(
            forward_labels, forward_logits
        ) + tf.keras.losses.sparse_categorical_crossentropy(
            backward_labels, backward_logits
        )
        losses['arrow_of_time'] = tf.reduce_mean(loss_arrow)

        # Motion Irregularity
        # --- Change 3: Remove "if T >= 3" or ensure safety by using tf.cond ---
        enough_frames = tf.greater_equal(T, 3)

        def motion_block():
            consecutive_pairs = tf.stack(
                [features[:, 0], features[:, 1]], axis=1)
            intermittent_pairs = tf.stack(
                [features[:, 0], features[:, -1]], axis=1)
            cons_logits = self.motion_irregular(
                consecutive_pairs, training=training)
            interm_logits = self.motion_irregular(
                intermittent_pairs, training=training)
            cons_labels = tf.ones([B], dtype=tf.int32)
            interm_labels = tf.zeros([B], dtype=tf.int32)
            loss_motion = tf.keras.losses.sparse_categorical_crossentropy(
                cons_labels, cons_logits
            ) + tf.keras.losses.sparse_categorical_crossentropy(
                interm_labels, interm_logits
            )
            return tf.reduce_mean(loss_motion)
        losses['motion_irregularity'] = tf.cond(
            enough_frames, motion_block,
            # Use base input dtype
            lambda: tf.constant(0.0, dtype=features.dtype)
        )

        # Reconstruction (if enough frames)

        def recon_block():
            # frame_t_minus = tf.reshape(features[:, :-2], [-1, D])
            # frame_t = tf.reshape(features[:, 1:-1], [-1, D])
            # frame_t_plus = tf.reshape(features[:, 2:], [-1, D])

            shape = tf.shape(features)
            batch_size = shape[0]
            seq_len = shape[1]

            frame_t_minus = tf.reshape(
                features[:, :-2], [batch_size * (seq_len - 2), self.input_dim])
            frame_t = tf.reshape(
                features[:, 1:-1], [batch_size * (seq_len - 2), self.input_dim])
            frame_t_plus = tf.reshape(
                features[:, 2:], [batch_size * (seq_len - 2), self.input_dim])

            reconstructed = self.reconstruction(
                [frame_t_minus, frame_t_plus], training=training
            )
            loss_recon = tf.reduce_mean(
                tf.keras.losses.mse(frame_t, reconstructed)
            )
            return loss_recon
        losses['reconstruction'] = tf.cond(
            enough_frames, recon_block, lambda: tf.constant(0.0, dtype=features.dtype))

        # Contrastive
        def contrast_block():
            mid_frame = features[:, T // 2]
            view1 = mid_frame + \
                tf.random.normal(tf.shape(mid_frame),
                                 stddev=0.1, dtype=mid_frame.dtype)
            view2 = mid_frame + \
                tf.random.normal(tf.shape(mid_frame),
                                 stddev=0.1, dtype=mid_frame.dtype)
            loss_contrastive = self.contrastive(
                view1, view2, training=training)
            return loss_contrastive
        losses['contrastive'] = tf.cond(
            enough_frames, contrast_block, lambda: tf.constant(0.0, dtype=features.dtype))

        return losses
