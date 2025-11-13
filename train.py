# import tensorflow as tf
# import os
# from datetime import datetime

# from models.hybrid_model import HybridAnomalyDetector
# from utils.dataset import create_datasets
# from config import get_config


# def train():
#     # Configuration
#     config = get_config()

#     # Create directories
#     os.makedirs(config['checkpoint_dir'], exist_ok=True)
#     os.makedirs(config['log_dir'], exist_ok=True)

#     # Data generators
#     train_gen, test_gen = create_datasets(config)

#     # Model
#     model = HybridAnomalyDetector(config)

#     # Optimizer with cosine decay
#     lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
#         initial_learning_rate=config['learning_rate'],
#         decay_steps=len(train_gen) * config['num_epochs'],
#         alpha=config['min_lr'] / config['learning_rate']
#     )

#     optimizer = tf.keras.optimizers.Adam(
#         learning_rate=lr_schedule,
#         clipnorm=1.0
#     )

#     model.compile(optimizer=optimizer)

#     # Callbacks
#     callbacks = [
#         # TensorBoard
#         tf.keras.callbacks.TensorBoard(
#             log_dir=config['log_dir'],
#             histogram_freq=1
#         ),

#         # Model checkpoint
#         tf.keras.callbacks.ModelCheckpoint(
#             filepath=os.path.join(
#                 config['checkpoint_dir'],
#                 'best_model.h5'
#             ),
#             monitor='loss',
#             save_best_only=True,
#             save_weights_only=True,
#             verbose=1
#         ),

#         # Early stopping
#         tf.keras.callbacks.EarlyStopping(
#             monitor='val_loss',
#             # monitor='loss',
#             patience=15,
#             restore_best_weights=True,
#             verbose=1
#         ),

#         # Reduce LR on plateau
#         tf.keras.callbacks.ReduceLROnPlateau(
#             monitor='loss',
#             factor=0.5,
#             patience=5,
#             min_lr=config['min_lr'],
#             verbose=1
#         )
#     ]

#     # Train
#     print("\n" + "="*50)
#     print("Starting Training")
#     print("="*50 + "\n")

#     history = model.fit(
#         train_gen,
#         epochs=config['num_epochs'],
#         callbacks=callbacks,
#         verbose=1
#     )

#     print("\n" + "="*50)
#     print("Training Completed!")
#     print("="*50 + "\n")

#     return model, history


# if __name__ == '__main__':
#     # Enable mixed precision for faster training
#     tf.keras.mixed_precision.set_global_policy('mixed_float16')

#     # Train
#     model, history = train()


# 3
# updated train code
import tensorflow as tf
import os
import numpy as np
import copy
from datetime import datetime
from sklearn.model_selection import train_test_split
from tensorflow.keras import mixed_precision
from models.hybrid_model import HybridAnomalyDetector
from utils.dataset import create_datasets
from config import get_config


def train():
    # ===============================
    # Load Configuration
    # ===============================
    config = get_config()
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)

    # ===============================
    # Create Data Generators
    # ===============================
    train_gen, _ = create_datasets(config)  # only use training set here

    # Split small validation set (10% of train clips)
    val_gen = copy.deepcopy(train_gen)
    total = len(train_gen.clips)
    indices = np.arange(total)
    np.random.shuffle(indices)
    split = int(0.9 * total)
    train_gen.clips = [train_gen.clips[i] for i in indices[:split]]
    val_gen.clips = [val_gen.clips[i] for i in indices[split:]]
    val_gen.shuffle = False

    print(
        f"✅ Training clips: {len(train_gen.clips)} | Validation clips: {len(val_gen.clips)}")

    # ===============================
    # Model & Optimizer
    # ===============================
    # Automatically choose based on hardware
    if not tf.config.list_physical_devices('GPU'):
        mixed_precision.set_global_policy('float32')
        print("⚙️ Running on CPU - using float32 precision")
    else:
        mixed_precision.set_global_policy('mixed_float16')
        print("⚙️ Running on GPU - using mixed_float16 precision")
    model = HybridAnomalyDetector(config)

    lr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=config['learning_rate'],
        first_decay_steps=len(train_gen) * 20,
        t_mul=2.0,
        m_mul=0.8,
        alpha=config['min_lr'] / config['learning_rate']
    )

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=config['weight_decay'],
        clipnorm=1.0
    )

    model.compile(optimizer=optimizer)

    # ===============================
    # Callbacks
    # ===============================
    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=config['log_dir']),
        # Model checkpoint – monitor total loss
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(config['checkpoint_dir'], 'best_model.h5'),
            monitor='val_total_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),

        # Early stopping – based on validation total loss
        tf.keras.callbacks.EarlyStopping(
            monitor='val_total_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),

        # Reduce LR when validation total loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_total_loss',
            factor=0.5,
            patience=5,
            min_lr=config['min_lr'],
            verbose=1
        )

    ]

    # ===============================
    # Training Loop
    # ===============================
    print("\n" + "="*60)
    print("🚀 Starting Training of Hybrid Anomaly Detector")
    print("="*60 + "\n")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config['num_epochs'],
        callbacks=callbacks,
        verbose=1
    )

    print("\n" + "="*60)
    print("✅ Training Completed Successfully!")
    print("="*60 + "\n")

    return model, history


if __name__ == '__main__':
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    model, history = train()
