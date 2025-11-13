# def get_config():
#     """Configuration dictionary"""
#     config = {
#         # Data
#         'feature_dir': 'features',
#         'clip_length': 16,
#         'train_stride': 4,
#         'test_stride': 1,
#         'feature_dim': 2048,  # ResNet50 output
#         'output_dim': 256,

#         # Model
#         'spatial_k': 4,
#         'temporal_k': 2,
#         'hidden_dim': 128,
#         'output_dim': 256,
#         'num_gat_layers': 3,
#         'num_heads': 4,
#         'lstm_hidden_dim': 128,
#         'ssl_hidden_dim': 128,
#         'dropout': 0.3,

#         # Training
#         'batch_size': 8,
#         'test_batch_size': 1,
#         'num_epochs': 100,
#         'learning_rate': 1e-4,
#         'min_lr': 1e-6,
#         'weight_decay': 1e-5,

#         # Loss weights
#         'lambda_anomaly': 1.0,
#         'lambda_ssl': 0.5,
#         'ssl_weights': {
#             'arrow_of_time': 0.2,
#             'motion_irregularity': 0.3,
#             'reconstruction': 0.3,
#             'contrastive': 0.2
#         },

#         # Labels
#         'gt_mask_dir': './labels',
#         # Paths
#         'checkpoint_dir': './checkpoints',
#         'log_dir': './logs'
#     }

#     return config


def get_config():
    """
    Configuration dictionary for Hybrid Anomaly Detection on UCSD Ped2.
    Includes optimized hyperparameters for training stability and evaluation performance.
    """

    config = {
        # ===============================
        # 🔹 DATA SETTINGS
        # ===============================
        # Directory containing pre-extracted ResNet/I3D features
        'feature_dir': './features',
        # Ground-truth anomaly label files (.npy per test video)
        'gt_mask_dir': './labels',

        'clip_length': 16,                 # Frames per temporal clip
        'train_stride': 4,                 # Temporal stride during training
        'test_stride': 1,                  # Temporal stride during evaluation
        # Feature dimension per frame (ResNet50 = 2048)
        'feature_dim': 2048,
        'output_dim': 256,                 # Output dim after GAT

        # ===============================
        # 🔹 MODEL ARCHITECTURE
        # ===============================
        'spatial_k': 8,                    # Number of spatial neighbors
        'temporal_k': 4,                   # Number of temporal neighbors
        'hidden_dim': 128,                 # Hidden dim for GAT layers
        'output_dim': 256,                 # TGAT output dim (input to LSTM)
        'num_gat_layers': 2,               # Slightly shallower for stability
        'num_heads': 4,                    # Multi-head attention
        # LSTM hidden dimension (bidirectional → 512 total)
        'lstm_hidden_dim': 256,
        'ssl_hidden_dim': 128,             # SSL hidden dim
        'dropout': 0.2,                    # Dropout for all layers

        # ===============================
        # 🔹 TRAINING CONFIG
        # ===============================
        'batch_size': 8,
        'test_batch_size': 1,
        'num_epochs': 150,                 # Extended training for stability

        # Learning rate schedule
        'learning_rate': 3e-4,             # Slightly higher initial LR
        'min_lr': 1e-6,                    # Minimum LR for cosine restarts
        'weight_decay': 1e-5,              # AdamW regularization weight

        # Loss balance
        'lambda_anomaly': 0.7,             # Weight for anomaly detection loss
        'lambda_ssl': 1.3,                 # Weight for SSL loss

        # SSL task-specific weights
        'ssl_weights': {
            'arrow_of_time': 0.1,          # Temporal direction prediction
            'motion_irregularity': 0.3,    # Detect inconsistent motion
            'reconstruction': 0.4,         # Frame-level reconstruction loss
            'contrastive': 0.2             # Contrastive temporal consistency
        },

        # ===============================
        # 🔹 PATHS
        # ===============================
        'checkpoint_dir': './checkpoints',  # Directory to save model checkpoints
        'log_dir': './logs',               # TensorBoard logs directory
        'results_dir': './results'         # Directory to save evaluation outputs
    }

    return config
