# import tensorflow as tf
# import numpy as np
# import os
# import glob
# from pathlib import Path


# class UCSDPed2DataGenerator(tf.keras.utils.Sequence):
#     """
#     Data generator for UCSD Ped2 dataset with ResNet features
#     """

#     def __init__(self, feature_dir, mode='train', clip_length=16,
#                  stride=4, batch_size=8, shuffle=True):
#         """
#         Args:
#             feature_dir: Path to ResNet features
#             mode: 'train' or 'test'
#             clip_length: Number of frames per clip
#             stride: Temporal stride
#             batch_size: Batch size
#             shuffle: Shuffle data
#         """
#         self.feature_dir = os.path.join(feature_dir, mode)
#         self.mode = mode
#         self.clip_length = clip_length
#         self.stride = stride
#         self.batch_size = batch_size
#         self.shuffle = shuffle

#         # Load feature files
#         self.feature_files = sorted(glob.glob(
#             os.path.join(self.feature_dir, '*.npy')
#         ))

#         # Build clip index
#         self.clips = self._build_clip_index()

#         # Shuffle on initialization
#         if self.shuffle:
#             np.random.shuffle(self.clips)

#         print(f"Loaded {len(self.clips)} clips from {mode} set")

#     def _build_clip_index(self):
#         """Build index of all clips"""
#         clips = []

#         for video_idx, feat_file in enumerate(self.feature_files):
#             # Load to get shape
#             features = np.load(feat_file)
#             num_frames = features.shape[0]

#             # Create clips
#             for start in range(0, num_frames - self.clip_length + 1, self.stride):
#                 clips.append({
#                     'video_idx': video_idx,
#                     'video_path': feat_file,
#                     'start_frame': start,
#                     'end_frame': start + self.clip_length
#                 })

#         return clips

#     def __len__(self):
#         """Number of batches per epoch"""
#         return int(np.ceil(len(self.clips) / self.batch_size))

#     def __getitem__(self, idx):
#         """Get batch at index"""

#         # Get batch clips
#         batch_clips = self.clips[
#             idx * self.batch_size:(idx + 1) * self.batch_size
#         ]

#         # Load features
#         batch_features = []
#         batch_labels = []

#         for clip_info in batch_clips:
#             features = np.load(clip_info['video_path'])
#             clip_features = features[
#                 clip_info['start_frame']:clip_info['end_frame']
#             ]

#             batch_features.append(clip_features)
#             # Training data is always normal (label=0)
#             batch_labels.append(0 if self.mode == 'train' else -1)

#         # Convert to numpy arrays
#         batch_features = np.array(batch_features, dtype=np.float32)
#         batch_labels = np.array(batch_labels, dtype=np.int32)
#         print(f"Clip shapes in batch: {[f.shape for f in batch_features]}")

#         return batch_features, batch_labels

#     def on_epoch_end(self):
#         """Shuffle after each epoch"""
#         if self.shuffle:
#             np.random.shuffle(self.clips)


# def create_datasets(config):
#     """Create train and test generators"""

#     train_gen = UCSDPed2DataGenerator(
#         feature_dir=config['feature_dir'],
#         mode='train',
#         clip_length=config['clip_length'],
#         stride=config['train_stride'],
#         batch_size=config['batch_size'],
#         shuffle=True
#     )

#     test_gen = UCSDPed2DataGenerator(
#         feature_dir=config['feature_dir'],
#         mode='test',
#         clip_length=config['clip_length'],
#         stride=config['test_stride'],
#         batch_size=config['test_batch_size'],
#         shuffle=False
#     )

#     return train_gen, test_gen


import tensorflow as tf
import numpy as np
import os
import glob


class UCSDPed2DataGenerator(tf.keras.utils.Sequence):
    """
    Data generator for UCSD Ped2 dataset using pre-extracted features (e.g., ResNet/I3D).
    Returns only feature batches — no labels — since the model computes its own loss internally.
    """

    def __init__(self, feature_dir, mode='train', clip_length=16,
                 stride=4, batch_size=8, shuffle=True):
        """
        Args:
            feature_dir: Path to precomputed .npy feature files.
            mode: 'train' or 'test'.
            clip_length: Number of frames per temporal clip.
            stride: Frame stride when sampling clips.
            batch_size: Number of clips per batch.
            shuffle: Whether to shuffle clip order each epoch.
        """
        self.feature_dir = os.path.join(feature_dir, mode)
        self.mode = mode
        self.clip_length = clip_length
        self.stride = stride
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Load .npy feature files
        self.feature_files = sorted(
            glob.glob(os.path.join(self.feature_dir, '*.npy')))

        # Build all clip indices from videos
        self.clips = self._build_clip_index()

        if self.shuffle:
            np.random.shuffle(self.clips)

        print(
            f"✅ Loaded {len(self.clips)} clips from '{mode}' set ({len(self.feature_files)} videos).")

    def _build_clip_index(self):
        """Build a list of all clips with frame start/end indices."""
        clips = []
        for video_idx, feat_file in enumerate(self.feature_files):
            # lazy load for large files
            features = np.load(feat_file, mmap_mode='r')
            num_frames = features.shape[0]

            for start in range(0, num_frames - self.clip_length + 1, self.stride):
                clips.append({
                    'video_idx': video_idx,
                    'video_path': feat_file,
                    'start_frame': start,
                    'end_frame': start + self.clip_length
                })
        return clips

    def __len__(self):
        """Number of batches per epoch."""
        return int(np.ceil(len(self.clips) / self.batch_size))

    def __getitem__(self, idx):
        """Return one batch of feature clips."""
        batch_clips = self.clips[idx *
                                 self.batch_size:(idx + 1) * self.batch_size]
        batch_features = []

        for clip_info in batch_clips:
            features = np.load(clip_info['video_path'])
            clip = features[clip_info['start_frame']:clip_info['end_frame']]

            # Normalize feature vectors per frame (L2 norm)
            clip = clip / (np.linalg.norm(clip, axis=-1, keepdims=True) + 1e-8)

            batch_features.append(clip)

        batch_features = np.array(batch_features, dtype=np.float32)

        # return batch_features  # ✅ Only features — no labels!
        return batch_features, np.zeros((len(batch_features), 1), dtype=np.float32)

    def on_epoch_end(self):
        """Shuffle clips at the end of each epoch."""
        if self.shuffle:
            np.random.shuffle(self.clips)


def create_datasets(config):
    """Create train and test generators from config."""
    train_gen = UCSDPed2DataGenerator(
        feature_dir=config['feature_dir'],
        mode='train',
        clip_length=config['clip_length'],
        stride=config['train_stride'],
        batch_size=config['batch_size'],
        shuffle=True
    )

    test_gen = UCSDPed2DataGenerator(
        feature_dir=config['feature_dir'],
        mode='test',
        clip_length=config['clip_length'],
        stride=config['test_stride'],
        batch_size=config['test_batch_size'],
        shuffle=False
    )

    return train_gen, test_gen
