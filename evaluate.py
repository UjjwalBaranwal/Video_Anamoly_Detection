# # import os
# # import numpy as np
# # import tensorflow as tf
# # import matplotlib.pyplot as plt
# # from sklearn.metrics import roc_auc_score
# # from utils.dataset import UCSDPed2DataGenerator
# # from models.hybrid_model import HybridAnomalyDetector
# # from config import get_config
# # from PIL import Image


# # def load_ground_truth_masks(gt_dir, video_name, start_frame, clip_length):
# #     """
# #     Load binary ground truth mask frames corresponding to a clip.
# #     Args:
# #         gt_dir: directory containing ground truth mask images
# #         video_name: str, video folder name
# #         start_frame: int, starting frame index of clip
# #         clip_length: int, number of frames in clip
# #     Returns:
# #         np.array (clip_length,) with binary labels (0/1)
# #     """
# #     masks = []
# #     for i in range(start_frame, start_frame + clip_length):
# #         mask_path = os.path.join(gt_dir, video_name, f'frame{i:06d}.png')
# #         mask_img = Image.open(mask_path).convert('L')
# #         mask_np = np.array(mask_img)
# #         is_anomaly = 1 if np.any(mask_np > 0) else 0
# #         masks.append(is_anomaly)
# #     return np.array(masks, dtype=np.int32)


# # def plot_scores_vs_gt(scores, gt, save_path=None):
# #     plt.figure(figsize=(12, 4))
# #     plt.plot(scores, label='Anomaly Scores')
# #     plt.plot(gt, label='Ground Truth', alpha=0.7)
# #     plt.xlabel('Frame')
# #     plt.ylabel('Score / Label')
# #     plt.title('Anomaly Scores vs Ground Truth')
# #     plt.legend()
# #     if save_path:
# #         plt.savefig(save_path)
# #     plt.show()


# # def main():
# #     config = get_config()

# #     batch_size = config['test_batch_size']
# #     clip_length = config['clip_length']
# #     feature_dim = config['feature_dim']

# #     gt_mask_dir = config['gt_mask_dir']

# #     test_gen = UCSDPed2DataGenerator(
# #         feature_dir=config['feature_dir'],
# #         mode='test',
# #         clip_length=clip_length,
# #         stride=config['test_stride'],
# #         batch_size=batch_size,
# #         shuffle=False
# #     )

# #     model = HybridAnomalyDetector(config)

# #     # Build model variables by running dummy input (builds all nested weights including SSL module)
# #     # dummy_input = tf.random.normal(
# #     #     [1, clip_length, config['feature_dim']], dtype=tf.float32)
# #     # _ = model(dummy_input, training=False)

# #     # model.build(input_shape=(None, clip_length, config['feature_dim']))
# #     dummy_input = tf.random.normal(
# #         [1, clip_length, config['feature_dim']], dtype=tf.float32)
# #     _ = model(dummy_input, training=False)

# #     model.summary()

# #     print("Model built. Loading weights now...")
# #     model.load_weights(os.path.join(config['checkpoint_dir'], 'best_model.h5'))
# #     print("Weights loaded successfully.")

# #     all_scores = []
# #     all_gt_labels = []

# #     for idx in range(len(test_gen)):
# #         batch_features, _ = test_gen[idx]
# #         anomaly_scores_batch = model(batch_features, training=False).numpy()
# #         all_scores.append(anomaly_scores_batch)

# #         batch_gt = []
# #         batch_clips = test_gen.clips[idx * batch_size:(idx + 1) * batch_size]
# #         for clip_info in batch_clips:
# #             video_name = os.path.basename(
# #                 os.path.dirname(clip_info['video_path']))
# #             start_frame = clip_info['start_frame']
# #             gt_mask = load_ground_truth_masks(
# #                 gt_mask_dir, video_name, start_frame, clip_length)
# #             batch_gt.append(gt_mask)
# #         all_gt_labels.append(np.array(batch_gt))

# #     all_scores = np.concatenate(all_scores, axis=0)
# #     all_gt_labels = np.concatenate(all_gt_labels, axis=0)

# #     scores_flat = all_scores.flatten()
# #     gt_flat = all_gt_labels.flatten()

# #     auc = roc_auc_score(gt_flat, scores_flat)
# #     print(f"Test AUC-ROC: {auc:.4f}")

# #     plot_scores_vs_gt(all_scores[0], all_gt_labels[0])


# # if __name__ == '__main__':
# #     main()


# import os
# import numpy as np
# import tensorflow as tf
# import matplotlib.pyplot as plt
# from sklearn.metrics import roc_auc_score
# from utils.dataset import UCSDPed2DataGenerator
# from models.hybrid_model import HybridAnomalyDetector
# from config import get_config
# from PIL import Image


# def load_ground_truth_masks(gt_dir, video_name, start_frame, clip_length):
#     masks = []
#     for i in range(start_frame, start_frame + clip_length):
#         mask_path = os.path.join(gt_dir, video_name, f'frame{i:06d}.png')
#         mask_img = Image.open(mask_path).convert('L')
#         mask_np = np.array(mask_img)
#         is_anomaly = 1 if np.any(mask_np > 0) else 0
#         masks.append(is_anomaly)
#     return np.array(masks, dtype=np.int32)


# def plot_scores_vs_gt(scores, gt, save_path=None):
#     plt.figure(figsize=(12, 4))
#     plt.plot(scores, label='Anomaly Scores')
#     plt.plot(gt, label='Ground Truth', alpha=0.7)
#     plt.xlabel('Frame')
#     plt.ylabel('Score / Label')
#     plt.title('Anomaly Scores vs Ground Truth')
#     plt.legend()
#     if save_path:
#         plt.savefig(save_path)
#     plt.show()


# def main():
#     config = get_config()

#     batch_size = config['test_batch_size']
#     clip_length = config['clip_length']
#     feature_dim = config['feature_dim']

#     gt_mask_dir = config['gt_mask_dir']

#     test_gen = UCSDPed2DataGenerator(
#         feature_dir=config['feature_dir'],
#         mode='test',
#         clip_length=clip_length,
#         stride=config['test_stride'],
#         batch_size=batch_size,
#         shuffle=False
#     )

#     model = HybridAnomalyDetector(config)

#     # Build model weights by dummy call (including SSL)
#     dummy_input = tf.random.normal(
#         [1, clip_length, feature_dim], dtype=tf.float32)
#     _ = model(dummy_input, training=False)

#     print("Model built. Loading weights now...")
#     model.load_weights(os.path.join(config['checkpoint_dir'], 'best_model.h5'))
#     print("Weights loaded successfully.")

#     all_scores = []
#     all_gt_labels = []

#     for idx in range(len(test_gen)):
#         batch_features, _ = test_gen[idx]
#         anomaly_scores_batch = model(batch_features, training=False).numpy()
#         all_scores.append(anomaly_scores_batch)

#         batch_gt = []
#         batch_clips = test_gen.clips[idx * batch_size:(idx + 1) * batch_size]
#         for clip_info in batch_clips:
#             video_name = os.path.basename(
#                 os.path.dirname(clip_info['video_path']))
#             start_frame = clip_info['start_frame']
#             gt_mask = load_ground_truth_masks(
#                 gt_mask_dir, video_name, start_frame, clip_length)
#             batch_gt.append(gt_mask)
#         all_gt_labels.append(np.array(batch_gt))

#     all_scores = np.concatenate(all_scores, axis=0)
#     all_gt_labels = np.concatenate(all_gt_labels, axis=0)

#     scores_flat = all_scores.flatten()
#     gt_flat = all_gt_labels.flatten()

#     auc = roc_auc_score(gt_flat, scores_flat)
#     print(f"Test AUC-ROC: {auc:.4f}")

#     plot_scores_vs_gt(all_scores[0], all_gt_labels[0])


# if __name__ == '__main__':
#     main()


import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from utils.dataset import UCSDPed2DataGenerator
from models.hybrid_model import HybridAnomalyDetector
from config import get_config
from PIL import Image


# def load_ground_truth_masks(gt_dir, video_name, start_frame, clip_length):
#     """
#     Load binary ground truth mask frames for a clip.
#     Args:
#         gt_dir: directory with ground truth masks
#         video_name: folder name for video frames
#         start_frame: starting frame index for clip
#         clip_length: number of frames per clip
#     Returns:
#         numpy array of 0/1 labels per frame
#     """
#     masks = []
#     for i in range(start_frame, start_frame + clip_length):
#         mask_path = os.path.join(gt_dir, video_name, f'frame{i:06d}.png')
#         mask_img = Image.open(mask_path).convert('L')
#         mask_np = np.array(mask_img)
#         is_anomaly = 1 if np.any(mask_np > 0) else 0
#         masks.append(is_anomaly)
#     return np.array(masks, dtype=np.int32)

# def load_ground_truth_masks(gt_dir, video_name, start_frame, clip_length):
#     """
#     Loads ground-truth anomaly labels from .npy file (UCSDPed2 format).
#     Each .npy file contains a binary array (0 = normal, 1 = anomaly) per frame.
#     """
#     npy_path = os.path.join(gt_dir, f"{video_name}.npy")
#     if not os.path.exists(npy_path):
#         print(f"⚠️ Missing GT file: {npy_path}")
#         return np.zeros(clip_length, dtype=np.int32)

#     gt_array = np.load(npy_path)  # shape: (num_frames,)
#     end_frame = start_frame + clip_length

#     # Handle cases where clip exceeds video length
#     if end_frame > len(gt_array):
#         pad_len = end_frame - len(gt_array)
#         gt_array = np.concatenate(
#             [gt_array, np.zeros(pad_len, dtype=np.int32)])

#     clip_labels = gt_array[start_frame:end_frame]
#     return clip_labels


# def plot_scores_vs_gt(scores, gt, save_path=None):
#     plt.figure(figsize=(12, 4))
#     plt.plot(scores, label='Anomaly Scores')
#     plt.plot(gt, label='Ground Truth', alpha=0.7)
#     plt.xlabel('Frame')
#     plt.ylabel('Score / Label')
#     plt.title('Anomaly Scores vs Ground Truth')
#     plt.legend()
#     if save_path:
#         plt.savefig(save_path)
#     plt.show()


# def main():
#     config = get_config()

#     batch_size = config['test_batch_size']
#     clip_length = config['clip_length']
#     feature_dim = config['feature_dim']
#     gt_mask_dir = config['gt_mask_dir']

#     # Initialize test data generator (no shuffle for evaluation)
#     test_gen = UCSDPed2DataGenerator(
#         feature_dir=config['feature_dir'],
#         mode='test',
#         clip_length=clip_length,
#         stride=config['test_stride'],
#         batch_size=batch_size,
#         shuffle=False
#     )

#     # Instantiate model
#     model = HybridAnomalyDetector(config)

#     # Critical step: build all model weights by dummy call (incl. SSL module)
#     # dummy_input = tf.random.normal(
#     #     [1, clip_length, feature_dim], dtype=tf.float32)
#     # _ = model(dummy_input, training=False)
#     # model.build((None, clip_length, feature_dim))  # <-- Added line
#     # print("Model built. Loading weights now...")
#     # model.load_weights(os.path.join(config['checkpoint_dir'], 'best_model.h5'))
#     # print("Weights loaded successfully.")
#     model = HybridAnomalyDetector(config)
#     # Build the model once by running a dummy forward pass
#     dummy_input = tf.random.normal(
#         [1, clip_length, feature_dim], dtype=tf.float32)
#     # use training=True to force all branches!
#     _ = model(dummy_input, training=True)
#     model.load_weights(os.path.join(config['checkpoint_dir'], 'best_model.h5'))
#     print("Model built automatically. Loading weights now...")
#     # model.load_weights(os.path.join(config['checkpoint_dir'], 'best_model.h5'))
#     all_scores = []
#     all_gt_labels = []

#     for idx in range(len(test_gen)):
#         batch_features, _ = test_gen[idx]

#         # Run inference to get anomaly scores per clip
#         anomaly_scores_batch = model(batch_features, training=False).numpy()
#         all_scores.append(anomaly_scores_batch)

#         # Load ground truth masks aligned with batch clips
#         batch_gt = []
#         batch_clips = test_gen.clips[idx * batch_size:(idx + 1) * batch_size]
#         for clip_info in batch_clips:
#             video_name = os.path.basename(
#                 os.path.dirname(clip_info['video_path']))
#             start_frame = clip_info['start_frame']
#             gt_mask = load_ground_truth_masks(
#                 gt_mask_dir, video_name, start_frame, clip_length)
#             batch_gt.append(gt_mask)
#         all_gt_labels.append(np.array(batch_gt))

#     # Concatenate all batches
#     all_scores = np.concatenate(all_scores, axis=0)
#     all_gt_labels = np.concatenate(all_gt_labels, axis=0)

#     # Flatten for metrics
#     scores_flat = all_scores.flatten()
#     gt_flat = all_gt_labels.flatten()

#     # Compute AUC-ROC metric
#     auc = roc_auc_score(gt_flat, scores_flat)
#     print(f"Test AUC-ROC: {auc:.4f}")

#     # Plot anomaly scores vs GT for first test clip
#     plot_scores_vs_gt(all_scores[0], all_gt_labels[0])


# if __name__ == '__main__':
#     main()

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from utils.dataset import UCSDPed2DataGenerator
from models.hybrid_model import HybridAnomalyDetector
from config import get_config


def load_ground_truth_masks(gt_dir, video_name, start_frame, clip_length):
    """
    Load UCSDPed2-style ground truth labels from .npy file.
    Each .npy file contains a 1D binary array of 0/1 per frame.
    """
    npy_path = os.path.join(gt_dir, f"{video_name}.npy")

    if not os.path.exists(npy_path):
        print(f"⚠️ Missing GT file: {npy_path}")
        return np.zeros(clip_length, dtype=np.int32)

    gt_array = np.load(npy_path)  # shape: (num_frames,)
    end_frame = start_frame + clip_length

    # pad if clip exceeds video length
    if end_frame > len(gt_array):
        pad_len = end_frame - len(gt_array)
        gt_array = np.concatenate(
            [gt_array, np.zeros(pad_len, dtype=np.int32)])

    return gt_array[start_frame:end_frame]


def plot_scores_vs_gt(scores, gt, save_path=None):
    plt.figure(figsize=(12, 4))
    plt.plot(scores, label="Anomaly Scores")
    plt.plot(gt, label="Ground Truth", alpha=0.7)
    plt.xlabel("Frame")
    plt.ylabel("Score / Label")
    plt.title("Anomaly Scores vs Ground Truth")
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    plt.show()


def main():
    print("\n🚀 Starting Evaluation...\n")
    config = get_config()

    batch_size = config["test_batch_size"]
    clip_length = config["clip_length"]
    feature_dim = config["feature_dim"]
    gt_mask_dir = config["gt_mask_dir"]

    # --- Data generator (no shuffle) ---
    test_gen = UCSDPed2DataGenerator(
        feature_dir=config["feature_dir"],
        mode="test",
        clip_length=clip_length,
        stride=config["test_stride"],
        batch_size=batch_size,
        shuffle=False,
    )

    # --- Initialize and build model ---
    model = HybridAnomalyDetector(config)

    # Optional: ensure all branches (SSL, anomaly head) built
    dummy_input = tf.random.normal([1, clip_length, 1, feature_dim])
    _ = model(dummy_input, training=True)

    print("Model built. Loading weights...")
    ckpt_path = os.path.join(config["checkpoint_dir"], "best_model.h5")
    model.load_weights(ckpt_path)
    print("✅ Weights loaded successfully.\n")

    all_scores = []
    all_gt_labels = []

    # UCSD Ped2 has 12 test videos
    video_list = [f"Test{str(i).zfill(3)}" for i in range(1, 13)]

    # --- Evaluation loop ---
    for idx in range(len(test_gen)):
        batch_features, _ = test_gen[idx]

        # Inference
        anomaly_scores_batch = model(batch_features, training=False).numpy()
        all_scores.append(anomaly_scores_batch)

        # Corresponding GT
        batch_gt = []
        batch_clips = test_gen.clips[idx * batch_size:(idx + 1) * batch_size]

        for clip_idx, clip_info in enumerate(batch_clips):
            video_name = video_list[min(idx, len(video_list) - 1)]
            start_frame = clip_info["start_frame"]
            gt_mask = load_ground_truth_masks(
                gt_mask_dir, video_name, start_frame, clip_length)
            batch_gt.append(gt_mask)

        all_gt_labels.append(np.array(batch_gt))

    # --- Aggregate results ---
    all_scores = np.concatenate(all_scores, axis=0)
    all_gt_labels = np.concatenate(all_gt_labels, axis=0)

    scores_flat = all_scores.flatten()
    gt_flat = all_gt_labels.flatten()

    auc = roc_auc_score(gt_flat, scores_flat)
    print(f"\n🎯 Test AUC-ROC: {auc:.4f}\n")

    # Plot example
    plot_scores_vs_gt(all_scores[0], all_gt_labels[0])
    print("✅ Evaluation complete.\n")


if __name__ == "__main__":
    main()
