import numpy as np
import tensorflow as tf
from utils.dataset import create_datasets
from config import get_config


def inspect_data(generator):
    print("Inspecting dataset samples...\n")

    for i, (batch_features, batch_labels) in enumerate(generator):
        print(f"Batch {i+1}")

        print(f" - Features shape: {batch_features.shape}")
        print(f" - Features dtype: {batch_features.dtype}")

        # Check for NaN or Inf
        has_nan = np.isnan(batch_features).any()
        has_inf = np.isinf(batch_features).any()
        print(f" - Contains NaN? {has_nan}")
        print(f" - Contains Inf? {has_inf}")

        # Check label info
        unique_labels = np.unique(batch_labels)
        print(f" - Unique labels: {unique_labels}")

        # Print min and max values
        print(f" - Feature min value: {batch_features.min()}")
        print(f" - Feature max value: {batch_features.max()}")
        print(f" - Feature mean value: {batch_features.mean()}")

        # Check batch size consistency
        batch_size = batch_features.shape[0]
        seq_len = batch_features.shape[1]
        print(f" - Batch size: {batch_size}")
        print(f" - Sequence length: {seq_len}")

        # Print a small snippet of feature values
        print(" - Sample feature snippet (first sequence, first 5 features):")
        print(batch_features[0, 0, :5])

        # Just inspect first batch
        break


def main():
    config = get_config()

    train_gen, _ = create_datasets(config)

    inspect_data(train_gen)


if __name__ == '__main__':
    main()
