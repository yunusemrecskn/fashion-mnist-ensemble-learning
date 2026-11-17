"""Fashion-MNIST loading, the fixed train/validation split and bootstrap sampling.

The dataset is small (70,000 images of 28 x 28 pixels), so all images are kept as
tensors in memory (on the GPU when available). This is faster than a DataLoader
and makes every run exactly reproducible.
"""
import numpy as np
from torchvision import datasets

from experiment_config import (DATASET_DIRECTORY, NUMBER_OF_VALIDATION_IMAGES, PIXEL_MEAN,
                               PIXEL_STANDARD_DEVIATION, TRAIN_VALIDATION_SPLIT_SEED)


def convert_to_normalised_tensors(torchvision_dataset):
    """uint8 images (N x 28 x 28) -> normalised float images (N x 1 x 28 x 28) and labels."""
    images = torchvision_dataset.data.float().div(255.0)                 # pixels in [0, 1]
    images = images.sub(PIXEL_MEAN).div(PIXEL_STANDARD_DEVIATION)       # zero mean, unit std
    images = images.unsqueeze(1)                                        # add the channel axis
    labels = torchvision_dataset.targets.long()
    return images, labels


def load_fashion_mnist(device="cpu"):
    """Download (first time only) and return the three data splits on `device`.

    Returns a dictionary with
      training_images / training_labels       54,000 images used for training
      validation_images / validation_labels    6,000 images used to pick the best epoch
      test_images / test_labels               10,000 official test images (final evaluation)
    """
    official_training_set = datasets.FashionMNIST(DATASET_DIRECTORY, train=True, download=True)
    official_test_set = datasets.FashionMNIST(DATASET_DIRECTORY, train=False, download=True)
    all_training_images, all_training_labels = convert_to_normalised_tensors(official_training_set)
    test_images, test_labels = convert_to_normalised_tensors(official_test_set)

    # Fixed random split: the first 6,000 indices of a seeded permutation form the validation set.
    shuffled_indices = np.random.default_rng(TRAIN_VALIDATION_SPLIT_SEED).permutation(len(all_training_images))
    validation_indices = shuffled_indices[:NUMBER_OF_VALIDATION_IMAGES]
    training_indices = shuffled_indices[NUMBER_OF_VALIDATION_IMAGES:]

    return {
        "training_images": all_training_images[training_indices].to(device),
        "training_labels": all_training_labels[training_indices].to(device),
        "validation_images": all_training_images[validation_indices].to(device),
        "validation_labels": all_training_labels[validation_indices].to(device),
        "test_images": test_images.to(device),
        "test_labels": test_labels.to(device),
    }


def draw_bootstrap_sample_indices(number_of_training_images, bootstrap_seed):
    """Draw `number_of_training_images` indices WITH replacement (a bootstrap sample).

    Some images are drawn several times and others not at all; on average
    1 - 1/e = 63.2% of the original images appear in the sample.
    """
    random_generator = np.random.default_rng(bootstrap_seed)
    return random_generator.integers(0, number_of_training_images, size=number_of_training_images)
