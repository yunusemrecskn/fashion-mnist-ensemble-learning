"""All settings of the experiment in one place.

Every number used by the project is defined here with a descriptive name, so the
whole experimental setup can be read (and presented) from this single file.
The command-line options of run_experiments.py use these values as defaults.
"""
from pathlib import Path

# --------------------------------------------------------------------------- folders
PROJECT_DIRECTORY = Path(__file__).resolve().parent
DATASET_DIRECTORY = PROJECT_DIRECTORY / "data"            # Fashion-MNIST is downloaded here
RESULTS_DIRECTORY = PROJECT_DIRECTORY / "results"         # predictions, logs, tables, summary
FIGURES_DIRECTORY = PROJECT_DIRECTORY / "figures"         # all plots used in report and slides

# --------------------------------------------------------------------------- dataset
NUMBER_OF_CLASSES = 10
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
NUMBER_OF_VALIDATION_IMAGES = 6_000      # 10% of the 60,000 official training images
TRAIN_VALIDATION_SPLIT_SEED = 0          # the same split is used in every run
PIXEL_MEAN = 0.2860                      # mean pixel value of the Fashion-MNIST training set
PIXEL_STANDARD_DEVIATION = 0.3530        # standard deviation of the training pixels

# --------------------------------------------------------------------------- model (SmallCNN)
FIRST_CONVOLUTION_FILTERS = 32
SECOND_CONVOLUTION_FILTERS = 64
CONVOLUTION_KERNEL_SIZE = 3              # 3 x 3 filters, padding 1 keeps the image size
DENSE_HIDDEN_UNITS = 128                 # width of the fully connected hidden layer
DROPOUT_PROBABILITY = 0.5                # fraction of hidden units switched off in training

# Baseline with the same parameter budget as a 3-model ensemble:
# one SmallCNN whose dense layer is three times wider (about 2.9x the parameters).
WIDE_MODEL_DENSE_HIDDEN_UNITS = 384

# --------------------------------------------------------------------------- training
NUMBER_OF_EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001                    # Adam optimiser
PREDICTION_BATCH_SIZE = 1_000            # batch size when computing test probabilities

# --------------------------------------------------------------------------- experiment design
NUMBER_OF_REPEATS = 5                    # independent repetitions of the whole experiment
MEMBERS_PER_ENSEMBLE = 3                 # models averaged in one ensemble
ENSEMBLE_SETTINGS = ["seed", "bootstrap"]
WIDE_BASELINE_SETTING = "wide_single"    # one wide model per repeat (same-budget baseline)


def model_random_seed(repeat_index, member_index):
    """Seed for weight initialisation, mini-batch shuffling and dropout.

    Seed member m and bootstrap member m of the same repeat share this seed,
    so the only difference between the two settings is the training data.
    """
    return 100 * repeat_index + member_index + 1


def bootstrap_sample_seed(repeat_index, member_index):
    """Seed of the random generator that draws the bootstrap sample."""
    return 10_000 + 100 * repeat_index + member_index


def run_name(setting, repeat_index, member_index):
    """File name used for one trained model, e.g. 'bootstrap_r2_m1'."""
    return f"{setting}_r{repeat_index}_m{member_index}"


# --------------------------------------------------------------------------- analysis
CALIBRATION_BINS = 15                    # bins for the expected calibration error (ECE)
TIMING_REPETITIONS_LARGE_BATCH = 20      # repetitions of the batch-1000 timing
TIMING_REPETITIONS_SINGLE_IMAGE = 7      # repetitions of the one-image-at-a-time timing
