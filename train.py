"""Training and prediction for a single model.

Every ensemble member gets exactly the same training budget:
Adam optimiser, learning rate 0.001, batch size 128, 15 epochs, cross-entropy loss.
After every epoch the validation accuracy is measured and the weights of the best
epoch are kept ("early-stopping checkpoint"); the test set is never used for this.
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiment_config import BATCH_SIZE, DENSE_HIDDEN_UNITS, LEARNING_RATE, NUMBER_OF_EPOCHS, PREDICTION_BATCH_SIZE
from model import SmallCNN


def make_everything_reproducible(random_seed):
    """Seed every random number generator and force deterministic GPU kernels."""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)               # weight initialisation and dropout masks
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True    # identical results on every run
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict_class_probabilities(model, images, prediction_batch_size=PREDICTION_BATCH_SIZE):
    """Softmax probabilities for all images (N x 10). Dropout is off in eval mode."""
    model.eval()
    probability_batches = []
    for start in range(0, len(images), prediction_batch_size):
        logits = model(images[start:start + prediction_batch_size])
        probability_batches.append(F.softmax(logits, dim=1))
    return torch.cat(probability_batches)


def classification_accuracy(model, images, labels):
    predicted_classes = predict_class_probabilities(model, images).argmax(dim=1)
    return (predicted_classes == labels).float().mean().item()


def train_single_model(training_images, training_labels, validation_images, validation_labels,
                       random_seed, number_of_epochs=NUMBER_OF_EPOCHS, batch_size=BATCH_SIZE,
                       learning_rate=LEARNING_RATE, dense_hidden_units=DENSE_HIDDEN_UNITS,
                       print_progress=True):
    """Train one SmallCNN and return (model with best-validation weights, training log).

    random_seed controls the weight initialisation, the order of the mini-batches and
    the dropout masks. The training images may be a bootstrap sample.
    """
    make_everything_reproducible(random_seed)
    device = training_images.device
    model = SmallCNN(dense_hidden_units=dense_hidden_units).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffling_generator = torch.Generator(device="cpu").manual_seed(random_seed)

    best_validation_accuracy, best_weights, best_epoch = -1.0, None, 0
    epoch_history = []
    number_of_training_images = len(training_images)
    start_time = time.perf_counter()

    for epoch in range(1, number_of_epochs + 1):
        model.train()                                                    # dropout on
        shuffled_order = torch.randperm(number_of_training_images, generator=shuffling_generator).to(device)
        summed_loss, correct_predictions = 0.0, 0
        for batch_start in range(0, number_of_training_images, batch_size):
            batch_indices = shuffled_order[batch_start:batch_start + batch_size]
            image_batch, label_batch = training_images[batch_indices], training_labels[batch_indices]
            logits = model(image_batch)                                  # forward pass
            loss = F.cross_entropy(logits, label_batch)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()                                              # back-propagation
            optimiser.step()                                             # Adam update
            summed_loss += loss.item() * len(batch_indices)
            correct_predictions += (logits.argmax(dim=1) == label_batch).sum().item()

        validation_accuracy = classification_accuracy(model, validation_images, validation_labels)
        epoch_history.append({"epoch": epoch,
                              "training_loss": summed_loss / number_of_training_images,
                              "training_accuracy": correct_predictions / number_of_training_images,
                              "validation_accuracy": validation_accuracy})
        if validation_accuracy > best_validation_accuracy:              # keep the best epoch
            best_validation_accuracy, best_epoch = validation_accuracy, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if print_progress:
            print(f"  epoch {epoch:2d}  loss {summed_loss / number_of_training_images:.4f}  "
                  f"train acc {correct_predictions / number_of_training_images:.4f}  "
                  f"val acc {validation_accuracy:.4f}", flush=True)

    training_time_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_weights)
    return model, {"best_validation_accuracy": best_validation_accuracy,
                   "best_epoch": best_epoch,
                   "training_time_seconds": training_time_seconds,
                   "epoch_history": epoch_history}
