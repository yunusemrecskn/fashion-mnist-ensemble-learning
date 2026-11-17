"""Train every model of the experiment and save its test-set predictions.

Design (defaults from experiment_config.py):
  5 repeats x 2 ensemble settings x 3 members = 30 SmallCNNs
  + 5 wide single models (same parameter budget as a 3-model ensemble) = 35 models

  seed        all members train on the same 54,000 images and differ only in their
              random seed (weight initialisation, mini-batch order, dropout masks)
  bootstrap   member m uses the SAME seed as seed-member m, but trains on its own
              bootstrap sample -> adds data diversity on top of seed diversity
  wide_single one SmallCNN with a 3x wider dense layer per repeat (baseline)

For every model the 10,000 x 10 test probabilities are saved, so analyze.py never
needs to retrain. Finished models are skipped, so an interrupted run can be resumed.

Examples
  python run_experiments.py
  python run_experiments.py --number-of-repeats 1 --number-of-epochs 2      # quick smoke test
  python run_experiments.py --results-directory results_check --skip-wide-baseline
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import experiment_config as config
from data import draw_bootstrap_sample_indices, load_fashion_mnist
from model import count_multiply_accumulate_operations, count_trainable_parameters
from train import classification_accuracy, predict_class_probabilities, train_single_model


def parse_command_line():
    parser = argparse.ArgumentParser(description="Train all ensemble members and save their test predictions.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--number-of-repeats", type=int, default=config.NUMBER_OF_REPEATS,
                        help="independent repetitions of the whole experiment")
    parser.add_argument("--members-per-ensemble", type=int, default=config.MEMBERS_PER_ENSEMBLE,
                        help="number of CNNs averaged in one ensemble")
    parser.add_argument("--number-of-epochs", type=int, default=config.NUMBER_OF_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--wide-model-hidden-units", type=int, default=config.WIDE_MODEL_DENSE_HIDDEN_UNITS,
                        help="dense width of the same-budget single-model baseline")
    parser.add_argument("--skip-wide-baseline", action="store_true", help="do not train the wide single models")
    parser.add_argument("--results-directory", type=Path, default=config.RESULTS_DIRECTORY)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def train_and_save(run, training_images, training_labels, dataset, arguments, output_directory,
                   dense_hidden_units, extra_information):
    """Train one model, then save its test probabilities, weights and log."""
    model, training_log = train_single_model(
        training_images, training_labels, dataset["validation_images"], dataset["validation_labels"],
        random_seed=extra_information["random_seed"], number_of_epochs=arguments.number_of_epochs,
        batch_size=arguments.batch_size, learning_rate=arguments.learning_rate,
        dense_hidden_units=dense_hidden_units)
    test_probabilities = predict_class_probabilities(model, dataset["test_images"]).cpu().numpy().astype(np.float32)
    run_log = {**extra_information, **training_log,
               "number_of_epochs": arguments.number_of_epochs, "batch_size": arguments.batch_size,
               "learning_rate": arguments.learning_rate, "dense_hidden_units": dense_hidden_units,
               "test_accuracy": classification_accuracy(model, dataset["test_images"], dataset["test_labels"]),
               "trainable_parameters": count_trainable_parameters(model),
               "multiply_accumulate_operations_per_image": count_multiply_accumulate_operations(model)}
    np.save(output_directory / "test_probabilities" / f"{run}.npy", test_probabilities)
    torch.save(model.state_dict(), output_directory / "model_weights" / f"{run}.pt")
    (output_directory / "run_logs" / f"{run}.json").write_text(json.dumps(run_log, indent=1))
    print(f"   -> best validation accuracy {run_log['best_validation_accuracy']:.4f} "
          f"(epoch {run_log['best_epoch']})   test accuracy {run_log['test_accuracy']:.4f}   "
          f"time {run_log['training_time_seconds']:.1f} s", flush=True)


def main():
    arguments = parse_command_line()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if arguments.device == "auto" else arguments.device
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    dataset = load_fashion_mnist(device)
    print(f"training images {len(dataset['training_images'])}   validation images "
          f"{len(dataset['validation_images'])}   test images {len(dataset['test_images'])}")

    output_directory = arguments.results_directory
    for subfolder in ("test_probabilities", "model_weights", "run_logs"):
        (output_directory / subfolder).mkdir(parents=True, exist_ok=True)
    np.save(output_directory / "test_labels.npy", dataset["test_labels"].cpu().numpy())

    planned_runs = []
    for repeat_index in range(arguments.number_of_repeats):
        for setting in config.ENSEMBLE_SETTINGS:
            for member_index in range(arguments.members_per_ensemble):
                planned_runs.append((setting, repeat_index, member_index))
        if not arguments.skip_wide_baseline:
            planned_runs.append((config.WIDE_BASELINE_SETTING, repeat_index, 0))

    number_of_training_images = len(dataset["training_images"])
    for position, (setting, repeat_index, member_index) in enumerate(planned_runs, start=1):
        run = config.run_name(setting, repeat_index, member_index)
        progress = f"[{position}/{len(planned_runs)}] {run}"
        if (output_directory / "run_logs" / f"{run}.json").exists():
            print(f"{progress}: already done, skipped")
            continue
        print(progress, flush=True)

        information = {"setting": setting, "repeat_index": repeat_index, "member_index": member_index,
                       "random_seed": config.model_random_seed(repeat_index, member_index), "device": device}
        training_images, training_labels = dataset["training_images"], dataset["training_labels"]
        dense_hidden_units = config.DENSE_HIDDEN_UNITS
        if setting == "bootstrap":
            bootstrap_seed = config.bootstrap_sample_seed(repeat_index, member_index)
            sample_indices = draw_bootstrap_sample_indices(number_of_training_images, bootstrap_seed)
            information["bootstrap_seed"] = bootstrap_seed
            information["unique_image_fraction"] = len(np.unique(sample_indices)) / len(sample_indices)
            sample_indices = torch.from_numpy(sample_indices).to(device)
            training_images, training_labels = training_images[sample_indices], training_labels[sample_indices]
        elif setting == config.WIDE_BASELINE_SETTING:
            dense_hidden_units = arguments.wide_model_hidden_units

        train_and_save(run, training_images, training_labels, dataset, arguments, output_directory,
                       dense_hidden_units, information)
    print("all runs finished")


if __name__ == "__main__":
    main()
