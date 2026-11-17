"""Independent checks of every saved result (written separately from analyze.py).

  1. completeness   all planned runs exist, probability files are valid
  2. labels         saved test labels equal the official Fashion-MNIST test labels
  3. recomputation  accuracies, disagreement and the correlation are recomputed here from
                    the raw probabilities and compared with run logs, tables and summary.json
  4. bootstrap      bootstrap samples are regenerated from their seeds
  5. retraining     models are retrained from scratch with their saved seeds; their test
                    predictions must be identical to the saved ones (reproducibility)
  6. (optional)     comparison with the predictions of an earlier run folder

Examples
  python verify.py                                   # checks 1-5, retrains 2 models (~1.5 min on GPU)
  python verify.py --skip-retraining                 # checks 1-4 only (seconds)
  python verify.py --compare-with-directory OLD_RESULTS_FOLDER
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import experiment_config as config
from data import draw_bootstrap_sample_indices, load_fashion_mnist
from train import predict_class_probabilities, train_single_model

failed_checks = []


def check(condition, description):
    print(("  PASS  " if condition else "  FAIL  ") + description)
    if not condition:
        failed_checks.append(description)


def main():
    parser = argparse.ArgumentParser(description="Independent consistency and reproducibility checks.")
    parser.add_argument("--skip-retraining", action="store_true", help="do not retrain models (fast)")
    parser.add_argument("--compare-with-directory", type=Path, default=None,
                        help="earlier results folder whose test probabilities must be identical")
    arguments = parser.parse_args()

    results_directory = config.RESULTS_DIRECTORY
    summary = json.loads((results_directory / "summary.json").read_text())
    repeats = summary["repeats"]
    members = config.MEMBERS_PER_ENSEMBLE
    test_labels = np.load(results_directory / "test_labels.npy")

    print("1) completeness and validity")
    ensemble_runs = [config.run_name(s, r, m) for r in repeats for s in config.ENSEMBLE_SETTINGS for m in range(members)]
    wide_runs = [config.run_name(config.WIDE_BASELINE_SETTING, r, 0) for r in repeats
                 if (results_directory / "run_logs" / f"{config.run_name(config.WIDE_BASELINE_SETTING, r, 0)}.json").exists()]
    check(len(ensemble_runs) == config.NUMBER_OF_REPEATS * len(config.ENSEMBLE_SETTINGS) * members,
          f"{len(ensemble_runs)} ensemble members found (5 repeats x 2 settings x 3 members = 30)")
    check(len(wide_runs) == config.NUMBER_OF_REPEATS, f"{len(wide_runs)} wide single models found (expected 5)")
    all_runs = ensemble_runs + wide_runs
    logs = {run: json.loads((results_directory / "run_logs" / f"{run}.json").read_text()) for run in all_runs}
    probabilities = {run: np.load(results_directory / "test_probabilities" / f"{run}.npy") for run in all_runs}
    check(all(p.shape == (10_000, 10) for p in probabilities.values()), "every probability file has shape 10,000 x 10")
    check(all(np.allclose(p.sum(1), 1, atol=1e-4) for p in probabilities.values()), "every probability row sums to 1")

    print("2) test labels")
    dataset = load_fashion_mnist("cuda" if torch.cuda.is_available() else "cpu")
    check(np.array_equal(test_labels, dataset["test_labels"].cpu().numpy()), "saved labels equal the official test labels")

    print("3) recomputation from raw probabilities")
    check(all(abs((probabilities[r].argmax(1) == test_labels).mean() - logs[r]["test_accuracy"]) < 1e-6 for r in all_runs),
          f"test accuracy of all {len(all_runs)} models matches their run logs")
    table = {(row["setting"], int(row["repeat"]) - 1): row
             for row in csv.DictReader(open(results_directory / "tables" / "per_repeat_results.csv"))}
    ensemble_accuracy = {s: [] for s in config.ENSEMBLE_SETTINGS}
    single_accuracy = {s: [] for s in config.ENSEMBLE_SETTINGS}
    disagreement = {s: [] for s in config.ENSEMBLE_SETTINGS}
    table_matches = True
    for setting in config.ENSEMBLE_SETTINGS:
        for r in repeats:
            member_probabilities = [probabilities[config.run_name(setting, r, m)] for m in range(members)]
            predictions = [p.argmax(1) for p in member_probabilities]
            averaged = sum(member_probabilities) / members
            ensemble_accuracy[setting].append(float((averaged.argmax(1) == test_labels).mean()))
            single_accuracy[setting].append(float(np.mean([(p == test_labels).mean() for p in predictions])))
            disagreement[setting].append(float(np.mean([(predictions[i] != predictions[j]).mean()
                                                        for i in range(members) for j in range(i + 1, members)])))
            row = table[(setting, r)]
            table_matches &= (abs(float(row["ensemble_accuracy"]) - ensemble_accuracy[setting][-1]) < 6e-5
                              and abs(float(row["single_model_accuracy"]) - single_accuracy[setting][-1]) < 6e-5
                              and abs(float(row["pairwise_disagreement"]) - disagreement[setting][-1]) < 6e-5)
    check(table_matches, "ensemble, single-model and disagreement values match tables/per_repeat_results.csv")
    for setting in config.ENSEMBLE_SETTINGS:
        saved = summary["settings"][setting]
        check(abs(np.mean(ensemble_accuracy[setting]) - saved["ensemble_accuracy"][0]) < 1e-9
              and abs(np.std(ensemble_accuracy[setting], ddof=1) - saved["ensemble_accuracy"][1]) < 1e-9,
              f"{setting}: ensemble accuracy {np.mean(ensemble_accuracy[setting]) * 100:.2f} ± "
              f"{np.std(ensemble_accuracy[setting], ddof=1) * 100:.2f} % matches summary.json")
        check(abs(np.mean(single_accuracy[setting]) - saved["single_model_accuracy"][0]) < 1e-9,
              f"{setting}: single-model accuracy {np.mean(single_accuracy[setting]) * 100:.2f} % matches summary.json")
        check(abs(np.mean(disagreement[setting]) - saved["pairwise_disagreement"][0]) < 1e-9,
              f"{setting}: disagreement {np.mean(disagreement[setting]) * 100:.2f} % matches summary.json")
    gains = np.concatenate([np.array(ensemble_accuracy[s]) - np.array(single_accuracy[s]) for s in config.ENSEMBLE_SETTINGS])
    correlation = np.corrcoef(np.concatenate([disagreement[s] for s in config.ENSEMBLE_SETTINGS]), gains)[0, 1]
    check(abs(correlation - summary["disagreement_gain_pearson"]["r"]) < 1e-9,
          f"disagreement-gain correlation r = {correlation:.3f} matches summary.json")
    if wide_runs:
        wide_mean = np.mean([(probabilities[r].argmax(1) == test_labels).mean() for r in wide_runs])
        check(abs(wide_mean - summary["wide_single_model"]["test_accuracy"][0]) < 1e-6,
              f"wide single model accuracy {wide_mean * 100:.2f} % matches summary.json")

    print("4) bootstrap samples")
    number_of_training_images = len(dataset["training_images"])
    check(all(abs(len(np.unique(draw_bootstrap_sample_indices(number_of_training_images, config.bootstrap_sample_seed(r, m))))
                  / number_of_training_images - logs[config.run_name("bootstrap", r, m)]["unique_image_fraction"]) < 1e-12
              for r in repeats for m in range(members)),
          "regenerated bootstrap samples reproduce the logged unique-image fractions (15/15)")
    unique_fraction = summary["bootstrap_unique_image_fraction"][0]
    check(abs(unique_fraction - (1 - np.exp(-1))) < 0.005,
          f"mean unique-image fraction {unique_fraction * 100:.2f} % is close to the theoretical 1 - 1/e = 63.21 %")

    if not arguments.skip_retraining:
        print("5) reproducibility: retraining from scratch with the saved seeds")
        for setting in config.ENSEMBLE_SETTINGS:
            run = config.run_name(setting, repeats[0], 0)
            training_images, training_labels = dataset["training_images"], dataset["training_labels"]
            if setting == "bootstrap":
                indices = torch.from_numpy(draw_bootstrap_sample_indices(
                    number_of_training_images, config.bootstrap_sample_seed(repeats[0], 0))).to(training_images.device)
                training_images, training_labels = training_images[indices], training_labels[indices]
            model, _ = train_single_model(training_images, training_labels, dataset["validation_images"],
                                          dataset["validation_labels"], random_seed=logs[run]["random_seed"],
                                          number_of_epochs=logs[run]["number_of_epochs"], print_progress=False)
            new_probabilities = predict_class_probabilities(model, dataset["test_images"]).cpu().numpy()
            largest_difference = float(np.abs(new_probabilities - probabilities[run]).max())
            check(largest_difference < 1e-5 and bool((new_probabilities.argmax(1) == probabilities[run].argmax(1)).all()),
                  f"{run}: retrained model gives identical predictions (largest probability difference {largest_difference:.1e})")

    if arguments.compare_with_directory:
        print("6) comparison with an earlier run folder")
        old_directory = arguments.compare_with_directory
        identical, compared = 0, 0
        for run in ensemble_runs:
            for old_file in (old_directory / "test_probabilities" / f"{run}.npy", old_directory / "probs" / f"{run}.npy"):
                if old_file.exists():
                    compared += 1
                    identical += int(np.array_equal(np.load(old_file), probabilities[run]))
                    break
        check(compared == len(ensemble_runs) and identical == compared,
              f"{identical}/{compared} models have bit-identical test probabilities in {old_directory}")

    print()
    if failed_checks:
        print(f"{len(failed_checks)} CHECK(S) FAILED")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
