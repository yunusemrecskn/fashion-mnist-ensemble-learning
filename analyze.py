"""Analysis of the saved test probabilities: metrics, statistics, tables and figures.

Reads   results/test_probabilities/*.npy and results/run_logs/*.json (from run_experiments.py)
Writes  results/summary.json      every number used in the report and the slides
        results/summary.md        the same numbers as a readable table
        results/tables/*.csv      per-repeat and per-class tables
        figures/*.png             all figures

Examples
  python analyze.py                               # full analysis incl. inference-time measurement (~1 min)
  python analyze.py --skip-timing-measurement     # reuse the previous timing, only recompute metrics/figures
"""
import argparse
import itertools
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from torchvision import datasets

import experiment_config as config
from data import load_fashion_mnist
from model import SmallCNN

SEED, BOOTSTRAP, WIDE = "seed", "bootstrap", config.WIDE_BASELINE_SETTING
SETTING_LABEL = {SEED: "Seed ensemble", BOOTSTRAP: "Bootstrap ensemble", WIDE: "Wide single model"}
COLOUR = {SEED: "#0F7C80", BOOTSTRAP: "#E4572E", "single": "#8A94A6", "best": "#C3C9D4",
          WIDE: "#6C5B9E", "ink": "#1B2A41"}
SHORT_CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                     "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


# =========================================================================== metric functions
def accuracy(probabilities, labels):
    return float((probabilities.argmax(1) == labels).mean())


def negative_log_likelihood(probabilities, labels):
    """Average -log p(true class); lower is better."""
    true_class_probability = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(true_class_probability, 1e-12, None)).mean())


def expected_calibration_error(probabilities, labels, number_of_bins=config.CALIBRATION_BINS):
    """Average |accuracy - confidence| over confidence bins, weighted by bin size."""
    confidence = probabilities.max(1)
    is_correct = probabilities.argmax(1) == labels
    bin_edges = np.linspace(0, 1, number_of_bins + 1)
    error = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if in_bin.any():
            error += in_bin.mean() * abs(is_correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def per_class_accuracy(probabilities, labels):
    predictions = probabilities.argmax(1)
    return np.array([(predictions[labels == c] == c).mean() for c in range(config.NUMBER_OF_CLASSES)])


def confusion_matrix(probabilities, labels):
    matrix = np.zeros((config.NUMBER_OF_CLASSES, config.NUMBER_OF_CLASSES), dtype=np.int64)
    np.add.at(matrix, (labels, probabilities.argmax(1)), 1)
    return matrix


def mean_and_standard_deviation(values):
    values = list(values)
    return [float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0]


def formatted(values, scale=100, digits=2):
    mean, standard_deviation = mean_and_standard_deviation(values)
    return f"{mean * scale:.{digits}f} ± {standard_deviation * scale:.{digits}f}"


# =========================================================================== loading
def load_all_runs():
    test_labels = np.load(config.RESULTS_DIRECTORY / "test_labels.npy")
    runs = {}
    for log_file in sorted((config.RESULTS_DIRECTORY / "run_logs").glob("*.json")):
        run_log = json.loads(log_file.read_text())
        run_log["test_probabilities"] = np.load(config.RESULTS_DIRECTORY / "test_probabilities" / f"{log_file.stem}.npy")
        runs[log_file.stem] = run_log
    complete_repeats = [r for r in sorted({log["repeat_index"] for log in runs.values()})
                        if all(config.run_name(s, r, m) in runs
                               for s in config.ENSEMBLE_SETTINGS for m in range(config.MEMBERS_PER_ENSEMBLE))]
    return test_labels, runs, complete_repeats


def analyse_one_ensemble(member_probabilities, labels):
    """All metrics of one ensemble (a list of member probability arrays)."""
    member_predictions = [p.argmax(1) for p in member_probabilities]
    member_is_wrong = [prediction != labels for prediction in member_predictions]
    ensemble_probabilities = np.mean(member_probabilities, axis=0)       # softmax averaging
    member_accuracies = [accuracy(p, labels) for p in member_probabilities]
    member_pairs = list(itertools.combinations(range(len(member_probabilities)), 2))
    disagreement = [float((member_predictions[i] != member_predictions[j]).mean()) for i, j in member_pairs]
    jaccard = [float((member_is_wrong[i] & member_is_wrong[j]).sum() / max((member_is_wrong[i] | member_is_wrong[j]).sum(), 1))
               for i, j in member_pairs]
    number_of_wrong_members = np.sum(member_is_wrong, axis=0)
    size_curve = [float(np.mean([accuracy(np.mean([member_probabilities[i] for i in subset], axis=0), labels)
                                 for subset in itertools.combinations(range(len(member_probabilities)), size)]))
                  for size in range(1, len(member_probabilities) + 1)]
    ensemble_accuracy = accuracy(ensemble_probabilities, labels)
    return {
        "member_accuracies": member_accuracies,
        "single_model_accuracy": float(np.mean(member_accuracies)),
        "best_member_accuracy": float(np.max(member_accuracies)),
        "ensemble_accuracy": ensemble_accuracy,
        "gain_over_mean_member": ensemble_accuracy - float(np.mean(member_accuracies)),
        "gain_over_best_member": ensemble_accuracy - float(np.max(member_accuracies)),
        "pairwise_disagreement": float(np.mean(disagreement)),
        "error_jaccard_overlap": float(np.mean(jaccard)),
        "all_members_wrong": float((number_of_wrong_members == len(member_probabilities)).mean()),
        "at_least_one_member_wrong": float((number_of_wrong_members > 0).mean()),
        "images_by_number_of_wrong_members": [int((number_of_wrong_members == k).sum())
                                              for k in range(len(member_probabilities) + 1)],
        "single_model_nll": float(np.mean([negative_log_likelihood(p, labels) for p in member_probabilities])),
        "ensemble_nll": negative_log_likelihood(ensemble_probabilities, labels),
        "single_model_ece": float(np.mean([expected_calibration_error(p, labels) for p in member_probabilities])),
        "ensemble_ece": expected_calibration_error(ensemble_probabilities, labels),
        "single_model_class_accuracy": np.mean([per_class_accuracy(p, labels) for p in member_probabilities], axis=0),
        "ensemble_class_accuracy": per_class_accuracy(ensemble_probabilities, labels),
        "single_model_confusion": sum(confusion_matrix(p, labels) for p in member_probabilities),
        "ensemble_confusion": confusion_matrix(ensemble_probabilities, labels),
        "accuracy_by_ensemble_size": size_curve,
        "number_of_wrong_members_per_image": number_of_wrong_members,
        "ensemble_predictions": ensemble_probabilities.argmax(1),
    }


# =========================================================================== timing
def measure_inference_time():
    """Time to classify the 10,000 test images: 1 small CNN, 3-model ensemble, 1 wide CNN."""
    timing = {}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        test_images = load_fashion_mnist(device)["test_images"]

        def load_model(run, dense_hidden_units):
            model = SmallCNN(dense_hidden_units=dense_hidden_units).to(device)
            model.load_state_dict(torch.load(config.RESULTS_DIRECTORY / "model_weights" / f"{run}.pt", map_location=device))
            return model.eval()

        ensemble_members = [load_model(config.run_name(SEED, 0, m), config.DENSE_HIDDEN_UNITS)
                            for m in range(config.MEMBERS_PER_ENSEMBLE)]
        configurations = {"single_small_model": ensemble_members[:1], "three_model_ensemble": ensemble_members}
        wide_run = config.run_name(WIDE, 0, 0)
        if (config.RESULTS_DIRECTORY / "model_weights" / f"{wide_run}.pt").exists():
            configurations["single_wide_model"] = [load_model(wide_run, config.WIDE_MODEL_DENSE_HIDDEN_UNITS)]

        def classify_test_set(models, batch_size):
            with torch.no_grad():
                for start in range(0, len(test_images), batch_size):
                    image_batch = test_images[start:start + batch_size]
                    probabilities = sum(torch.softmax(m(image_batch), 1) for m in models) / len(models)
            if device == "cuda":
                torch.cuda.synchronize()
            return probabilities

        device_timing = {}
        for batch_size, repetitions in ((1000, config.TIMING_REPETITIONS_LARGE_BATCH),
                                        (1, config.TIMING_REPETITIONS_SINGLE_IMAGE)):
            for models in configurations.values():
                classify_test_set(models, batch_size)                       # warm-up
            measured = {name: [] for name in configurations}
            for _ in range(repetitions):                                    # interleaved -> fair comparison
                for name, models in configurations.items():
                    start_time = time.perf_counter()
                    classify_test_set(models, batch_size)
                    measured[name].append(time.perf_counter() - start_time)
            for name in configurations:
                device_timing[f"{name}_batch{batch_size}_seconds"] = float(np.median(measured[name]))
        timing[device] = device_timing
    return timing


# =========================================================================== figures
def save_figure(figure, file_name):
    figure.tight_layout()
    figure.savefig(config.FIGURES_DIRECTORY / file_name, dpi=200)
    plt.close(figure)


def make_dataset_and_pipeline_figures():
    raw_test_set = datasets.FashionMNIST(config.DATASET_DIRECTORY, train=False, download=True)
    images, labels = raw_test_set.data.numpy(), raw_test_set.targets.numpy()
    figure, axes = plt.subplots(2, 10, figsize=(12, 2.9))
    for class_index in range(10):
        examples = np.where(labels == class_index)[0][:2]
        for row in range(2):
            axes[row, class_index].imshow(images[examples[row]], cmap="gray_r")
            axes[row, class_index].axis("off")
        axes[0, class_index].set_title(config.CLASS_NAMES[class_index], fontsize=9)
    save_figure(figure, "fig01_dataset_examples.png")

    figure, axis = plt.subplots(figsize=(12, 3.6))
    axis.set_xlim(0, 12); axis.set_ylim(0, 3.6); axis.axis("off")

    def box(x, y, width, height, text, colour, text_colour="white"):
        axis.add_patch(matplotlib.patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04,rounding_size=0.12",
                                                         facecolor=colour, edgecolor="none"))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9.5, color=text_colour)

    def arrow(x1, y1, x2, y2):
        axis.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2))

    box(0.1, 1.35, 1.7, 0.9, "Fashion-MNIST\n54k train · 6k val\n10k test", COLOUR["ink"])
    box(2.4, 2.35, 2.2, 0.9, "Seed setting\nsame data\n3 different seeds", COLOUR[SEED])
    box(2.4, 0.35, 2.2, 0.9, "Bootstrap setting\nsame seeds\n3 bootstrap samples", COLOUR[BOOTSTRAP])
    for row, colour in ((2.35, COLOUR[SEED]), (0.35, COLOUR[BOOTSTRAP])):
        for k in range(3):
            box(5.1 + k * 0.78, row + 0.1, 0.66, 0.7, f"CNN\n{k + 1}", colour)
        box(7.6, row, 1.6, 0.9, "average\nsoftmax\nprobabilities", "#E8ECF2", COLOUR["ink"])
        arrow(4.6, row + 0.45, 5.05, row + 0.45)
        arrow(7.45, row + 0.45, 7.6, row + 0.45)
        arrow(9.2, row + 0.45, 9.75, 1.8)
    arrow(1.8, 1.9, 2.4, 2.8)
    arrow(1.8, 1.7, 2.4, 0.8)
    box(9.75, 1.15, 2.15, 1.3, "Metrics\naccuracy · disagreement\nerror overlap · calibration\nper-class · time", "#E8ECF2",
        COLOUR["ink"])
    axis.text(6.0, 3.45, "x 5 repeats  (30 CNNs)  +  5 wide single models as same-budget baseline",
              ha="center", fontsize=10, color=COLOUR["ink"], style="italic")
    save_figure(figure, "fig02_experiment_pipeline.png")


def make_result_figures(results, runs, repeats, labels, summary):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#333",
                         "ytick.color": "#333"})

    # fig03 training curves
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    for setting in config.ENSEMBLE_SETTINGS:
        validation = np.array([[e["validation_accuracy"] for e in runs[config.run_name(setting, r, m)]["epoch_history"]]
                               for r in repeats for m in range(config.MEMBERS_PER_ENSEMBLE)]) * 100
        training = np.array([[e["training_accuracy"] for e in runs[config.run_name(setting, r, m)]["epoch_history"]]
                             for r in repeats for m in range(config.MEMBERS_PER_ENSEMBLE)]) * 100
        epochs = np.arange(1, validation.shape[1] + 1)
        axis.plot(epochs, validation.mean(0), color=COLOUR[setting], lw=2, label=f"{setting} members – validation")
        axis.plot(epochs, training.mean(0), "--", color=COLOUR[setting], lw=1.5, label=f"{setting} members – training")
    axis.set_xlabel("Epoch"); axis.set_ylabel("Accuracy (%)")
    axis.set_title("Training curves (mean of all members)")
    axis.legend(frameon=False, fontsize=8)
    save_figure(figure, "fig03_training_curves.png")

    # fig04 accuracy bars (+ wide baseline)
    figure, axis = plt.subplots(figsize=(7.4, 4.0))
    bar_width = 0.25
    kinds = [("single_model_accuracy", "Single model (mean)", COLOUR["single"]),
             ("best_member_accuracy", "Best member", COLOUR["best"]), ("ensemble_accuracy", "Ensemble", None)]
    for kind_index, (metric, label, colour) in enumerate(kinds):
        for setting_index, setting in enumerate(config.ENSEMBLE_SETTINGS):
            mean, std = mean_and_standard_deviation(results[setting][r][metric] for r in repeats)
            x = setting_index + (kind_index - 1) * bar_width
            axis.bar(x, mean * 100, bar_width, yerr=std * 100, capsize=3, color=colour or COLOUR[setting],
                     label=label if setting_index == 0 and kind_index < 2 else None, edgecolor="white")
            axis.text(x, mean * 100 + std * 100 + 0.03, f"{mean * 100:.2f}", ha="center", fontsize=8)
    if summary.get("wide_single_model"):
        mean, std = summary["wide_single_model"]["test_accuracy"]
        axis.bar(2, mean * 100, bar_width * 1.2, yerr=std * 100, capsize=3, color=COLOUR[WIDE], edgecolor="white")
        axis.text(2, mean * 100 + std * 100 + 0.03, f"{mean * 100:.2f}", ha="center", fontsize=8)
    legend_handles = [matplotlib.patches.Patch(color=COLOUR["single"], label="Single model (mean)"),
                      matplotlib.patches.Patch(color=COLOUR["best"], label="Best member"),
                      matplotlib.patches.Patch(color=COLOUR[SEED], label="Seed ensemble"),
                      matplotlib.patches.Patch(color=COLOUR[BOOTSTRAP], label="Bootstrap ensemble"),
                      matplotlib.patches.Patch(color=COLOUR[WIDE], label="Wide single model")]
    tick_labels = [SETTING_LABEL[s] for s in config.ENSEMBLE_SETTINGS] + (["Wide single model\n(same parameters)"]
                                                                          if summary.get("wide_single_model") else [])
    axis.set_xticks(range(len(tick_labels)), tick_labels)
    lowest = min(mean_and_standard_deviation(results[s][r]["single_model_accuracy"] for r in repeats)[0]
                 for s in config.ENSEMBLE_SETTINGS) * 100
    highest = max(mean_and_standard_deviation(results[s][r]["ensemble_accuracy"] for r in repeats)[0]
                  for s in config.ENSEMBLE_SETTINGS) * 100
    axis.set_ylim(lowest - 0.8, highest + 0.8)
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title(f"Test accuracy (mean ± std over {len(repeats)} repeats)")
    axis.legend(handles=legend_handles, frameon=False, fontsize=8, loc="upper left", ncol=2)
    axis.set_ylim(lowest - 0.8, highest + 1.1)
    save_figure(figure, "fig04_accuracy.png")

    # fig05 error overlap
    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    tallest = 0
    for setting_index, setting in enumerate(config.ENSEMBLE_SETTINGS):
        histogram = np.array([results[setting][r]["images_by_number_of_wrong_members"][1:] for r in repeats])
        x = np.arange(1, config.MEMBERS_PER_ENSEMBLE + 1) + (setting_index - 0.5) * 0.38
        axis.bar(x, histogram.mean(0), 0.38, yerr=histogram.std(0, ddof=1), capsize=3, color=COLOUR[setting],
                 label=SETTING_LABEL[setting])
        for xi, mean, std in zip(x, histogram.mean(0), histogram.std(0, ddof=1)):
            axis.text(xi, mean + std + 8, f"{mean:.0f}", ha="center", fontsize=8)
        tallest = max(tallest, histogram.max())
    axis.set_ylim(0, tallest * 1.25)
    axis.set_xticks(range(1, config.MEMBERS_PER_ENSEMBLE + 1), ["1 of 3 wrong", "2 of 3 wrong", "all 3 wrong"])
    axis.set_ylabel("Test images (of 10,000)")
    axis.set_title("Error overlap: how many members misclassify an image")
    axis.legend(frameon=False)
    save_figure(figure, "fig05_error_overlap.png")

    # fig06 disagreement vs gain
    figure, axis = plt.subplots(figsize=(6.0, 4.2))
    for setting in config.ENSEMBLE_SETTINGS:
        axis.scatter([results[setting][r]["pairwise_disagreement"] * 100 for r in repeats],
                     [results[setting][r]["gain_over_mean_member"] * 100 for r in repeats],
                     s=60, color=COLOUR[setting], label=SETTING_LABEL[setting], edgecolor="white", zorder=3)
    x_values = np.array([results[s][r]["pairwise_disagreement"] for s in config.ENSEMBLE_SETTINGS for r in repeats]) * 100
    y_values = np.array([results[s][r]["gain_over_mean_member"] for s in config.ENSEMBLE_SETTINGS for r in repeats]) * 100
    slope, intercept = np.polyfit(x_values, y_values, 1)
    line_x = np.linspace(x_values.min(), x_values.max(), 10)
    axis.plot(line_x, slope * line_x + intercept, "--", color="#555", lw=1)
    axis.set_xlabel("Mean pairwise disagreement (%)")
    axis.set_ylabel("Ensemble gain over mean member (pp)")
    axis.set_title(f"Diversity vs. ensemble gain (Pearson r = {summary['disagreement_gain_pearson']['r']:.2f})")
    axis.legend(frameon=False)
    save_figure(figure, "fig06_disagreement_vs_gain.png")

    # fig07 ensemble size
    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    for setting in config.ENSEMBLE_SETTINGS:
        curve = np.array([results[setting][r]["accuracy_by_ensemble_size"] for r in repeats]) * 100
        axis.errorbar(range(1, config.MEMBERS_PER_ENSEMBLE + 1), curve.mean(0), yerr=curve.std(0, ddof=1), marker="o",
                      capsize=3, color=COLOUR[setting], label=SETTING_LABEL[setting], lw=2)
    axis.set_xticks(range(1, config.MEMBERS_PER_ENSEMBLE + 1))
    axis.set_xlabel("Number of models averaged"); axis.set_ylabel("Test accuracy (%)")
    axis.set_title("Accuracy vs. ensemble size")
    axis.legend(frameon=False)
    save_figure(figure, "fig07_ensemble_size.png")

    # fig08 per-class gain
    figure, axis = plt.subplots(figsize=(8.6, 3.9))
    for setting_index, setting in enumerate(config.ENSEMBLE_SETTINGS):
        gains = np.array([results[setting][r]["ensemble_class_accuracy"] - results[setting][r]["single_model_class_accuracy"]
                          for r in repeats]) * 100
        axis.bar(np.arange(10) + (setting_index - 0.5) * 0.38, gains.mean(0), 0.38, yerr=gains.std(0, ddof=1),
                 capsize=2, color=COLOUR[setting], label=SETTING_LABEL[setting])
    axis.axhline(0, color="#333", lw=0.8)
    axis.set_xticks(range(10), SHORT_CLASS_NAMES, rotation=30)
    axis.set_ylabel("Accuracy gain (pp)")
    axis.set_title("Per-class gain of the ensemble over its mean member")
    axis.legend(frameon=False)
    save_figure(figure, "fig08_per_class_gain.png")

    # fig09 confusion matrices
    matrices = [("Single models (all 30)", sum(results[s][r]["single_model_confusion"] for s in config.ENSEMBLE_SETTINGS for r in repeats))]
    matrices += [(SETTING_LABEL[s] + "s", sum(results[s][r]["ensemble_confusion"] for r in repeats)) for s in config.ENSEMBLE_SETTINGS]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.1))
    for axis, (title, matrix) in zip(axes, matrices):
        percent = matrix / matrix.sum(1, keepdims=True) * 100
        axis.imshow(percent, cmap="GnBu", vmin=0, vmax=100)
        for i in range(10):
            for j in range(10):
                if percent[i, j] >= 0.5:
                    axis.text(j, i, f"{percent[i, j]:.1f}", ha="center", va="center", fontsize=7,
                              color="white" if percent[i, j] > 60 else "black")
        axis.set_xticks(range(10), SHORT_CLASS_NAMES, rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(10), SHORT_CLASS_NAMES, fontsize=8)
        axis.set_xlabel("Predicted class"); axis.set_ylabel("True class"); axis.set_title(title)
    save_figure(figure, "fig09_confusion_matrices.png")

    # fig10 hard examples: all three seed members of repeat 0 are wrong
    raw_test_set = datasets.FashionMNIST(config.DATASET_DIRECTORY, train=False, download=True)
    raw_images = raw_test_set.data.numpy()
    first = results[SEED][repeats[0]]
    hard_indices = np.where(first["number_of_wrong_members_per_image"] == config.MEMBERS_PER_ENSEMBLE)[0][:16]
    figure, axes = plt.subplots(2, 8, figsize=(12, 4.9))
    for axis, index in zip(axes.flat, hard_indices):
        axis.imshow(raw_images[index], cmap="gray_r")
        axis.axis("off")
        axis.set_title(f"true: {SHORT_CLASS_NAMES[labels[index]]}\npred: {SHORT_CLASS_NAMES[first['ensemble_predictions'][index]]}",
                       fontsize=8.5, color=COLOUR["ink"])
    figure.suptitle("Hard test images: all three members are wrong (seed ensemble, repeat 1)", fontsize=11)
    save_figure(figure, "fig10_hard_examples.png")

    # fig11 accuracy vs cost
    if summary.get("timing") and "cuda" in summary["timing"]:
        gpu = summary["timing"]["cuda"]
        figure, axis = plt.subplots(figsize=(6.6, 4.0))
        points = [("single small CNN", gpu["single_small_model_batch1000_seconds"],
                   mean_and_standard_deviation(results[SEED][r]["single_model_accuracy"] for r in repeats), COLOUR["single"]),
                  ("seed ensemble (3 CNNs)", gpu["three_model_ensemble_batch1000_seconds"],
                   summary["settings"][SEED]["ensemble_accuracy"], COLOUR[SEED]),
                  ("bootstrap ensemble (3 CNNs)", gpu["three_model_ensemble_batch1000_seconds"],
                   summary["settings"][BOOTSTRAP]["ensemble_accuracy"], COLOUR[BOOTSTRAP])]
        if "single_wide_model_batch1000_seconds" in gpu and summary.get("wide_single_model"):
            points.append(("wide single CNN (same parameters)", gpu["single_wide_model_batch1000_seconds"],
                           summary["wide_single_model"]["test_accuracy"], COLOUR[WIDE]))
        for name, seconds, (mean, std), colour in points:
            axis.errorbar(seconds * 1000, mean * 100, yerr=std * 100, fmt="o", ms=9, capsize=3, color=colour, label=name)
        axis.set_xlabel("GPU time to classify 10,000 test images (ms)")
        axis.set_ylabel("Test accuracy (%)")
        axis.set_title("Accuracy vs. inference cost")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
        save_figure(figure, "fig11_accuracy_vs_cost.png")


# =========================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Compute all metrics, tables and figures from the saved predictions.")
    parser.add_argument("--skip-timing-measurement", action="store_true",
                        help="reuse the inference times stored in results/summary.json instead of measuring again")
    arguments = parser.parse_args()

    labels, runs, repeats = load_all_runs()
    if not repeats:
        raise SystemExit("no complete repeat found in results/")
    print(f"complete repeats: {repeats}")
    config.FIGURES_DIRECTORY.mkdir(exist_ok=True)
    tables_directory = config.RESULTS_DIRECTORY / "tables"
    tables_directory.mkdir(parents=True, exist_ok=True)

    results = {s: {r: analyse_one_ensemble([runs[config.run_name(s, r, m)]["test_probabilities"]
                                            for m in range(config.MEMBERS_PER_ENSEMBLE)], labels)
                   for r in repeats} for s in config.ENSEMBLE_SETTINGS}
    wide_runs = [runs[config.run_name(WIDE, r, 0)] for r in repeats if config.run_name(WIDE, r, 0) in runs]

    metric_names = ["single_model_accuracy", "best_member_accuracy", "ensemble_accuracy", "gain_over_mean_member",
                    "gain_over_best_member", "pairwise_disagreement", "error_jaccard_overlap", "all_members_wrong",
                    "at_least_one_member_wrong", "single_model_nll", "ensemble_nll", "single_model_ece", "ensemble_ece"]

    def paired_test(metric, first_setting=BOOTSTRAP, second_setting=SEED):
        first = [results[first_setting][r][metric] for r in repeats]
        second = [results[second_setting][r][metric] for r in repeats]
        test = stats.ttest_rel(first, second)
        return {"mean_difference": float(np.mean(np.array(first) - np.array(second))),
                "t_statistic": float(test.statistic), "p_value": float(test.pvalue)}

    disagreement_values = [results[s][r]["pairwise_disagreement"] for s in config.ENSEMBLE_SETTINGS for r in repeats]
    gain_values = [results[s][r]["gain_over_mean_member"] for s in config.ENSEMBLE_SETTINGS for r in repeats]
    pearson = stats.pearsonr(disagreement_values, gain_values)
    spearman = stats.spearmanr(disagreement_values, gain_values)
    within_setting = {}
    for setting in config.ENSEMBLE_SETTINGS:
        within = stats.pearsonr([results[setting][r]["pairwise_disagreement"] for r in repeats],
                                [results[setting][r]["gain_over_mean_member"] for r in repeats])
        within_setting[setting] = {"r": float(within.statistic), "p_value": float(within.pvalue)}

    def row_percent(matrix):
        return (matrix / matrix.sum(1, keepdims=True) * 100).round(4).tolist()

    training_time = {s: [runs[config.run_name(s, r, m)]["training_time_seconds"] for r in repeats
                         for m in range(config.MEMBERS_PER_ENSEMBLE)] for s in config.ENSEMBLE_SETTINGS}
    best_epoch = {s: [runs[config.run_name(s, r, m)]["best_epoch"] for r in repeats
                      for m in range(config.MEMBERS_PER_ENSEMBLE)] for s in config.ENSEMBLE_SETTINGS}
    small_run = runs[config.run_name(SEED, repeats[0], 0)]

    summary = {
        "repeats": repeats,
        "members_per_ensemble": config.MEMBERS_PER_ENSEMBLE,
        "class_names": config.CLASS_NAMES,
        "trainable_parameters": {"small_cnn": small_run["trainable_parameters"]},
        "multiply_accumulate_operations_per_image": {"small_cnn": small_run["multiply_accumulate_operations_per_image"]},
        "bootstrap_unique_image_fraction": mean_and_standard_deviation(
            runs[config.run_name(BOOTSTRAP, r, m)]["unique_image_fraction"] for r in repeats for m in range(config.MEMBERS_PER_ENSEMBLE)),
        "training_time_per_model_seconds": {s: mean_and_standard_deviation(v) for s, v in training_time.items()},
        "total_training_time_seconds": float(sum(log["training_time_seconds"] for log in runs.values())),
        "best_epoch": {s: mean_and_standard_deviation(v) for s, v in best_epoch.items()},
        "settings": {s: {metric: mean_and_standard_deviation(results[s][r][metric] for r in repeats) for metric in metric_names}
                     for s in config.ENSEMBLE_SETTINGS},
        "accuracy_by_ensemble_size": {s: np.mean([results[s][r]["accuracy_by_ensemble_size"] for r in repeats], axis=0).tolist()
                                      for s in config.ENSEMBLE_SETTINGS},
        "images_by_number_of_wrong_members": {s: np.mean([results[s][r]["images_by_number_of_wrong_members"] for r in repeats], axis=0).tolist()
                                              for s in config.ENSEMBLE_SETTINGS},
        "paired_tests_bootstrap_minus_seed": {m: paired_test(m) for m in ("single_model_accuracy", "ensemble_accuracy",
                                                                          "gain_over_mean_member", "pairwise_disagreement",
                                                                          "error_jaccard_overlap", "all_members_wrong")},
        "disagreement_gain_pearson": {"r": float(pearson.statistic), "p_value": float(pearson.pvalue)},
        "disagreement_gain_spearman": {"rho": float(spearman.statistic), "p_value": float(spearman.pvalue)},
        "disagreement_gain_within_setting": within_setting,
        "ensembles_beating_best_member": {s: int(sum(results[s][r]["gain_over_best_member"] > 0 for r in repeats))
                                          for s in config.ENSEMBLE_SETTINGS},
        "per_class_accuracy": {config.CLASS_NAMES[c]: {s: {
            "single_model": float(np.mean([results[s][r]["single_model_class_accuracy"][c] for r in repeats])),
            "ensemble": float(np.mean([results[s][r]["ensemble_class_accuracy"][c] for r in repeats]))}
            for s in config.ENSEMBLE_SETTINGS} for c in range(config.NUMBER_OF_CLASSES)},
        "confusion_matrices_percent": {
            "single_models": row_percent(sum(results[s][r]["single_model_confusion"] for s in config.ENSEMBLE_SETTINGS for r in repeats)),
            **{s: row_percent(sum(results[s][r]["ensemble_confusion"] for r in repeats)) for s in config.ENSEMBLE_SETTINGS}},
    }

    if wide_runs:
        wide_probabilities = [log["test_probabilities"] for log in wide_runs]
        summary["trainable_parameters"]["wide_cnn"] = wide_runs[0]["trainable_parameters"]
        summary["multiply_accumulate_operations_per_image"]["wide_cnn"] = wide_runs[0]["multiply_accumulate_operations_per_image"]
        wide_accuracy = [log["test_accuracy"] for log in wide_runs]
        seed_ensemble = [results[SEED][r]["ensemble_accuracy"] for r in repeats if config.run_name(WIDE, r, 0) in runs]
        seed_single = [results[SEED][r]["single_model_accuracy"] for r in repeats if config.run_name(WIDE, r, 0) in runs]
        summary["wide_single_model"] = {
            "test_accuracy": mean_and_standard_deviation(wide_accuracy),
            "nll": mean_and_standard_deviation(negative_log_likelihood(p, labels) for p in wide_probabilities),
            "ece": mean_and_standard_deviation(expected_calibration_error(p, labels) for p in wide_probabilities),
            "training_time_seconds": mean_and_standard_deviation(log["training_time_seconds"] for log in wide_runs),
            "seed_ensemble_minus_wide": {"mean_difference": float(np.mean(np.array(seed_ensemble) - np.array(wide_accuracy))),
                                         "p_value": float(stats.ttest_rel(seed_ensemble, wide_accuracy).pvalue)},
            "wide_minus_small_single": {"mean_difference": float(np.mean(np.array(wide_accuracy) - np.array(seed_single))),
                                        "p_value": float(stats.ttest_rel(wide_accuracy, seed_single).pvalue)},
        }

    previous_summary_file = config.RESULTS_DIRECTORY / "summary.json"
    if arguments.skip_timing_measurement and previous_summary_file.exists():
        summary["timing"] = json.loads(previous_summary_file.read_text()).get("timing")
    else:
        summary["timing"] = measure_inference_time()

    # sanity check: recompute one ensemble accuracy by hand
    first_members = [runs[config.run_name(SEED, repeats[0], m)]["test_probabilities"] for m in range(config.MEMBERS_PER_ENSEMBLE)]
    assert abs(float((sum(first_members).argmax(1) == labels).mean()) - results[SEED][repeats[0]]["ensemble_accuracy"]) < 1e-12

    previous_summary_file.write_text(json.dumps(summary, indent=1))

    # ---------------- tables
    header = ["setting", "repeat", "member_1", "member_2", "member_3"] + metric_names
    lines = [",".join(header)]
    for setting in config.ENSEMBLE_SETTINGS:
        for r in repeats:
            values = results[setting][r]
            lines.append(",".join([setting, str(r + 1)] + [f"{v:.4f}" for v in values["member_accuracies"]] +
                                  [f"{values[m]:.4f}" for m in metric_names]))
    (tables_directory / "per_repeat_results.csv").write_text("\n".join(lines) + "\n")
    lines = ["class," + ",".join(f"{s}_single_model,{s}_ensemble,{s}_gain" for s in config.ENSEMBLE_SETTINGS)]
    for class_name, values in summary["per_class_accuracy"].items():
        cells = []
        for s in config.ENSEMBLE_SETTINGS:
            single, ensemble = values[s]["single_model"] * 100, values[s]["ensemble"] * 100
            cells += [f"{single:.2f}", f"{ensemble:.2f}", f"{ensemble - single:+.2f}"]
        lines.append(class_name + "," + ",".join(cells))
    (tables_directory / "per_class_accuracy.csv").write_text("\n".join(lines) + "\n")

    # ---------------- readable summary
    readable_names = {"single_model_accuracy": "Single model accuracy (%)", "best_member_accuracy": "Best member accuracy (%)",
                      "ensemble_accuracy": "Ensemble accuracy (%)", "gain_over_mean_member": "Gain over mean member (pp)",
                      "gain_over_best_member": "Gain over best member (pp)", "pairwise_disagreement": "Pairwise disagreement (%)",
                      "error_jaccard_overlap": "Error overlap, Jaccard (%)", "all_members_wrong": "All 3 members wrong (%)",
                      "at_least_one_member_wrong": "At least one member wrong (%)", "single_model_nll": "Single model NLL",
                      "ensemble_nll": "Ensemble NLL", "single_model_ece": "Single model ECE (%)", "ensemble_ece": "Ensemble ECE (%)"}
    md = [f"# Results summary ({len(repeats)} repeats, mean ± std)\n",
          f"Parameters: small CNN {summary['trainable_parameters']['small_cnn']:,}"
          + (f", wide CNN {summary['trainable_parameters']['wide_cnn']:,}" if wide_runs else "") + "  ",
          f"Bootstrap unique image fraction: {summary['bootstrap_unique_image_fraction'][0] * 100:.2f} ± "
          f"{summary['bootstrap_unique_image_fraction'][1] * 100:.2f} %\n",
          "| Metric | Seed ensemble | Bootstrap ensemble |", "|---|---|---|"]
    for metric in metric_names:
        scale, digits = (1, 4) if "nll" in metric else (100, 2)
        md.append(f"| {readable_names[metric]} | " + " | ".join(formatted([results[s][r][metric] for r in repeats], scale, digits)
                                                              for s in config.ENSEMBLE_SETTINGS) + " |")
    if wide_runs:
        w = summary["wide_single_model"]
        md.append(f"\nWide single model (same parameter budget): accuracy {w['test_accuracy'][0] * 100:.2f} ± "
                  f"{w['test_accuracy'][1] * 100:.2f} %, ECE {w['ece'][0] * 100:.2f} %, "
                  f"seed ensemble − wide = {w['seed_ensemble_minus_wide']['mean_difference'] * 100:+.2f} pp "
                  f"(p = {w['seed_ensemble_minus_wide']['p_value']:.4f})")
    md.append(f"\nDisagreement vs gain: Pearson r = {pearson.statistic:.3f} (p = {pearson.pvalue:.4f}), "
              f"Spearman rho = {spearman.statistic:.3f}")
    for setting, values in within_setting.items():
        md.append(f"Within the {setting} setting only: r = {values['r']:.3f} (p = {values['p_value']:.3f})")
    md.append("\n## Paired t-tests, bootstrap − seed\n")
    for metric, values in summary["paired_tests_bootstrap_minus_seed"].items():
        md.append(f"- {readable_names[metric]}: {values['mean_difference'] * 100:+.3f}, t = {values['t_statistic']:.2f}, "
                  f"p = {values['p_value']:.4f}")
    if summary["timing"]:
        md.append("\n## Inference time for the 10,000 test images (median, seconds)\n")
        md.append("| Device | Batch | 1 small CNN | 3-model ensemble | 1 wide CNN |")
        md.append("|---|---|---|---|---|")
        for device, values in summary["timing"].items():
            for batch in (1000, 1):
                md.append(f"| {device} | {batch} | {values[f'single_small_model_batch{batch}_seconds']:.3f} | "
                          f"{values[f'three_model_ensemble_batch{batch}_seconds']:.3f} | "
                          f"{values.get(f'single_wide_model_batch{batch}_seconds', float('nan')):.3f} |")
    (config.RESULTS_DIRECTORY / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    make_dataset_and_pipeline_figures()
    make_result_figures(results, runs, repeats, labels, summary)
    print("\n".join(md))
    print(f"\nfigures -> {config.FIGURES_DIRECTORY}\ntables  -> {tables_directory}")


if __name__ == "__main__":
    main()
