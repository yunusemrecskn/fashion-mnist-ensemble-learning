# Does Model Diversity Make Ensembles Better?

**Project Topic 4 – BLM22438E / SEN22438E Introduction to Deep Learning, Fatih Sultan Mehmet Vakıf University**
Team: Yunus Emre Coşkun (2021221055), Beyza Balcı (2021221028), Muhammed Eren Koçkan (2121221022),
Ilkhambek Mavlyudov (2221221373)

We train three identical small CNNs on Fashion-MNIST, combine them by **averaging their softmax
probabilities**, and test whether the ensemble's improvement is explained by the **diversity of the
members' errors**. Two sources of diversity are compared:

| Setting | How the three members differ |
|---|---|
| `seed` | same 54,000 training images; different random seed (weight initialisation, mini-batch order, dropout masks) |
| `bootstrap` | same seeds as the `seed` members, but each member trains on its own bootstrap sample (adds data diversity) |
| `wide_single` | baseline: one CNN with a 3× wider dense layer, i.e. about the same number of parameters as a 3-model ensemble |

The experiment is repeated 5 times: 5 × 2 × 3 = 30 ensemble members + 5 wide baselines = **35 trained models**.

## Project files

| File | What it does |
|---|---|
| `experiment_config.py` | **every setting of the experiment** (dataset split, model sizes, training hyper-parameters, seeds) with descriptive names |
| `data.py` | downloads Fashion-MNIST, normalises it, makes the fixed 54k/6k train/validation split, draws bootstrap samples |
| `model.py` | `SmallCNN` (421,642 parameters) + helpers that count parameters and multiply-accumulate operations |
| `train.py` | trains one model (Adam, cross-entropy, best-validation checkpoint) and computes softmax probabilities |
| `run_experiments.py` | trains all 35 models and saves their test probabilities, weights and logs (resumable) |
| `analyze.py` | computes every metric, statistical test, table and figure; measures inference time |
| `verify.py` | independent checks: recomputes all reported numbers, regenerates bootstrap samples, retrains models and confirms identical predictions |

## Hyper-parameters (`experiment_config.py`)

| Name | Value | Meaning |
|---|---|---|
| `NUMBER_OF_VALIDATION_IMAGES` | 6,000 | images held out from the 60k training set to choose the best epoch |
| `PIXEL_MEAN`, `PIXEL_STANDARD_DEVIATION` | 0.2860, 0.3530 | normalisation of the pixel values |
| `FIRST_CONVOLUTION_FILTERS`, `SECOND_CONVOLUTION_FILTERS` | 32, 64 | filters of the two 3×3 convolution layers |
| `DENSE_HIDDEN_UNITS` | 128 | width of the hidden dense layer |
| `DROPOUT_PROBABILITY` | 0.5 | dropout before the output layer |
| `WIDE_MODEL_DENSE_HIDDEN_UNITS` | 384 | dense width of the same-budget wide baseline |
| `NUMBER_OF_EPOCHS` | 15 | passes over the training data |
| `BATCH_SIZE` | 128 | images per optimisation step |
| `LEARNING_RATE` | 0.001 | Adam learning rate |
| `NUMBER_OF_REPEATS` | 5 | independent repetitions of the whole experiment |
| `MEMBERS_PER_ENSEMBLE` | 3 | models averaged in one ensemble |
| `model_random_seed(r, m)` | 100·r + m + 1 | seed of member m in repeat r (shared by both settings) |
| `bootstrap_sample_seed(r, m)` | 10,000 + 100·r + m | seed of the bootstrap sample |
| `CALIBRATION_BINS` | 15 | bins of the expected calibration error |

## How to run

```bash
pip install -r requirements.txt     # for the GPU, install the CUDA build of torch from pytorch.org

python run_experiments.py           # trains the 35 models (~35 s each on an RTX 3050 Ti, ~20 min total)
python analyze.py                   # metrics, statistics, tables, figures, inference-time measurement
python verify.py                    # independent consistency + reproducibility checks (~1.5 min)
```

Useful options (all have long, descriptive names; `--help` lists them with their defaults):

```bash
python run_experiments.py --help
python run_experiments.py --number-of-repeats 1 --number-of-epochs 2          # quick smoke test
python run_experiments.py --learning-rate 0.0005 --results-directory results_lr  # another setting
python analyze.py --skip-timing-measurement     # reuse the stored timing, only recompute metrics/figures
python verify.py --skip-retraining              # fast checks without retraining
python verify.py --compare-with-directory OLD   # are the predictions identical to an earlier run?
```

## Outputs

| Path | Content |
|---|---|
| `results/test_probabilities/*.npy` | 10,000 × 10 softmax probabilities of every model on the test set |
| `results/run_logs/*.json` | seed, training curve, best epoch, training time, test accuracy, parameter count of every model |
| `results/model_weights/*.pt` | trained weights (not included in the submitted ZIP to keep it small) |
| `results/summary.json`, `results/summary.md` | every number used in the report and slides |
| `results/tables/*.csv` | per-repeat and per-class results |
| `results/training_log.txt` | console output of the 35 trainings |
| `figures/*.png` | all figures of the report and the presentation |

Without `results/model_weights`, run `python analyze.py --skip-timing-measurement`; all metrics and
figures are recomputed from the saved probabilities.

## Reproducibility

All seeds are fixed and cuDNN runs in deterministic mode. `verify.py` retrains models from scratch and
obtains bit-identical test predictions. Environment used: Python 3.14, PyTorch 2.11 (CUDA 12.8),
NVIDIA RTX 3050 Ti Laptop GPU, Intel Core i5-12500H.
