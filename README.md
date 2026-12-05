# Tuning parameters of deep neural network training algorithms pays off: a computational study

Code of the computational study reported in

> C. Coppola, L. Papa, M. Boresta, I. Amerini, L. Palagi.
> *Tuning parameters of deep neural network training algorithms pays off: a computational study.*
> TOP 32, 579-620 (2024). <https://link.springer.com/article/10.1007/s11750-024-00683-x>

## Purpose

The study investigates how the optimization algorithm used to train a deep convolutional network
affects both the quality of the solution found (training loss) and the generalization of the
trained network (test accuracy). It supports three claims:

1. the solution reached by the optimizer matters: local minima can differ a lot and yield very
   different test accuracy;
2. batch methods such as L-BFGS are less efficient and more sensitive to the starting point than
   mini-batch methods;
3. hyperparameters tuned once on a small baseline problem often generalize better than the default
   ones, also on different architectures and datasets.

This repository turns every experiment of the paper into a command, so that all tables and figures
can be regenerated. The original scripts are kept unchanged on the `legacy` branch.

## What is included

* **Optimizers** (Keras): SGD, Adam, Adamax, Nadam, RMSprop, Adadelta, Adagrad, FTRL, plus full-batch L-BFGS.
* **Datasets**: UC Merced (21 classes), CIFAR10, CIFAR100.
* **Architectures**: a Baseline CNN and its Wide, Deep and Deep&Wide variants, plus ResNet50 and
  MobileNetV2 initialised from ImageNet weights.
* **Hyperparameters**: default and tuned values (`configs/hparams.yaml`, Table 3) and the grid-search
  ranges (Table 6).
* **Analysis**: tables 4, 5, 7, 8, 9, figures 2-11 and the performance profiles.

| Paper element | Section | Command (`python -m tuning_pays_off ...`) | Runs |
|---|---|---|---|
| Fig. 2, Table 4 (default columns) | 8.1 | `run baseline-default` | 16 |
| Multistart of Adadelta / Adagrad / FTRL | 8.1 | `run multistart` | 72 |
| Fig. 3, Table 5 (L-BFGS, objective of the original code) | 8.1 | `run lbfgs-legacy` | 20 |
| Fig. 3, Table 5 (L-BFGS, standard cross-entropy) | 8.1 | `run lbfgs` | 20 |
| Grid search (Table 6) -> tuned values (Table 3) | 8.2 | `run grid`, then `select-tuned` | 1020 |
| Fig. 4, Table 4 (tuned columns) | 8.2 | `run baseline-tuned` | 10 |
| Figs. 5-6, Tables 7-8 (UC Merced) | 8.3 | `run architectures` | 50 |
| Figs. 7-10, Tables 7-8 (CIFAR) | 8.4 | `run datasets` | 120 |
| Table 9 (multistart on inconclusive cases) | 8.4 | `run table9` | 300 |
| Fig. 11 (performance profiles) | 8.5 | `analyze` (uses the runs above) | - |

## Installation

The study used TensorFlow 2.x with the classic Keras API; the pinned stack needs Python 3.9 or 3.10:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                       # unit tests
```

Alternatives: a GPU image (`docker build -t tuning-pays-off .`, see the `Dockerfile`), or
`pip install uv && uv venv --python 3.10 .venv` to get a Python 3.10 interpreter if your system Python
is newer. Planning and analysis alone need no TensorFlow: `pip install -r requirements-analysis.txt`.

### Data

* **UC Merced** is downloaded by TensorFlow Datasets into `--data-dir` (default `data/`). If the
  original host is unreachable, run `python -m tuning_pays_off download-ucmerced` to fetch a public
  mirror of the same images; it is then used automatically (`--ucmerced-source auto|tfds|parquet`).
* **CIFAR10 / CIFAR100** are downloaded by `tf.keras.datasets`.
* **ImageNet weights** for ResNet50 / MobileNetV2 are downloaded by Keras on first use.

## Running the experiments

```bash
python -m tuning_pays_off list                              # sections and number of runs
python -m tuning_pays_off params                            # architecture sizes vs Table 2 (no TF needed)
python -m tuning_pays_off run baseline-default --smoke      # quick installation check (1 epoch, tiny subset)
python -m tuning_pays_off run baseline-default              # Sect. 8.1, default hyperparameters
python -m tuning_pays_off run grid                          # Sect. 8.2 grid search
python -m tuning_pays_off select-tuned                      # best grid configuration per optimizer
python -m tuning_pays_off run all                           # the whole study (1625 runs)
python -m tuning_pays_off train --dataset ucmerced --optimizer Adam --hp tuned --aug   # a single run
python -m tuning_pays_off analyze                           # tables + figures -> results/analysis
```

The full study is a multi-GPU, multi-day job (the paper reports about 9 minutes per UC Merced run and
about 6 GPU-days for the grid search alone), so runs can be spread over machines and interrupted:

* **Resumable**: a run is skipped if its `metrics.json` exists.
* **Shardable**: `--shard I/N` runs every N-th run, e.g. as a job array
  (`sbatch --array=0-19 scripts/slurm_array.sbatch grid`).
* **Selectable**: `--where optimizer=Adam --where dataset=cifar10`, `--limit`, `--dry-run`.
* **Smoke mode**: `--smoke` writes to `results/smoke`.

### Results

```
results/runs/<dataset>__<arch>__<optimizer>__<hp>__aug<0|1>__<init>__seed<k>__ep<E>__bs<B>/
    config.json   metrics.json   history.csv
results/analysis/{tables,figures}/
```

`metrics.json` holds the best-epoch test accuracy (`best_test_accuracy`, the "test accuracy" of the
paper), the last-epoch accuracy, the final training loss and the time per epoch.

## Repository layout

```
tuning_pays_off/   package: config, hparams, arch, models, optimizers, data, lbfgs, train,
                   experiments (all runs of the study), cli, analysis/ (tables, figures, profiles)
configs/           hyperparameters of the optimizers (default, tuned, grid)
data/lbfgs_curves/ L-BFGS curves of Fig. 3 from the original scripts
scripts/           SLURM job-array example
tests/
```

## Citation

See `CITATION.cff`.
