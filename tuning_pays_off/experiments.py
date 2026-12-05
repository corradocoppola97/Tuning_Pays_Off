"""Definition of every experiment of the paper as a list of `Run`s.

Each section maps to a part of Sect. 8:

  baseline-default  8.1  nine optimizers (eight + L-BFGS below), default hyperparameters  -> Fig. 2, Table 4
  multistart        8.1  Adadelta/Adagrad/FTRL from many initial points
  lbfgs             8.1  L-BFGS (correct cross-entropy), 2 settings x 2 initialisers x 5 seeds
  lbfgs-legacy      8.1  same, but with the argument-order bug of the original code (reproduces
                         the published Fig. 3 / Table 5; see lbfgs.py)                  -> Fig. 3, Table 5
  grid              8.2  grid search of Table 6 on UC Merced + Baseline
  baseline-tuned    8.2  tuned hyperparameters (Table 3) on UC Merced + Baseline       -> Fig. 4, Table 4
  architectures     8.3  UC Merced, other five architectures, default vs tuned          -> Figs. 5-6, Tables 7-8
  datasets          8.4  CIFAR10 / CIFAR100, six architectures, default vs tuned        -> Figs. 7-10, Tables 7-8
  table9            8.4  multistart (5 seeds, half epochs) on the 'inconclusive' cases   -> Table 9

Fig. 11 (performance profiles) is computed from the final losses of the five tuned
optimizers over the 18 problems (6 architectures x 3 datasets), which come from
baseline-default/baseline-tuned, architectures and datasets.
"""
from typing import Callable, Dict, List

from .config import (ALL_ARCHS, ALL_OPTIMIZERS, INITIALIZERS, LBFGS_MAX_ITERATIONS, LBFGS_SEEDS,
                     MAIN_INIT, MAIN_OPTIMIZERS, MAIN_SEED, MULTISTART_SEEDS, POOR_OPTIMIZERS, TABLE9_SEEDS, epochs_for)
from .hparams import get_hparams, grid_configs, grid_name
from .runs import Run, make_run

HP_KINDS = ["default", "tuned"]


def _run(section, dataset, arch, optimizer, hp, aug, seed=MAIN_SEED, init=MAIN_INIT, half=False,
         epochs=None, hparams=None) -> Run:
    if hparams is None:
        hparams = get_hparams(optimizer, hp)
    if epochs is None:
        epochs = epochs_for(dataset, arch, hp, half=half)
    return make_run(dataset, arch, optimizer, hp, hparams, aug, epochs, seed=seed, init=init, section=section)


def baseline_default() -> List[Run]:
    return [_run("baseline-default", "ucmerced", "baseline", opt, "default", aug)
            for aug in (False, True) for opt in ALL_OPTIMIZERS]


def multistart() -> List[Run]:
    return [_run("multistart", "ucmerced", "baseline", opt, "default", False, seed=seed, init=init)
            for opt in POOR_OPTIMIZERS for init in INITIALIZERS for seed in MULTISTART_SEEDS]


def _lbfgs(section: str, suffix: str) -> List[Run]:
    runs = []
    for mode in ("standard", "differentiable"):
        for init in INITIALIZERS:
            for seed in LBFGS_SEEDS:
                runs.append(make_run("ucmerced", "baseline", "LBFGS", "default", {}, False,
                                     LBFGS_MAX_ITERATIONS, seed=seed, init=init, lbfgs_mode=mode + suffix,
                                     section=section))
    return runs


def lbfgs() -> List[Run]:
    return _lbfgs("lbfgs", "")


def lbfgs_legacy() -> List[Run]:
    return _lbfgs("lbfgs-legacy", "-legacyloss")


def grid() -> List[Run]:
    runs = []
    for opt in MAIN_OPTIMIZERS:
        for aug in (False, True):
            for hp in grid_configs(opt):
                runs.append(_run("grid", "ucmerced", "baseline", opt, grid_name(hp), aug, hparams=hp, epochs=50))
    return runs


def baseline_tuned() -> List[Run]:
    return [_run("baseline-tuned", "ucmerced", "baseline", opt, "tuned", aug)
            for aug in (False, True) for opt in MAIN_OPTIMIZERS]


def architectures() -> List[Run]:
    return [_run("architectures", "ucmerced", arch, opt, hp, True)
            for arch in ALL_ARCHS if arch != "baseline" for opt in MAIN_OPTIMIZERS for hp in HP_KINDS]


def datasets() -> List[Run]:
    return [_run("datasets", ds, arch, opt, hp, True)
            for ds in ("cifar10", "cifar100") for arch in ALL_ARCHS for opt in MAIN_OPTIMIZERS for hp in HP_KINDS]


# (optimizer, dataset) pairs re-run in the multistart test of Table 9.
TABLE9_CASES = [("Adam", "cifar100"), ("Adamax", "cifar10"), ("Adamax", "cifar100"),
                ("Nadam", "cifar100"), ("RMSprop", "cifar100")]


def table9() -> List[Run]:
    return [_run("table9", ds, arch, opt, hp, True, seed=seed, half=True)
            for opt, ds in TABLE9_CASES for arch in ALL_ARCHS for hp in HP_KINDS for seed in TABLE9_SEEDS]


SECTIONS: Dict[str, Callable[[], List[Run]]] = {
    "baseline-default": baseline_default,
    "multistart": multistart,
    "lbfgs": lbfgs,
    "lbfgs-legacy": lbfgs_legacy,
    "grid": grid,
    "baseline-tuned": baseline_tuned,
    "architectures": architectures,
    "datasets": datasets,
    "table9": table9,
}


def get_runs(section: str) -> List[Run]:
    """Runs of a section (or of 'all'), without duplicates, in a stable order."""
    names = list(SECTIONS) if section == "all" else [section]
    seen, out = set(), []
    for name in names:
        if name not in SECTIONS:
            raise KeyError(f"Unknown section '{name}'. Available: {', '.join(SECTIONS)}, all")
        for run in SECTIONS[name]():
            if run.key not in seen:
                seen.add(run.key)
                out.append(run)
    return out
