"""Loading of optimizer hyperparameters (default / tuned / grid) from configs/hparams.yaml."""
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "hparams.yaml"


@lru_cache(maxsize=None)
def _load(path: str = str(CONFIG_PATH)) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_hparams(optimizer: str, kind: str) -> dict:
    """Hyperparameters of `optimizer` for kind in {'default', 'tuned'}."""
    table = _load()[kind]
    if optimizer not in table:
        raise KeyError(f"No '{kind}' hyperparameters for {optimizer}")
    return dict(table[optimizer])


def grid_configs(optimizer: str) -> list:
    """All hyperparameter dictionaries of the Table 6 grid for `optimizer`."""
    ranges = _load()["grid"][optimizer]
    names = list(ranges)
    return [dict(zip(names, values)) for values in itertools.product(*(ranges[n] for n in names))]


def grid_name(hparams: dict) -> str:
    """Stable short identifier of a grid point, e.g. 'grid-1a2b3c4d'."""
    blob = json.dumps(hparams, sort_keys=True)
    return "grid-" + hashlib.md5(blob.encode()).hexdigest()[:8]
