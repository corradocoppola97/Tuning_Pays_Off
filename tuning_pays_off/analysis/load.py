"""Loading of the result tree into pandas objects."""
import json
from pathlib import Path

import pandas as pd


def load_runs(results_dir="results", smoke: bool = False) -> pd.DataFrame:
    """One row per completed run: run configuration + summary metrics + `run_dir`."""
    root = Path(results_dir) / ("smoke" if smoke else "runs")
    rows = []
    if root.exists():
        for d in sorted(root.iterdir()):
            cfg, met = d / "config.json", d / "metrics.json"
            if not (cfg.exists() and met.exists()):
                continue
            row = json.loads(cfg.read_text())
            row.pop("software", None)
            row.update(json.loads(met.read_text()))
            row["hparams_json"] = json.dumps(row.pop("hparams", {}), sort_keys=True)
            row["run_dir"] = str(d)
            rows.append(row)
    return pd.DataFrame(rows)


def load_history(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "history.csv")


def select(df: pd.DataFrame, **filters) -> pd.DataFrame:
    """Rows of `df` whose columns equal the given values (lists mean 'any of')."""
    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        mask &= df[col].isin(val) if isinstance(val, (list, tuple, set)) else df[col] == val
    return df[mask]
