"""Analysis code on synthetic result files (no TensorFlow required)."""
import json

import numpy as np
import pandas as pd
import pytest

from tuning_pays_off.analysis import figures, tables
from tuning_pays_off.analysis.load import load_runs
from tuning_pays_off.analysis.profiles import success_rates
from tuning_pays_off.config import MAIN_OPTIMIZERS
from tuning_pays_off.experiments import get_runs


def _fake(results_dir, run, rng):
    d = results_dir / "runs" / run.key
    d.mkdir(parents=True)
    d.joinpath("config.json").write_text(json.dumps({**run.to_dict(), "software": {}}))
    epochs = 5
    loss = np.linspace(3, 0.1, epochs) + rng.random() * 0.1
    pd.DataFrame({"epoch": range(1, epochs + 1), "loss": loss, "accuracy": 0.5, "val_loss": 1.0,
                  "val_accuracy": np.linspace(0.3, 0.6, epochs), "epoch_seconds": 2.0}).to_csv(d / "history.csv", index=False)
    d.joinpath("metrics.json").write_text(json.dumps(dict(
        best_test_accuracy=float(0.6 + 0.01 * rng.random()), final_test_accuracy=0.58,
        final_train_loss=float(loss[-1]), initial_loss=3.0, mean_epoch_seconds=2.0, best_epoch=5)))


@pytest.fixture()
def results(tmp_path):
    rng = np.random.default_rng(0)
    for section in ("baseline-default", "baseline-tuned", "architectures", "datasets", "table9"):
        for run in get_runs(section):
            if section != "baseline-default" or run.optimizer in MAIN_OPTIMIZERS or True:
                _fake(tmp_path, run, rng)
    return tmp_path


def test_load_and_tables(results):
    df = load_runs(results)
    assert len(df) > 400
    t4 = tables.table4(df)
    assert {"default", "tuned", "delta"} <= set(t4.index.get_level_values(1))
    t7 = tables.accuracy_table(df)
    assert ("default", "Avg ARCH") in t7.columns and "Avg DATA" in t7.index.get_level_values(1)
    t9 = tables.table9(df)
    assert (t9["n_seeds"] == 5).all()
    assert "|" in tables.to_markdown(t4)


def test_figures(results, tmp_path):
    df = load_runs(results)
    made = figures.make_all_figures(df, tmp_path / "fig")
    assert {"fig2", "fig4", "fig5", "fig7", "fig11", "fig3"} <= set(made)  # fig3 from shipped reference curves
    assert (tmp_path / "fig" / "fig11_performance_profiles.png").exists()


def test_success_rates_toy_example():
    final = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 5.0]}, index=["p1", "p2"])
    initial = pd.Series([11.0, 11.0], index=["p1", "p2"])
    sr = success_rates(final, initial, taus=[0.0, 0.1, 0.5, 1.0])
    assert list(sr["a"]) == [1.0, 1.0, 1.0, 1.0]
    # solver b misses problem p2 (gap 4 of 10 => needs tau >= 0.4)
    assert list(sr["b"]) == [0.5, 0.5, 1.0, 1.0]
