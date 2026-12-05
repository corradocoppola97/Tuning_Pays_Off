import json

import pytest

from tuning_pays_off import hparams
from tuning_pays_off.config import epochs_for
from tuning_pays_off.experiments import SECTIONS, get_runs
from tuning_pays_off.runs import Run


def test_unique_keys_and_counts():
    runs = get_runs("all")
    assert len({r.key for r in runs}) == len(runs)
    assert len(get_runs("baseline-default")) == 16        # 8 optimizers x {no DA, DA}
    assert len(get_runs("baseline-tuned")) == 10          # 5 optimizers x {no DA, DA}
    assert len(get_runs("architectures")) == 5 * 5 * 2    # 5 archs x 5 opt x {default, tuned}
    assert len(get_runs("datasets")) == 2 * 6 * 5 * 2
    assert len(get_runs("table9")) == 5 * 6 * 2 * 5       # 30 combinations x 2 hp x 5 seeds
    assert len(get_runs("multistart")) == 3 * 2 * 12
    assert len(get_runs("lbfgs")) == 2 * 2 * 5


def test_grid_sizes_follow_table6():
    sizes = {o: len(hparams.grid_configs(o)) for o in ("Adam", "Adamax", "Nadam", "RMSprop", "SGD")}
    assert sizes == {"Adam": 162, "Adamax": 81, "Nadam": 81, "RMSprop": 162, "SGD": 24}


def test_tuned_hparams_follow_table3():
    assert hparams.get_hparams("Adam", "tuned")["amsgrad"] is True
    assert hparams.get_hparams("Adamax", "tuned")["beta_1"] == 0.6
    assert hparams.get_hparams("SGD", "tuned")["momentum"] == 0.9
    assert hparams.get_hparams("Nadam", "default")["beta_2"] == 0.999


def test_tuned_config_is_a_point_of_the_grid():
    for opt in ("Adam", "Adamax", "Nadam", "RMSprop", "SGD"):
        assert hparams.get_hparams(opt, "tuned") in hparams.grid_configs(opt)


def test_epochs_follow_figures():
    assert epochs_for("ucmerced", "baseline", "default") == 100
    assert epochs_for("ucmerced", "baseline", "tuned") == 50
    assert epochs_for("cifar10", "deep", "default") == 400
    assert epochs_for("cifar100", "resnet50", "tuned", half=True) == 50


def test_run_roundtrip():
    r = get_runs("baseline-tuned")[0]
    d = json.loads(json.dumps(r.to_dict()))
    assert Run.from_dict(d).key == r.key


def test_sections_cover_all_names():
    assert set(SECTIONS) >= {"grid", "datasets", "lbfgs-legacy"}
    with pytest.raises(KeyError):
        get_runs("nope")
