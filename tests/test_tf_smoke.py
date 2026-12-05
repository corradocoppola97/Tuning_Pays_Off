"""Tests that need TensorFlow (skipped otherwise). They need no dataset download."""
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from tuning_pays_off.arch import count_params, synthetic_layers  # noqa: E402
from tuning_pays_off.config import DATASETS  # noqa: E402
from tuning_pays_off.models import build_model  # noqa: E402
from tuning_pays_off.optimizers import make_optimizer  # noqa: E402
from tuning_pays_off.hparams import get_hparams  # noqa: E402


@pytest.mark.parametrize("arch", ["baseline", "wide", "deep", "deepwide"])
@pytest.mark.parametrize("dataset", ["cifar10", "ucmerced"])
def test_keras_model_matches_spec(arch, dataset):
    model = build_model(arch, dataset, seed=0)
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    info = DATASETS[dataset]
    assert trainable == count_params(synthetic_layers(arch, dataset, info["shape"], info["classes"]))
    assert model.output_shape[-1] == info["classes"]


def test_lbfgs_models_build():
    for mode in ("standard", "differentiable"):
        assert build_model("baseline", "ucmerced", seed=0, mode=mode).output_shape[-1] == 21


@pytest.mark.parametrize("opt", ["SGD", "Adam", "Adamax", "Nadam", "RMSprop", "Adadelta", "Adagrad", "FTRL"])
def test_optimizers_construct(opt):
    make_optimizer(opt, get_hparams(opt, "default"))
