import pytest

from tuning_pays_off.arch import count_params, synthetic_layers, total_params
from tuning_pays_off.config import ALL_ARCHS, DATASETS
from tuning_pays_off.reference import TABLE2


@pytest.mark.parametrize("arch", ALL_ARCHS)
@pytest.mark.parametrize("dataset", list(DATASETS))
def test_parameter_counts_match_table2(arch, dataset):
    info = DATASETS[dataset]
    ours = total_params(arch, dataset, info["shape"], info["classes"]) / 1e6
    assert ours == pytest.approx(TABLE2[arch][dataset], rel=0.01)


def test_baseline_ucmerced_shapes_match_table1():
    layers = synthetic_layers("baseline", "ucmerced", (256, 256, 3), 21)
    # feature-map side after each of the five conv+pool stages: 123, 57, 25, 10, 4
    flat = [l for l in layers if l["type"] == "flatten"][0]
    assert flat["features"] == 4 * 4 * 256


def test_differentiable_mode_is_the_3_9m_lbfgs_network():
    layers = synthetic_layers("baseline", "ucmerced", (256, 256, 3), 21, mode="differentiable")
    assert count_params(layers) / 1e6 == pytest.approx(3.94, abs=0.02)
    assert not any(l["type"] in ("pool", "dropout") for l in layers)
    assert all(l["stride"] == 2 for l in layers if l["type"] == "conv")


def test_fc_units_override():
    a = count_params(synthetic_layers("baseline", "ucmerced", (256, 256, 3), 21, fc_units=512))
    assert a / 1e6 == pytest.approx(2.76, abs=0.02)  # what Table 1 / Fig. 1 literally describe
