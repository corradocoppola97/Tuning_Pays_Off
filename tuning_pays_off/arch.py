"""Framework-independent description of the network architectures (Sect. 3, Figure 1).

An architecture is a plain list of layer dictionaries. `models.py` turns that list
into a Keras model and `count_params` computes the number of trainable parameters
analytically, so the architectures can be checked against Table 2 of the paper
without TensorFlow.

Reconstruction notes:
  * Table 2 is only reproduced with the following shapes:
      - CIFAR  baseline/wide: 'same' padding, 5 max-pools, FC = 256
      - CIFAR  deep/deepwide: 'same' padding, extra 3x3 conv per stage, FC = 512
      - UCM    deep/deepwide: same as CIFAR deep (FC = 512)
      - UCM    baseline/wide: 'valid' padding (Table 1 shapes), FC = 1024
        (Table 1 / Fig. 1 print 512; that value gives 2.76M parameters instead of 4.84M.
         `fc_units` can be overridden.)
  * The Deep variant doubles the convolutions: every stage is `conv(k) -> conv(3x3, pool)`,
    as in the legacy CIFAR scripts.
"""
from typing import Dict, List, Optional

# (filters, kernel size) of the five convolutional stages of the Baseline network.
STAGES = [(16, 11), (32, 9), (64, 7), (128, 5), (256, 3)]

# Parameter counts of the ImageNet backbones without the classification top (Keras).
BACKBONE_PARAMS = {"resnet50": 23_587_712, "mobilenetv2": 2_257_984}
BACKBONE_FEATURES = {"resnet50": 2048, "mobilenetv2": 1280}
PRETRAINED_HEAD = (512, 256)  # dense layers after global average pooling

Layer = Dict[str, object]


def _out_size(n: int, kernel: int, stride: int, padding: str) -> int:
    if padding == "same":
        return -(-n // stride)
    return (n - kernel) // stride + 1


def default_fc_units(arch: str, dataset: str) -> int:
    if arch in ("deep", "deepwide"):
        return 512
    return 1024 if dataset == "ucmerced" else 256


def default_padding(arch: str, dataset: str) -> str:
    if dataset == "ucmerced" and arch in ("baseline", "wide"):
        return "valid"
    return "same"


def synthetic_layers(arch: str, dataset: str, input_shape, num_classes: int,
                     mode: str = "standard", fc_units: Optional[int] = None) -> List[Layer]:
    """Layer list of the Baseline / Wide / Deep / Deep&Wide networks.

    mode='standard'       : ReLU, 2x2 max-pooling, dropout (0.3 conv, 0.25 FC), stride 1.
    mode='differentiable' : SiLU, no pooling, no dropout, stride 2 (the L-BFGS setting of
                            Sect. 8.1; ~3.9M parameters on UC Merced).
    """
    if arch not in ("baseline", "wide", "deep", "deepwide"):
        raise ValueError(f"Not a synthetic architecture: {arch}")
    wide = arch in ("wide", "deepwide")
    deep = arch in ("deep", "deepwide")
    h, w, c = input_shape
    diff = mode == "differentiable"
    padding = default_padding(arch, dataset)
    if diff:
        padding = "valid" if dataset == "ucmerced" else "same"
        if fc_units is None:
            fc_units = 512
    elif fc_units is None:
        fc_units = default_fc_units(arch, dataset)
    stride = 2 if diff else 1
    act = "silu" if diff else "relu"
    drop_conv, drop_fc = (0.0, 0.0) if diff else (0.3, 0.25)

    layers: List[Layer] = []
    n = h

    def conv_block(filters, kernel, pad, pool):
        nonlocal n, c
        layers.append(dict(type="conv", in_channels=c, filters=filters, kernel=kernel, stride=stride, padding=pad))
        n = _out_size(n, kernel, stride, pad)
        layers.append(dict(type="act", fn=act))
        if pool and not diff:
            layers.append(dict(type="pool", kind="max"))
            n //= 2
        layers.append(dict(type="bn", channels=filters))
        if drop_conv:
            layers.append(dict(type="dropout", rate=drop_conv))
        c = filters

    for filters, kernel in STAGES:
        filters = filters * 2 if wide else filters
        if deep:
            conv_block(filters, kernel, padding, pool=False)
            conv_block(filters, 3, "same" if not diff else padding, pool=True)
        else:
            conv_block(filters, kernel, padding, pool=True)

    layers.append(dict(type="flatten", features=n * n * c))
    layers.append(dict(type="dense", in_features=n * n * c, units=fc_units, act="relu"))
    if drop_fc:
        layers.append(dict(type="dropout", rate=drop_fc))
    layers.append(dict(type="dense", in_features=fc_units, units=num_classes, act=None))
    layers.append(dict(type="softmax"))
    return layers


def count_params(layers: List[Layer]) -> int:
    """Trainable parameters of a synthetic layer list."""
    total = 0
    for l in layers:
        if l["type"] == "conv":
            total += l["in_channels"] * l["filters"] * l["kernel"] ** 2 + l["filters"]
        elif l["type"] == "bn":
            total += 2 * l["channels"]
        elif l["type"] == "dense":
            total += l["in_features"] * l["units"] + l["units"]
    return total


def total_params(arch: str, dataset: str, input_shape, num_classes: int, **kwargs) -> int:
    """Number of parameters of any of the six architectures (the quantity listed in Table 2)."""
    if arch in BACKBONE_PARAMS:
        feats = BACKBONE_FEATURES[arch]
        n1, n2 = PRETRAINED_HEAD
        head = feats * n1 + n1 + n1 * n2 + n2 + n2 * num_classes + num_classes
        return BACKBONE_PARAMS[arch] + head
    return count_params(synthetic_layers(arch, dataset, input_shape, num_classes, **kwargs))
