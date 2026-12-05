"""Numbers published in the paper, used for sanity checks (not for training)."""

# Table 2: number of trainable parameters [millions], per architecture and dataset.
TABLE2 = {
    "baseline": {"ucmerced": 4.84, "cifar10": 0.72, "cifar100": 0.74},
    "wide": {"ucmerced": 10.97, "cifar10": 2.72, "cifar100": 2.74},
    "deep": {"ucmerced": 9.83, "cifar10": 1.57, "cifar100": 1.62},
    "deepwide": {"ucmerced": 22.52, "cifar10": 5.99, "cifar100": 6.05},
    "resnet50": {"ucmerced": 24.77, "cifar10": 24.77, "cifar100": 24.79},
    "mobilenetv2": {"ucmerced": 3.05, "cifar10": 3.05, "cifar100": 3.07},
}
