"""Global constants of the study (seeds, datasets, epochs, normalisation).

Nothing in this module imports TensorFlow, so it can be used by the planning
and analysis tools on machines without a deep-learning stack.
"""

MAIN_SEED = 1699806

# Optimizer names follow the Keras class names.
ALL_OPTIMIZERS = ["Adadelta", "Adagrad", "Adam", "Adamax", "FTRL", "Nadam", "RMSprop", "SGD"]
MAIN_OPTIMIZERS = ["Adam", "Adamax", "Nadam", "RMSprop", "SGD"]  # the five that are tuned
POOR_OPTIMIZERS = ["Adadelta", "Adagrad", "FTRL"]  # discarded after Sect. 8.1
DISPLAY_NAME = {"RMSprop": "RMSProp", "FTRL": "FTRL"}

SYNTHETIC_ARCHS = ["baseline", "wide", "deep", "deepwide"]
PRETRAINED_ARCHS = ["resnet50", "mobilenetv2"]  # initialised from ImageNet weights
ALL_ARCHS = SYNTHETIC_ARCHS + PRETRAINED_ARCHS

INITIALIZERS = ["glorot_uniform", "lecun_normal"]
# Sect. 7 / 8.3: seed 1699806 "also for the normal initializer of the convolutional kernels" -> "LN 1699806".
MAIN_INIT = "lecun_normal"

# name -> (input shape, number of classes)
DATASETS = {
    "ucmerced": {"shape": (256, 256, 3), "classes": 21},
    "cifar10": {"shape": (32, 32, 3), "classes": 10},
    "cifar100": {"shape": (32, 32, 3), "classes": 100},
}

BATCH_SIZE = 128  # Sect. 7 (the legacy UC Merced scripts used 32, the paper states 128)

# Seeds used by the different experiments.
LBFGS_SEEDS = [0, 10, 100, 1000, MAIN_SEED]  # Sect. 8.1, Fig. 3 / Table 5
# Footnote 7 of the paper. The text mentions 16 seeds but only lists these 12.
MULTISTART_SEEDS = [0, 100, 500, 1000, 1500, 10000, 15000, 100000, 150000, 1000000, 1500000, MAIN_SEED]
TABLE9_SEEDS = [0, 1000, 10000, 150000, 1698064]  # Sect. 8.4, Table 9

LBFGS_MAX_ITERATIONS = 500

# Data augmentation (Keras ImageDataGenerator arguments).
AUGMENTATION = {
    "ucmerced": dict(rotation_range=10.0, zoom_range=0.1, shear_range=0.1, width_shift_range=0.1,
                     height_shift_range=0.1, horizontal_flip=True, vertical_flip=True),
    "cifar10": dict(rotation_range=15.0, width_shift_range=0.1, height_shift_range=0.1,
                    horizontal_flip=True, vertical_flip=True),
}
AUGMENTATION["cifar100"] = AUGMENTATION["cifar10"]


def epochs_for(dataset: str, arch: str, hp: str, half: bool = False) -> int:
    """Number of training epochs used in the paper for a given problem.

    Read from the x-axes of Figs. 2, 4, 5, 6, 7-10:
      UC Merced baseline: 100 (default hyperparameters), 50 (tuned / grid search)
      UC Merced wide/deep/deepwide: 50;  UC Merced ResNet50/MobileNetV2: 30
      CIFAR synthetic networks: 400;     CIFAR ResNet50/MobileNetV2: 100
    `half=True` halves the budget (multistart test of Table 9).
    """
    if dataset == "ucmerced":
        if arch == "baseline":
            epochs = 100 if hp == "default" else 50
        elif arch in PRETRAINED_ARCHS:
            epochs = 30
        else:
            epochs = 50
    else:
        epochs = 100 if arch in PRETRAINED_ARCHS else 400
    return epochs // 2 if half else epochs


def normalization_for(dataset: str, arch: str) -> str:
    """'unit' = pixels / 255; 'standardize' = (x - mean) / std with training statistics."""
    if dataset == "ucmerced" and arch in SYNTHETIC_ARCHS:
        return "unit"
    return "standardize"
