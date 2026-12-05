"""Keras model construction from the architecture descriptions of `arch.py`."""
from .arch import PRETRAINED_HEAD, synthetic_layers
from .config import DATASETS, MAIN_INIT


def _initializer(init: str, seed: int):
    import tensorflow as tf

    if init == "glorot_uniform":
        return tf.keras.initializers.GlorotUniform(seed=seed)
    if init == "lecun_normal":
        return tf.keras.initializers.LecunNormal(seed=seed)
    raise ValueError(init)


def build_model(arch: str, dataset: str, seed: int, init: str = MAIN_INIT,
                mode: str = "standard", fc_units=None):
    """Build the network `arch` for `dataset`.

    Synthetic networks use the weight initialiser `init` (seeded) for all hidden layers.
    ResNet50 / MobileNetV2 start from ImageNet weights; only the new dense head is initialised
    with `init`.
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    shape, n_cls = DATASETS[dataset]["shape"], DATASETS[dataset]["classes"]
    tf.random.set_seed(seed)

    if arch in ("resnet50", "mobilenetv2"):
        app = tf.keras.applications
        backbone_cls = app.ResNet50 if arch == "resnet50" else app.MobileNetV2
        backbone = backbone_cls(include_top=False, weights="imagenet", input_shape=shape)
        for layer in backbone.layers:
            layer.trainable = True
        # Global average pooling == the legacy AveragePooling2D((8, 8)) on the 8x8 feature map of
        # 256x256 inputs, and also works for the 1x1 feature map of 32x32 inputs.
        x = layers.GlobalAveragePooling2D()(backbone.output)
        for units in PRETRAINED_HEAD:
            x = layers.Dense(units, activation="relu", kernel_initializer=_initializer(init, seed))(x)
        out = layers.Dense(n_cls, activation="softmax", kernel_initializer=_initializer(init, seed))(x)
        return tf.keras.Model(backbone.input, out, name=arch)

    spec = synthetic_layers(arch, dataset, shape, n_cls, mode=mode, fc_units=fc_units)
    inputs = layers.Input(shape=shape)
    x = inputs
    for l in spec:
        t = l["type"]
        if t == "conv":
            x = layers.Conv2D(l["filters"], l["kernel"], strides=l["stride"], padding=l["padding"],
                              kernel_initializer=_initializer(init, seed))(x)
        elif t == "act":
            x = layers.Activation("swish" if l["fn"] == "silu" else l["fn"])(x)
        elif t == "pool":
            x = layers.MaxPooling2D((2, 2), padding="valid")(x)
        elif t == "bn":
            x = layers.BatchNormalization()(x)
        elif t == "dropout":
            x = layers.Dropout(l["rate"])(x)
        elif t == "flatten":
            x = layers.Flatten()(x)
        elif t == "dense":
            # Hidden dense layers use the seeded initialiser; the classification layer keeps the
            # Keras default (as in the legacy code), made deterministic by tf.random.set_seed.
            kwargs = dict(activation=l["act"])
            if l["act"] == "relu":
                kwargs["kernel_initializer"] = _initializer(init, seed)
            x = layers.Dense(l["units"], **kwargs)(x)
        elif t == "softmax":
            x = layers.Activation("softmax")(x)
        else:
            raise ValueError(t)
    return tf.keras.Model(inputs, x, name=f"{arch}_{mode}")
