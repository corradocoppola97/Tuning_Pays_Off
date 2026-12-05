"""Construction of the Keras optimizers from hyperparameter dictionaries."""

_CLASS_NAMES = {"SGD": "SGD", "Adam": "Adam", "Adamax": "Adamax", "Nadam": "Nadam", "RMSprop": "RMSprop",
                "Adadelta": "Adadelta", "Adagrad": "Adagrad", "FTRL": "Ftrl"}


def make_optimizer(name: str, hparams: dict):
    """tf.keras optimizer `name` configured with `hparams`.

    The study targets TF 2.8-2.10 where `tf.keras.optimizers.X` is the classic implementation.
    On newer TensorFlow the equivalent classes live in `tf.keras.optimizers.legacy`.
    """
    import tensorflow as tf

    cls_name = _CLASS_NAMES[name]
    namespace = tf.keras.optimizers
    if hasattr(namespace, "legacy") and hasattr(namespace.legacy, cls_name):
        namespace = namespace.legacy
    return getattr(namespace, cls_name)(**hparams)
