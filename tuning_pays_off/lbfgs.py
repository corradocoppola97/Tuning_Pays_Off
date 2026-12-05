"""L-BFGS training (full batch) through tfp.optimizer.lbfgs_minimize.

Adapted from https://gist.github.com/piyueh/712ec7d4540489aad2dcfb80f9a54993 (as in the original study).
"""
import time

import numpy as np


def _function_factory(model, loss, train_x, train_y, legacy_loss=False):
    """Create the `loss, gradient = f(params_1d)` function required by lbfgs_minimize."""
    import tensorflow as tf

    shapes = tf.shape_n(model.trainable_variables)
    n_tensors = len(shapes)
    count, idx, part = 0, [], []
    for i, shape in enumerate(shapes):
        n = int(np.prod(shape.numpy()))
        idx.append(tf.reshape(tf.range(count, count + n, dtype=tf.int32), shape))
        part.extend([i] * n)
        count += n
    part = tf.constant(part)

    @tf.function
    def assign_new_model_parameters(params_1d):
        params = tf.dynamic_partition(params_1d, part, n_tensors)
        for i, (shape, param) in enumerate(zip(shapes, params)):
            model.trainable_variables[i].assign(tf.reshape(param, shape))

    history = []

    @tf.function
    def f(params_1d):
        with tf.GradientTape() as tape:
            assign_new_model_parameters(params_1d)
            pred = model(train_x, training=True)
            # The original study accidentally passed (y_pred, y_true) to the Keras loss.
            loss_value = loss(pred, train_y) if legacy_loss else loss(train_y, pred)
        grads = tape.gradient(loss_value, model.trainable_variables)
        grads = tf.dynamic_stitch(idx, grads)
        tf.py_function(history.append, inp=[loss_value], Tout=[])
        return loss_value, grads

    f.idx = idx
    f.history = history
    f.assign_new_model_parameters = assign_new_model_parameters
    return f


def train_lbfgs(model, x_train, y_train, x_test, y_test, max_iterations: int = 500, legacy_loss: bool = False):
    """Train `model` with L-BFGS. Returns (history, metrics).

    `history` holds the training loss at every function evaluation (the "steps" of Fig. 3).
    legacy_loss=True reproduces an argument-order quirk of the original code: the Keras loss was called
    as loss(y_pred, y_true) instead of loss(y_true, y_pred), so the minimised function was
    -sum(p * log(clip(y))) rather than the cross-entropy of Eq. (1). The curves of Fig. 3 / Table 5 of
    the paper were produced this way (they start at ~15.3 instead of ln(21) = 3.04).
    The run may stop early when the loss becomes non-finite (non-differentiable point).
    """
    import tensorflow as tf
    import tensorflow_probability as tfp

    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    func = _function_factory(model, loss_fn, x_train, y_train, legacy_loss=legacy_loss)
    init_params = tf.dynamic_stitch(func.idx, model.trainable_variables)

    start = time.time()
    results = tfp.optimizer.lbfgs_minimize(value_and_gradients_function=func, initial_position=init_params,
                                           max_iterations=max_iterations)
    elapsed = time.time() - start
    func.assign_new_model_parameters(results.position)

    pred = model.predict(x_test, verbose=0)
    acc = float(np.mean(np.argmax(pred, axis=1) == np.argmax(y_test, axis=1)))
    history = [float(v) for v in func.history]
    metrics = dict(
        final_test_accuracy=acc,
        best_test_accuracy=acc,
        final_train_loss=float(results.objective_value.numpy()),
        initial_loss=history[0] if history else None,
        n_function_evaluations=int(results.num_objective_evaluations.numpy()),
        n_iterations=int(results.num_iterations.numpy()),
        converged=bool(results.converged.numpy()),
        failed=bool(results.failed.numpy()),
        mean_epoch_seconds=elapsed / max(1, len(history)),  # seconds per function evaluation
    )
    return history, metrics
