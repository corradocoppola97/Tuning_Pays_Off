"""Execution of a single `Run`: train, log, and write the result files.

Output layout (one directory per run, named by `Run.key`):
    config.json    the full run description + software versions
    history.csv    per-epoch metrics (loss, accuracy, val_loss, val_accuracy, epoch_seconds);
                   for L-BFGS: the training loss at every function evaluation
    metrics.json   summary used by the analysis (written last; marks the run as complete)

"Test accuracy" in the paper is the best-epoch accuracy on the test set (max val_accuracy), where
the test set doubles as validation set. We store it as `best_test_accuracy` and also record the
last-epoch accuracy (`final_test_accuracy`).
"""
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AUGMENTATION, normalization_for
from .runs import Run


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def _software_versions() -> dict:
    import tensorflow as tf

    v = {"python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__}
    try:
        import tensorflow_probability as tfp
        v["tensorflow_probability"] = tfp.__version__
    except Exception:  # pragma: no cover
        pass
    v["gpus"] = [d.name for d in tf.config.list_physical_devices("GPU")]
    return v


def run_dir(results_dir, run: Run, smoke: bool = False) -> Path:
    return Path(results_dir) / ("smoke" if smoke else "runs") / run.key


def is_done(results_dir, run: Run, smoke: bool = False) -> bool:
    return (run_dir(results_dir, run, smoke) / "metrics.json").exists()


def execute(run: Run, data_dir: str = "data", results_dir: str = "results", smoke: bool = False,
            force: bool = False, verbose: int = 2) -> dict:
    """Train `run` and write its result files. Returns the metrics dictionary."""
    out = run_dir(results_dir, run, smoke)
    if is_done(results_dir, run, smoke) and not force:
        print(f"[skip] {run.key}")
        return json.loads((out / "metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    from .data import load_dataset

    epochs = run.epochs
    if smoke:
        epochs = 3 if run.optimizer == "LBFGS" else 1
    extra = {}
    if run.dataset == "ucmerced":
        from .data import resolve_ucmerced_source
        extra["ucmerced_source"] = resolve_ucmerced_source(data_dir)
    (out / "config.json").write_text(json.dumps(
        {**run.to_dict(), "smoke": smoke, "effective_epochs": epochs, **extra,
         "software": _software_versions()}, indent=2))
    print(f"[run ] {run.key}")

    seed_everything(run.seed)
    x_tr, y_tr, x_te, y_te = load_dataset(run.dataset, normalization_for(run.dataset, run.arch), data_dir, smoke)

    if run.optimizer == "LBFGS":
        metrics = _train_lbfgs(run, out, x_tr, y_tr, x_te, y_te, epochs)
    else:
        metrics = _train_keras(run, out, x_tr, y_tr, x_te, y_te, epochs, verbose)

    metrics["smoke"] = smoke
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[done] {run.key}  best_acc={metrics['best_test_accuracy']:.4f}")
    return metrics


def _train_keras(run: Run, out: Path, x_tr, y_tr, x_te, y_te, epochs: int, verbose: int) -> dict:
    import tensorflow as tf

    from .models import build_model
    from .optimizers import make_optimizer

    model = build_model(run.arch, run.dataset, run.seed, run.init)
    model.compile(loss="categorical_crossentropy", optimizer=make_optimizer(run.optimizer, run.hparams),
                  metrics=["accuracy"])
    initial_loss = float(model.evaluate(x_tr, y_tr, batch_size=256, verbose=0)[0])

    class EpochTimer(tf.keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.times = []

        def on_epoch_begin(self, epoch, logs=None):
            self._t = time.time()

        def on_epoch_end(self, epoch, logs=None):
            self.times.append(time.time() - self._t)

    timer = EpochTimer()
    val = (x_te, y_te)
    if run.augmentation:
        from tensorflow.keras.preprocessing.image import ImageDataGenerator

        gen = ImageDataGenerator(**AUGMENTATION[run.dataset])
        flow = gen.flow(x_tr, y_tr, batch_size=run.batch_size, shuffle=True, seed=run.seed)
        history = model.fit(flow, epochs=epochs, steps_per_epoch=math.ceil(len(x_tr) / run.batch_size),
                            validation_data=val, callbacks=[timer], verbose=verbose)
    else:
        history = model.fit(x_tr, y_tr, batch_size=run.batch_size, epochs=epochs, shuffle=True,
                            validation_data=val, callbacks=[timer], verbose=verbose)

    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", range(1, len(hist) + 1))
    hist["epoch_seconds"] = timer.times
    hist.to_csv(out / "history.csv", index=False)

    val_acc = hist["val_accuracy"].to_numpy()
    return dict(
        best_test_accuracy=float(val_acc.max()),
        best_epoch=int(val_acc.argmax() + 1),
        final_test_accuracy=float(val_acc[-1]),
        final_train_loss=float(hist["loss"].iloc[-1]),
        initial_loss=initial_loss,
        mean_epoch_seconds=float(np.mean(timer.times)),
        n_params=int(model.count_params()),
    )


def _train_lbfgs(run: Run, out: Path, x_tr, y_tr, x_te, y_te, max_iterations: int) -> dict:
    import tensorflow as tf

    from .lbfgs import train_lbfgs
    from .models import build_model

    mode = run.lbfgs_mode.split("-")[0]
    legacy_loss = run.lbfgs_mode.endswith("-legacyloss")
    # Full-batch L-BFGS does not fit on a GPU (Sect. 7): run on CPU.
    with tf.device("/CPU:0"):
        model = build_model("baseline", run.dataset, run.seed, run.init, mode=mode)
        history, metrics = train_lbfgs(model, x_tr, y_tr, x_te, y_te, max_iterations, legacy_loss=legacy_loss)
    pd.DataFrame({"step": range(len(history)), "loss": history}).to_csv(out / "history.csv", index=False)
    metrics["n_params"] = int(model.count_params())
    return metrics
