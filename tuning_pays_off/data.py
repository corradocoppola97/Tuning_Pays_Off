"""Dataset loading: UC Merced (TFDS), CIFAR10 and CIFAR100 (Keras)."""
import io
import os
import urllib.request
from pathlib import Path

import numpy as np

from .config import DATASETS

UCM_TRAIN_FRACTION = 0.7  # 70/30 train/test split
UCM_SPLIT_SEED = 0        # seed of the fixed shuffle used with the parquet source

# The original host of UC Merced (used by TFDS) is no longer reliably reachable. A public
# Hugging Face mirror of the very same 2100 images (21 classes x 100) can be used instead.
UCM_MIRROR_URL = "https://huggingface.co/datasets/blanchon/UC_Merced/resolve/main/data/train-00000-of-00001.parquet"
UCM_MIRROR_ROWS = 2100


def ucmerced_parquet_path(data_dir: str) -> Path:
    return Path(data_dir) / "ucmerced_mirror" / "train.parquet"


def resolve_ucmerced_source(data_dir: str) -> str:
    """'tfds' or 'parquet'. Controlled by $TUNING_PAYS_OFF_UCMERCED_SOURCE = auto | tfds | parquet (default auto:
    parquet if the mirror file has been downloaded, TFDS otherwise)."""
    choice = os.environ.get("TUNING_PAYS_OFF_UCMERCED_SOURCE", "auto")
    if choice == "auto":
        return "parquet" if ucmerced_parquet_path(data_dir).exists() else "tfds"
    if choice not in ("tfds", "parquet"):
        raise ValueError(f"TUNING_PAYS_OFF_UCMERCED_SOURCE must be auto|tfds|parquet, got {choice}")
    return choice


def download_ucmerced_mirror(data_dir: str) -> Path:
    """Download the Hugging Face mirror (about 416 MB) and check that it holds 2100 images."""
    dest = ucmerced_parquet_path(data_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        print(f"Downloading {UCM_MIRROR_URL}")
        urllib.request.urlretrieve(UCM_MIRROR_URL, tmp)
        tmp.rename(dest)
    import pyarrow.parquet as pq

    n = pq.read_metadata(dest).num_rows
    if n != UCM_MIRROR_ROWS:
        raise RuntimeError(f"Unexpected number of images in {dest}: {n} (expected {UCM_MIRROR_ROWS})")
    return dest


def _load_ucmerced_parquet(data_dir: str):
    """UC Merced from the parquet mirror; deterministic seeded shuffle, then 70/30 split."""
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(ucmerced_parquet_path(data_dir))
    h, w, _ = DATASETS["ucmerced"]["shape"]
    xs = []
    for rec in table.column("image").to_pylist():
        im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
        if im.size != (w, h):  # a few source images are slightly smaller / larger
            im = im.resize((w, h), Image.BICUBIC)
        xs.append(np.asarray(im, dtype="float32"))
    x = np.stack(xs)
    y = np.asarray(table.column("label").to_pylist(), dtype="int64")
    order = np.random.RandomState(UCM_SPLIT_SEED).permutation(len(x))
    x, y = x[order], y[order]
    split = int(len(x) * UCM_TRAIN_FRACTION)
    return (x[:split], y[:split]), (x[split:], y[split:])


def _load_ucmerced(data_dir: str):
    if resolve_ucmerced_source(data_dir) == "parquet":
        return _load_ucmerced_parquet(data_dir)
    import tensorflow_datasets as tfds

    ds, info = tfds.load("uc_merced", split="train", data_dir=data_dir, download=True,
                         as_supervised=True, with_info=True, shuffle_files=False)
    xs, ys = [], []
    for image, label in tfds.as_numpy(ds):
        if image.shape != tuple(DATASETS["ucmerced"]["shape"]):  # a few source images are not 256x256
            import tensorflow as tf
            image = tf.image.resize(image, DATASETS["ucmerced"]["shape"][:2], antialias=True).numpy()
        xs.append(image)
        ys.append(label)
    x = np.stack(xs).astype("float32")
    y = np.asarray(ys, dtype="int64")
    split = int(len(x) * UCM_TRAIN_FRACTION)
    return (x[:split], y[:split]), (x[split:], y[split:])


def _load_cifar(name: str):
    import tensorflow as tf

    mod = tf.keras.datasets.cifar10 if name == "cifar10" else tf.keras.datasets.cifar100
    (x_tr, y_tr), (x_te, y_te) = mod.load_data()
    return (x_tr.astype("float32"), y_tr.reshape(-1)), (x_te.astype("float32"), y_te.reshape(-1))


def load_dataset(name: str, normalization: str, data_dir: str = "data", smoke: bool = False):
    """Return (x_train, y_train, x_test, y_test); labels one-hot encoded, images float32.

    normalization: 'unit' (x / 255) or 'standardize' ((x - mean) / std, training statistics).
    smoke: keep only a tiny subset (for pipeline tests).
    """
    import tensorflow as tf

    if name == "ucmerced":
        (x_tr, y_tr), (x_te, y_te) = _load_ucmerced(data_dir)
    else:
        (x_tr, y_tr), (x_te, y_te) = _load_cifar(name)
    if smoke:
        x_tr, y_tr, x_te, y_te = x_tr[:256], y_tr[:256], x_te[:128], y_te[:128]

    if normalization == "unit":
        x_tr, x_te = x_tr / 255.0, x_te / 255.0
    elif normalization == "standardize":
        mean, std = x_tr.mean(), x_tr.std()
        x_tr, x_te = (x_tr - mean) / std, (x_te - mean) / std
    else:
        raise ValueError(normalization)

    n_cls = DATASETS[name]["classes"]
    y_tr = tf.keras.utils.to_categorical(y_tr, n_cls)
    y_te = tf.keras.utils.to_categorical(y_te, n_cls)
    return x_tr.astype("float32"), y_tr, x_te.astype("float32"), y_te
