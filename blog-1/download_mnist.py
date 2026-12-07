"""Download and prepare the MNIST pickle used by the blog-1 scripts.

Produces an uncompressed ``data/MNIST_dataset.pkl`` with the layout the blog
expects::

    ((X_train, y_train), (X_val, y_val), (X_test, y_test))

with ``X`` as ``float32`` arrays of shape ``(n, 784)`` (pixels scaled to 0..1)
and ``y`` as ``int64`` labels. The split is 50,000 train / 10,000 validation /
10,000 test, matching the dataset used in the post.

The data is the canonical MNIST dataset (LeCun et al.), mirrored by Google's
CVDF project:

    https://storage.googleapis.com/cvdf-datasets/mnist/

Usage:
    python blog-1/download_mnist.py
    python blog-1/download_mnist.py --out /tmp/MNIST_dataset.pkl

Citation
--------
@article{lecun2010mnist,
  title={MNIST handwritten digit database},
  author={LeCun, Yann and Cortes, Corinna and Burges, CJ},
  journal={AT&T Labs [Online]. Available: http://yann.lecun.com/exdb/mnist},
  volume={2},
  year={2010}
}
"""
from __future__ import annotations

import argparse
import gzip
import io
import pickle
import struct
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "MNIST_dataset.pkl"


def _fetch(name: str) -> bytes:
    url = BASE_URL + name
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as response:
        return response.read()


def _read_images(blob: bytes) -> np.ndarray:
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as handle:
        raw = handle.read()
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"not an MNIST image file (magic={magic})")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows * cols)


def _read_labels(blob: bytes) -> np.ndarray:
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as handle:
        raw = handle.read()
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"not an MNIST label file (magic={magic})")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).reshape(count)


def build_dataset() -> tuple:
    blobs = {key: _fetch(name) for key, name in FILES.items()}

    train_images = _read_images(blobs["train_images"])
    train_labels = _read_labels(blobs["train_labels"])
    test_images = _read_images(blobs["test_images"])
    test_labels = _read_labels(blobs["test_labels"])

    # The original dataset splits the 60k training images into 50k train + 10k validation.
    def to_inputs(images: np.ndarray) -> np.ndarray:
        return (images.astype(np.float32) / 256.0)

    X_train = to_inputs(train_images[:50000])
    y_train = train_labels[:50000].astype(np.int64)
    X_val = to_inputs(train_images[50000:])
    y_val = train_labels[50000:].astype(np.int64)
    X_test = to_inputs(test_images)
    y_test = test_labels.astype(np.int64)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output pickle path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args()

    print("Preparing MNIST dataset...")
    data = build_dataset()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        pickle.dump(data, handle)

    print(f"\nSaved {args.out}")
    for name, (inputs, labels) in zip(("train", "val", "test"), data):
        print(f"  {name}: X={inputs.shape} y={labels.shape}")


if __name__ == "__main__":
    main()
