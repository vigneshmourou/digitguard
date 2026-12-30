"""Loading, validating and saving digit datasets.

Two on-disk formats are supported: the original MNIST IDX format (optionally
gzip-compressed) and a plain ``.npz`` archive holding ``images`` and ``labels``.
Archives are always opened with ``allow_pickle=False`` because a pickled array
in an untrusted dataset could execute code when it is loaded.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049
NUM_CLASSES = 10
MAX_ITEMS = 1_000_000


class DatasetError(ValueError):
    """Raised when a dataset file is malformed or inconsistent."""


@dataclass
class DigitDataset:
    """Images scaled to [0, 1] with shape (n, height, width), and int labels."""

    images: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        self.images = np.asarray(self.images)
        self.labels = np.asarray(self.labels)
        if self.images.ndim != 3:
            raise DatasetError(f"images must have 3 dimensions, got {self.images.ndim}")
        if self.labels.ndim != 1:
            raise DatasetError(f"labels must have 1 dimension, got {self.labels.ndim}")
        if len(self.images) != len(self.labels):
            raise DatasetError(
                f"{len(self.images)} images but {len(self.labels)} labels"
            )
        if len(self.images) == 0:
            raise DatasetError("dataset is empty")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise DatasetError("labels must be integers")
        if self.labels.min() < 0 or self.labels.max() >= NUM_CLASSES:
            raise DatasetError(f"labels must be between 0 and {NUM_CLASSES - 1}")
        if self.images.dtype == np.uint8:
            self.images = self.images.astype(np.float32) / 255.0
        else:
            self.images = self.images.astype(np.float32)
        if not np.isfinite(self.images).all():
            raise DatasetError("images contain NaN or infinite values")
        if self.images.min() < 0.0 or self.images.max() > 1.0:
            raise DatasetError("float images must be scaled to [0, 1]")
        self.labels = self.labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def flat(self) -> np.ndarray:
        """Images as an (n, height * width) matrix."""
        return self.images.reshape(len(self), -1)

    def subset(self, index: np.ndarray) -> DigitDataset:
        return DigitDataset(self.images[index].copy(), self.labels[index].copy())

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=NUM_CLASSES)


def _read_bytes(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read()
    return path.read_bytes()


def read_idx_images(path: str | Path) -> np.ndarray:
    raw = _read_bytes(Path(path))
    if len(raw) < 16:
        raise DatasetError(f"{path}: file too short for an IDX image header")
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != IMAGE_MAGIC:
        raise DatasetError(f"{path}: bad magic number {magic}")
    if count > MAX_ITEMS:
        raise DatasetError(f"{path}: refusing to read {count} items")
    if len(raw) - 16 != count * rows * cols:
        raise DatasetError(f"{path}: size does not match the header")
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)


def read_idx_labels(path: str | Path) -> np.ndarray:
    raw = _read_bytes(Path(path))
    if len(raw) < 8:
        raise DatasetError(f"{path}: file too short for an IDX label header")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != LABEL_MAGIC:
        raise DatasetError(f"{path}: bad magic number {magic}")
    if len(raw) - 8 != count:
        raise DatasetError(f"{path}: size does not match the header")
    return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)


def _find_idx(folder: Path, stem: str) -> Path:
    for name in (stem, f"{stem}.gz"):
        if (folder / name).is_file():
            return folder / name
    raise DatasetError(f"{stem}[.gz] not found in {folder}")


def load_mnist(folder: str | Path) -> tuple[DigitDataset, DigitDataset]:
    """Load the standard MNIST training and test sets from a folder."""
    folder = Path(folder)
    parts = []
    for prefix in ("train", "t10k"):
        images = read_idx_images(_find_idx(folder, f"{prefix}-images-idx3-ubyte"))
        labels = read_idx_labels(_find_idx(folder, f"{prefix}-labels-idx1-ubyte"))
        parts.append(DigitDataset(images, labels))
    return parts[0], parts[1]


def load_dataset(path: str | Path) -> DigitDataset:
    """Load an ``.npz`` file, or the training split of an MNIST folder."""
    path = Path(path)
    if path.is_dir():
        return load_mnist(path)[0]
    if not path.is_file():
        raise DatasetError(f"no such dataset: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "images" not in archive or "labels" not in archive:
                raise DatasetError(f"{path}: needs 'images' and 'labels' arrays")
            return DigitDataset(archive["images"], archive["labels"])
    except DatasetError:
        raise
    except Exception as error:
        raise DatasetError(f"{path}: not a readable .npz dataset ({error})") from error


def save_dataset(dataset: DigitDataset, path: str | Path) -> Path:
    """Write a dataset as a compressed ``.npz`` with 8-bit images."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    images = np.round(dataset.images * 255.0).astype(np.uint8)
    np.savez_compressed(path, images=images, labels=dataset.labels)
    return path


def stratified_sample(
    dataset: DigitDataset, size: int, rng: np.random.Generator
) -> DigitDataset:
    """Draw ``size`` samples while keeping the class proportions."""
    if not 0 < size <= len(dataset):
        raise DatasetError(f"cannot sample {size} items from {len(dataset)}")
    order = rng.permutation(len(dataset))
    exact = dataset.class_counts() * size / len(dataset)
    quota = np.floor(exact).astype(int)
    for cls in np.argsort(-(exact - quota))[: size - quota.sum()]:
        quota[cls] += 1
    picked = [order[dataset.labels[order] == c][: quota[c]] for c in range(NUM_CLASSES)]
    return dataset.subset(rng.permutation(np.concatenate(picked)))
