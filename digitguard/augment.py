"""Affine augmentation of digit images, implemented with NumPy only."""

from __future__ import annotations

import numpy as np


def affine(
    images: np.ndarray,
    degrees: np.ndarray,
    scale: np.ndarray,
    shift_y: np.ndarray,
    shift_x: np.ndarray,
) -> np.ndarray:
    """Rotate, scale and shift each image about its centre.

    For every output pixel the source position is found with the inverse
    transform and sampled bilinearly. Positions outside the image read as 0.
    """
    count, height, width = images.shape
    centre_y, centre_x = (height - 1) / 2.0, (width - 1) / 2.0
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    angle = np.deg2rad(np.asarray(degrees, dtype=float))[:, None, None]
    zoom = np.asarray(scale, dtype=float)[:, None, None]
    if (zoom <= 0).any():
        raise ValueError("scale must be positive")
    dy = grid_y - centre_y - np.asarray(shift_y, dtype=float)[:, None, None]
    dx = grid_x - centre_x - np.asarray(shift_x, dtype=float)[:, None, None]
    source_y = (np.cos(angle) * dy - np.sin(angle) * dx) / zoom + centre_y
    source_x = (np.sin(angle) * dy + np.cos(angle) * dx) / zoom + centre_x

    low_y, low_x = np.floor(source_y).astype(int), np.floor(source_x).astype(int)
    part_y, part_x = source_y - low_y, source_x - low_x
    rows = np.arange(count)[:, None, None]
    result = np.zeros(images.shape, dtype=np.float64)
    for step_y in (0, 1):
        for step_x in (0, 1):
            y, x = low_y + step_y, low_x + step_x
            inside = (y >= 0) & (y < height) & (x >= 0) & (x < width)
            values = images[rows, np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]
            weight_y = part_y if step_y else 1.0 - part_y
            weight_x = part_x if step_x else 1.0 - part_x
            result += np.where(inside, values, 0.0) * weight_y * weight_x
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def random_affine(
    images: np.ndarray,
    rng: np.random.Generator,
    degrees: float = 12.0,
    scale: float = 0.10,
    shift: int = 2,
) -> np.ndarray:
    """Apply an independent random transform to every image."""
    count = len(images)
    return affine(
        images,
        rng.uniform(-degrees, degrees, count),
        rng.uniform(1.0 - scale, 1.0 + scale, count),
        rng.integers(-shift, shift + 1, count),
        rng.integers(-shift, shift + 1, count),
    )
