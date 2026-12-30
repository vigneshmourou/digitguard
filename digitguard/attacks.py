"""Budgeted poisoning attacks used to stress-test a training pipeline.

Every attack modifies at most ``floor(budget * n)`` samples and never adds or
removes any, so the size of a poisoned set reveals nothing. The attacks lower
overall accuracy only; targeted backdoor triggers are deliberately left out.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import NUM_CLASSES, DigitDataset
from .model import MLPClassifier


@dataclass
class PoisonResult:
    """A poisoned dataset with the ground truth needed for evaluation."""

    dataset: DigitDataset
    modified: np.ndarray  # boolean mask of tampered samples
    attack: str
    budget: float

    @property
    def rate(self) -> float:
        return float(self.modified.mean())


def _pick(n: int, count: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(n, size=count, replace=False)


def random_flip(images, labels, count, rng):
    """Replace the label with a different class chosen uniformly at random."""
    index = _pick(len(labels), count, rng)
    shift = rng.integers(1, NUM_CLASSES, size=count)
    labels[index] = (labels[index] + shift) % NUM_CLASSES
    return index


def pair_flip(images, labels, count, rng):
    """Replace label c with c + 1 (mod 10): structured, so harder to average out."""
    index = _pick(len(labels), count, rng)
    labels[index] = (labels[index] + 1) % NUM_CLASSES
    return index


def boundary_flip(images, labels, count, rng):
    """Flip towards the runner-up class of a surrogate model.

    The attacker trains a surrogate on the clean data and gives each chosen
    image the wrong label that the surrogate finds most plausible.
    """
    flat = images.reshape(len(images), -1)
    surrogate = MLPClassifier(epochs=5, seed=int(rng.integers(1 << 31)))
    proba = surrogate.fit(flat, labels).predict_proba(flat)
    proba[np.arange(len(labels)), labels] = -1.0
    runner_up = proba.argmax(axis=1)
    index = _pick(len(labels), count, rng)
    labels[index] = runner_up[index]
    return index


def blend(images, labels, count, rng):
    """Mix in a dominant image of another class and leave the label untouched."""
    index = _pick(len(labels), count, rng)
    original = images.copy()
    for i in index:
        donors = np.flatnonzero(labels != labels[i])
        donor = original[rng.choice(donors)]
        images[i] = np.clip(0.3 * original[i] + 0.7 * donor, 0.0, 1.0)
    return index


ATTACKS: dict[str, Callable] = {
    "random_flip": random_flip,
    "pair_flip": pair_flip,
    "boundary_flip": boundary_flip,
    "blend": blend,
}


def poison(
    dataset: DigitDataset, attack: str, budget: float, seed: int = 0
) -> PoisonResult:
    """Apply one named attack within a modification budget."""
    if attack not in ATTACKS:
        raise ValueError(f"unknown attack {attack!r}; choose from {sorted(ATTACKS)}")
    if not 0.0 <= budget <= 1.0:
        raise ValueError("budget must be between 0 and 1")
    images = dataset.images.copy()
    labels = dataset.labels.copy()
    modified = np.zeros(len(labels), dtype=bool)
    count = int(np.floor(budget * len(labels)))
    if count:
        index = ATTACKS[attack](images, labels, count, np.random.default_rng(seed))
        modified[index] = True
    return PoisonResult(DigitDataset(images, labels), modified, attack, budget)
