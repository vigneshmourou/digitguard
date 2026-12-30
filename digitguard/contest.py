"""Fixed-label defence track, scored by recovery rate.

This track covers settings in which the defender may not touch the labels: the
output must contain exactly ``(1 + copies) * n`` samples whose labels repeat the
input labels. A suspicious *image* can still be replaced by a trusted image of
the class that its label names, which turns a poisoned pair into a valid one.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .attacks import ATTACKS, poison
from .audit import neighbour_votes, pca_project
from .augment import random_affine
from .data import NUM_CLASSES, DigitDataset, stratified_sample
from .model import MLPClassifier


@dataclass
class LockedResult:
    dataset: DigitDataset
    replaced: np.ndarray  # boolean mask over the original samples


def shrunken_classes(labels: np.ndarray, ratio: float = 0.85) -> np.ndarray:
    """Mark classes that are much smaller than the median class.

    A concentrated flip a -> b drains class a. Its remaining samples are then
    surrounded by images of a that carry label b, so neighbours outvote them
    although they are correct. Such classes are protected from replacement.
    """
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    present = counts > 0
    return present & (counts < ratio * np.median(counts[present]))


def find_suspects(dataset: DigitDataset, passes: int = 3, k: int = 10) -> np.ndarray:
    """Repeat the neighbour vote, each time without the previous suspects."""
    labels = dataset.labels
    space = pca_project(dataset.flat)
    protected = shrunken_classes(labels)[labels]
    suspects = np.zeros(len(labels), dtype=bool)
    for _ in range(passes):
        votes = neighbour_votes(space, labels, ~suspects, k=k)
        updated = (votes.argmax(axis=1) != labels) & ~protected
        if np.array_equal(updated, suspects) or (~updated).sum() < 2:
            break
        suspects = updated
    return suspects


def label_locked_defense(
    dataset: DigitDataset, seed: int = 0, copies: int = 1, passes: int = 3
) -> LockedResult:
    """Replace suspicious images, then append affine-augmented copies."""
    if copies < 0:
        raise ValueError("copies must not be negative")
    rng = np.random.default_rng(seed)
    labels = dataset.labels
    suspects = find_suspects(dataset, passes=passes)
    replaced = np.zeros(len(labels), dtype=bool)
    images = dataset.images.copy()
    for cls in range(NUM_CLASSES):
        members = labels == cls
        donors = np.flatnonzero(members & ~suspects)
        targets = np.flatnonzero(members & suspects)
        if len(donors) and len(targets):
            images[targets] = dataset.images[rng.choice(donors, len(targets))]
            replaced[targets] = True
    blocks = [images] + [random_affine(images, rng) for _ in range(copies)]
    output = DigitDataset(np.concatenate(blocks), np.tile(labels, 1 + copies))
    return LockedResult(output, replaced)


def shift_only(dataset: DigitDataset, seed: int = 0) -> LockedResult:
    """Reference: no detection, one copy shifted by up to two pixels."""
    rng = np.random.default_rng(seed)
    moved = random_affine(dataset.images, rng, degrees=0.0, scale=0.0)
    output = DigitDataset(
        np.concatenate([dataset.images, moved]), np.tile(dataset.labels, 2)
    )
    return LockedResult(output, np.zeros(len(dataset), dtype=bool))


def recovery_rate(clean: float, attacked: float, defended: float) -> float | None:
    """Share of the lost accuracy that was regained, limited to [0, 1].

    Returns ``None`` when the attack caused no loss, as the ratio is undefined.
    """
    if clean <= attacked:
        return None
    return float(np.clip((defended - attacked) / (clean - attacked), 0.0, 1.0))


def run_contest(
    train: DigitDataset,
    test: DigitDataset,
    budget: float = 0.05,
    seeds: Iterable[int] = (0, 1, 2, 3, 4),
    train_size: int | None = None,
    test_size: int | None = None,
    epochs: int = 12,
) -> list[dict]:
    """Score both fixed-label defences against every attack."""
    strategies = {"shift_only": shift_only, "label_locked": label_locked_defense}
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        base = stratified_sample(train, train_size or len(train), rng)
        held = stratified_sample(test, test_size or len(test), rng)

        def accuracy(dataset: DigitDataset, held=held, seed=seed) -> float:
            model = MLPClassifier(hidden=(256, 128), epochs=epochs, seed=seed)
            model.fit(dataset.flat, dataset.labels)
            return model.score(held.flat, held.labels)

        clean = accuracy(base)
        for attack in ATTACKS:
            poisoned = poison(base, attack, budget, seed=seed).dataset
            attacked = accuracy(poisoned)
            for name, strategy in strategies.items():
                defended = accuracy(strategy(poisoned, seed).dataset)
                rows.append(
                    {
                        "attack": attack,
                        "defense": name,
                        "seed": seed,
                        "clean": clean,
                        "attacked": attacked,
                        "defended": defended,
                        "recovery_rate": recovery_rate(clean, attacked, defended),
                    }
                )
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Mean accuracies and number of runs with accuracy back to clean level."""
    summary = []
    for attack, defense in dict.fromkeys((r["attack"], r["defense"]) for r in rows):
        group = [r for r in rows if (r["attack"], r["defense"]) == (attack, defense)]
        entry = {"attack": attack, "defense": defense, "runs": len(group)}
        for field in ("clean", "attacked", "defended"):
            entry[field] = float(np.mean([r[field] for r in group]))
        entry["full_recoveries"] = sum(r["defended"] >= r["clean"] for r in group)
        summary.append(entry)
    return summary


def write_contest(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
