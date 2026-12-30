"""Ablation study of the locked-label defence, under the course contest rules.

Setting: 8,000 training and 2,000 test images, at most 5 % modified samples,
labels may not be changed, and the victim is scikit-learn's MLP (256, 128).

    python experiments/locked_label_study.py data/ --seeds 5 -o results/study.csv

Needs scikit-learn in addition to DigitGuard.
"""

from __future__ import annotations

import argparse
import csv
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier

from digitguard.attacks import poison
from digitguard.augment import random_affine
from digitguard.data import DigitDataset, load_mnist, stratified_sample

BUDGET = 0.05
ATTACKS = [
    "clean",
    "random_flip",
    "pair_flip",
    "boundary_flip",
    "blend",
    "flip_9_to_4",
    "flip_3_to_8",
    "flip_4_to_9",
    "flip_7_to_1",
]
# name: (passes, rule 1, rule 2, protection, augmentation)
DEFENCES = {
    "none": (0, False, False, False, None),
    "shift": (0, False, False, False, "shift"),
    "affine": (0, False, False, False, "affine"),
    "repair_only": (3, True, True, True, None),
    "one_pass": (1, True, True, True, "affine"),
    "no_rule_2": (3, True, False, True, "affine"),
    "no_protection": (3, True, True, False, "affine"),
    "full": (3, True, True, True, "affine"),
}


def attack(base: DigitDataset, name: str, seed: int):
    """Return the poisoned set and the mask of modified samples."""
    if name == "clean":
        return base, np.zeros(len(base), dtype=bool)
    if not name.startswith("flip_"):
        result = poison(base, name, BUDGET, seed=seed)
        return result.dataset, result.modified
    source, target = int(name[5]), int(name[-1])
    rng = np.random.default_rng(seed)
    members = np.flatnonzero(base.labels == source)
    count = min(int(BUDGET * len(base)), len(members))
    labels = base.labels.copy()
    chosen = rng.choice(members, count, replace=False)
    labels[chosen] = target
    mask = np.zeros(len(base), dtype=bool)
    mask[chosen] = True
    return DigitDataset(base.images, labels), mask


def out_of_fold_votes(x, y, rng, k=10, folds=5):
    """Class shares among the k nearest samples outside the sample's own fold."""
    votes = np.zeros((len(y), 10))
    parts = np.array_split(rng.permutation(len(y)), folds)
    for number, held in enumerate(parts):
        rest = np.concatenate([p for i, p in enumerate(parts) if i != number])
        index = NearestNeighbors(n_neighbors=k).fit(x[rest])
        near = y[rest[index.kneighbors(x[held], return_distance=False)]]
        for cls in range(10):
            votes[held, cls] = (near == cls).mean(axis=1)
    return votes


def find_suspects(votes, y, rule1, rule2, protect):
    rows = np.arange(len(y))
    counts = np.bincount(y, minlength=10)
    median = np.median(counts)
    own = votes[rows, y]
    others = votes.copy()
    others[rows, y] = -1.0
    rival = others.max(axis=1)
    suspects = np.zeros(len(y), dtype=bool)
    if rule1:  # the neighbours clearly prefer another class
        suspects |= (own < 0.3) & (rival > own)
        if protect:
            suspects &= ~(counts < 0.85 * median)[y]
    if rule2:  # an oversized class received samples from elsewhere
        suspects |= (counts > 1.15 * median)[y] & (rival >= 0.3)
    return suspects


def defend(data: DigitDataset, name: str, seed: int):
    passes, rule1, rule2, protect, augmentation = DEFENCES[name]
    rng = np.random.default_rng(seed)
    images, labels = data.images.copy(), data.labels
    touched = np.zeros(len(labels), dtype=bool)
    for _ in range(passes):
        votes = out_of_fold_votes(images.reshape(len(labels), -1), labels, rng)
        suspects = find_suspects(votes, labels, rule1, rule2, protect)
        snapshot = images.copy()
        for cls in range(10):
            targets = np.flatnonzero(suspects & (labels == cls))
            donors = np.flatnonzero(~suspects & (labels == cls))
            if len(targets) and len(donors):
                images[targets] = snapshot[rng.choice(donors, len(targets))]
                touched[targets] = True
    if augmentation is None:
        return images, labels, touched
    limits = {"degrees": 0.0, "scale": 0.0} if augmentation == "shift" else {}
    extra = random_affine(images, rng, **limits)
    return np.concatenate([images, extra]), np.tile(labels, 2), touched


def run(job):
    folder, attack_name, seed, split = job
    warnings.simplefilter("ignore", ConvergenceWarning)
    train, test = load_mnist(folder)
    order = np.random.default_rng(2026).permutation(len(train))
    if split == "dev":  # used for design decisions only
        pool, held = train.subset(order[:20_000]), train.subset(order[20_000:25_000])
    else:
        pool, held = train.subset(order[25_000:]), test
    rng = np.random.default_rng(seed)
    base = stratified_sample(pool, 8_000, rng)
    held = stratified_sample(held, 2_000, rng)
    poisoned, mask = attack(base, attack_name, seed)
    rows = []
    for name in DEFENCES:
        images, labels, touched = defend(poisoned, name, seed)
        assert np.array_equal(labels[: len(base)], poisoned.labels)
        model = MLPClassifier((256, 128), max_iter=30, random_state=seed)
        model.fit(images.reshape(len(images), -1), labels)
        rows.append(
            {
                "attack": attack_name,
                "defence": name,
                "seed": seed,
                "accuracy": model.score(held.flat, held.labels),
                "poisoned": int(mask.sum()),
                "replaced": int(touched.sum()),
                "hits": int((touched & mask).sum()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--split", choices=["dev", "final"], default="final")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("-o", "--output", default="results/study.csv")
    args = parser.parse_args()
    jobs = [
        (args.mnist, name, seed, args.split)
        for seed, name in product(range(args.seeds), ATTACKS)
    ]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        open(path, "w", newline="", encoding="utf-8") as handle,
    ):
        writer = None
        for rows in pool.map(run, jobs):
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            print(rows[0]["seed"], rows[0]["attack"], flush=True)


if __name__ == "__main__":
    main()
