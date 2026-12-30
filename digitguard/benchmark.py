"""Run attack/defence grids and summarise them."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .attacks import ATTACKS, poison
from .data import DigitDataset, stratified_sample
from .defenses import DEFENSES, defend, detection_metrics

FIELDS = [
    "attack",
    "budget",
    "defense",
    "seed",
    "accuracy",
    "flagged_rate",
    "precision",
    "recall",
    "f1",
    "seconds",
]


def _cases(attacks: Iterable[str], budgets: Iterable[float]):
    yield "clean", 0.0
    for attack in attacks:
        for budget in budgets:
            if budget > 0:
                yield attack, budget


def run_benchmark(
    train: DigitDataset,
    test: DigitDataset,
    attacks: Iterable[str] | None = None,
    defenses: Iterable[str] | None = None,
    budgets: Iterable[float] = (0.1, 0.2, 0.3, 0.4),
    seeds: Iterable[int] = (0, 1, 2),
    train_size: int = 10_000,
    progress: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Evaluate every combination on the untouched test set.

    For one seed, all defences receive exactly the same poisoned samples.
    """
    attacks = list(ATTACKS) if attacks is None else list(attacks)
    defenses = list(DEFENSES) if defenses is None else list(defenses)
    budgets = list(budgets)
    rows = []
    for seed in seeds:
        size = min(train_size, len(train))
        sample = stratified_sample(train, size, np.random.default_rng(seed))
        for attack, budget in _cases(attacks, budgets):
            name = attacks[0] if attack == "clean" else attack
            result = poison(sample, name, budget, seed=seed)
            for defense in defenses:
                started = time.perf_counter()
                outcome = defend(result.dataset, defense, seed=seed)
                row = {
                    "attack": attack,
                    "budget": budget,
                    "defense": defense,
                    "seed": seed,
                    "accuracy": outcome.model.score(test.flat, test.labels),
                    "flagged_rate": float(outcome.flagged.mean()),
                    **detection_metrics(outcome.flagged, result.modified),
                    "seconds": time.perf_counter() - started,
                }
                rows.append(row)
                if progress:
                    progress(row)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Average over seeds, with the sample standard deviation of accuracy."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["attack"], row["budget"], row["defense"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (attack, budget, defense), members in groups.items():
        accuracy = np.array([m["accuracy"] for m in members])
        entry = {
            "attack": attack,
            "budget": budget,
            "defense": defense,
            "runs": len(members),
            "accuracy_mean": float(accuracy.mean()),
            "accuracy_std": float(accuracy.std(ddof=1)) if len(members) > 1 else 0.0,
        }
        for field in ("flagged_rate", "precision", "recall", "f1", "seconds"):
            entry[field] = float(np.mean([m[field] for m in members]))
        summary.append(entry)
    return summary


def write_results(rows: list[dict], folder: str | Path) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / "results.csv"
    with open(raw, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = folder / "summary.json"
    summary.write_text(json.dumps(aggregate(rows), indent=2), encoding="utf-8")
    return [raw, summary]


def plot_results(rows: list[dict], path: str | Path) -> Path:
    """Draw accuracy against budget, one panel per attack (needs matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = aggregate(rows)
    attacks = [a for a in dict.fromkeys(e["attack"] for e in summary) if a != "clean"]
    defenses = list(dict.fromkeys(e["defense"] for e in summary))
    if not attacks:
        raise ValueError("nothing to plot: the results contain no attack")
    colours = ["#6b7280", "#d97706", "#7c3aed", "#0f766e"]
    markers = ["x", "s", "^", "o"]
    columns = min(2, len(attacks))
    lines = -(-len(attacks) // columns)
    figure, axes = plt.subplots(
        lines, columns, figsize=(4.2 * columns, 3.1 * lines), sharey=True, squeeze=False
    )
    for axis in axes.flat[len(attacks) :]:
        axis.set_visible(False)
    for axis, attack in zip(axes.flat, attacks):
        for number, defense in enumerate(defenses):
            points = sorted(
                (e["budget"], e["accuracy_mean"], e["accuracy_std"])
                for e in summary
                if e["defense"] == defense and e["attack"] in ("clean", attack)
            )
            x, mean, std = np.array(points).T
            axis.errorbar(
                x * 100,
                mean * 100,
                yerr=std * 100,
                label=defense,
                color=colours[number % 4],
                marker=markers[number % 4],
                markersize=5,
                linewidth=1.8,
                capsize=2,
            )
        axis.set_title(attack)
        axis.set_xlabel("Modified training samples (%)")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    for line in axes:
        line[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path
