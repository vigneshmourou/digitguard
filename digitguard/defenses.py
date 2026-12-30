"""Training-time defences behind one common interface.

Each defence receives only the possibly poisoned dataset. None of them is told
the attack, the budget or which samples were modified.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .audit import (
    DROP,
    KEEP,
    AuditReport,
    apply_actions,
    audit_dataset,
    neighbour_votes,
    pca_project,
)
from .data import DigitDataset
from .model import MLPClassifier


@dataclass
class DefenseResult:
    model: MLPClassifier
    flagged: np.ndarray  # boolean mask over the input samples
    report: AuditReport | None = None


def no_defense(dataset: DigitDataset, seed: int) -> DefenseResult:
    """Baseline: ordinary training on whatever was supplied."""
    model = MLPClassifier(seed=seed).fit(dataset.flat, dataset.labels)
    return DefenseResult(model, np.zeros(len(dataset), dtype=bool))


def knn_filter(dataset: DigitDataset, seed: int) -> DefenseResult:
    """Drop samples whose label differs from the majority of their neighbours."""
    votes = neighbour_votes(pca_project(dataset.flat), dataset.labels)
    flagged = votes.argmax(axis=1) != dataset.labels
    keep = ~flagged
    if not keep.any():
        keep[:] = True
    model = MLPClassifier(seed=seed).fit(dataset.flat[keep], dataset.labels[keep])
    return DefenseResult(model, flagged)


def robust_loss(dataset: DigitDataset, seed: int) -> DefenseResult:
    """Keep all samples but train with generalised cross-entropy."""
    model = MLPClassifier(loss="gce", seed=seed).fit(dataset.flat, dataset.labels)
    return DefenseResult(model, np.zeros(len(dataset), dtype=bool))


def audit_repair(
    dataset: DigitDataset, seed: int, report: AuditReport | None = None
) -> DefenseResult:
    """DigitGuard pipeline: audit, repair, then train with the robust loss.

    Repaired labels are less certain than untouched ones, so their weight is
    the mean support that the two audit views give to the new label.
    """
    if report is None:
        report = audit_dataset(dataset, seed=seed)
    repaired, kept = apply_actions(dataset, report.action, report.suggested)
    support = 0.5 * (report.proba + report.votes)[kept, repaired.labels]
    weight = np.where(report.action[kept] == KEEP, 1.0, support)
    model = MLPClassifier(loss="gce", seed=seed)
    model.fit(repaired.flat, repaired.labels, weight)
    return DefenseResult(model, report.flagged, report)


DEFENSES: dict[str, Callable] = {
    "none": no_defense,
    "knn_filter": knn_filter,
    "robust_loss": robust_loss,
    "audit_repair": audit_repair,
}


def defend(dataset: DigitDataset, defense: str, seed: int = 0) -> DefenseResult:
    """Train a model with one named defence."""
    if defense not in DEFENSES:
        raise ValueError(f"unknown defence {defense!r}; choose from {sorted(DEFENSES)}")
    return DEFENSES[defense](dataset, seed)


def detection_metrics(flagged: np.ndarray, modified: np.ndarray) -> dict:
    """Precision, recall and F1 of the flagged samples against ground truth."""
    hits = int((flagged & modified).sum())
    precision = hits / int(flagged.sum()) if flagged.any() else 0.0
    recall = hits / int(modified.sum()) if modified.any() else 0.0
    total = precision + recall
    f1 = 2.0 * precision * recall / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


__all__ = [
    "DEFENSES",
    "DROP",
    "DefenseResult",
    "defend",
    "detection_metrics",
]
