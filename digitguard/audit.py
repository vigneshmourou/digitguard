"""Detect suspicious training samples without knowing the attack.

Two views that fail differently are combined:

* a *neighbour view*: the label distribution of each image's nearest
  neighbours in a PCA space, which needs no trained classifier;
* a *model view*: out-of-fold predictions compared with class-specific
  confidence thresholds, following confident learning.

The neighbour view runs first. The samples it accepts form a provisional
trusted set, and both views are then computed again from that set alone, so
that poisoned samples have less say in the final decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import NUM_CLASSES, DigitDataset
from .model import out_of_fold_proba

KEEP, RELABEL, DROP = "keep", "relabel", "drop"


def pca_project(x: np.ndarray, components: int = 40) -> np.ndarray:
    """Project onto the leading principal components via the covariance matrix."""
    centred = x - x.mean(axis=0)
    covariance = centred.T @ centred / len(x)
    _, vectors = np.linalg.eigh(covariance)
    return centred @ vectors[:, ::-1][:, :components]


def neighbour_votes(
    x: np.ndarray,
    y: np.ndarray,
    trusted: np.ndarray | None = None,
    k: int = 15,
    chunk: int = 1000,
) -> np.ndarray:
    """Return the share of each label among the k nearest other samples.

    Only trusted samples may vote. Every sample receives votes.
    """
    n = len(y)
    voters = np.arange(n) if trusted is None else np.flatnonzero(trusted)
    if len(voters) < 2:
        raise ValueError("at least two voting samples are needed")
    k = min(k, len(voters) - 1)
    squared = (x * x).sum(axis=1)
    votes = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        cross = x[start:stop] @ x[voters].T
        distance = squared[start:stop, None] - 2.0 * cross + squared[voters]
        distance[np.arange(start, stop)[:, None] == voters] = np.inf
        nearest = np.argpartition(distance, k - 1, axis=1)[:, :k]
        labels = y[voters[nearest]]
        for cls in range(NUM_CLASSES):
            votes[start:stop, cls] = (labels == cls).mean(axis=1)
    return votes


def confident_labels(
    proba: np.ndarray, y: np.ndarray, trusted: np.ndarray
) -> np.ndarray:
    """Give each sample its confidently predicted class, or -1 if there is none.

    The threshold of class j is the mean predicted probability of j over the
    trusted samples labelled j. A class counts as confident once it reaches its own
    threshold, which corrects for classes that are systematically harder.
    """
    thresholds = np.full(NUM_CLASSES, np.inf)
    for cls in range(NUM_CLASSES):
        members = trusted & (y == cls)
        if members.any():
            thresholds[cls] = proba[members, cls].mean()
    masked = np.where(proba >= thresholds, proba, -1.0)
    best = masked.argmax(axis=1)
    return np.where(masked.max(axis=1) >= 0.0, best, -1)


@dataclass
class AuditReport:
    """Result of an audit, one entry per training sample."""

    given: np.ndarray
    suggested: np.ndarray
    score: np.ndarray  # suspicion in [0, 1]
    action: np.ndarray  # KEEP, RELABEL or DROP
    proba: np.ndarray
    votes: np.ndarray

    @property
    def flagged(self) -> np.ndarray:
        return self.action != KEEP

    @property
    def flagged_rate(self) -> float:
        return float(self.flagged.mean())

    def ranking(self) -> np.ndarray:
        """Flagged sample indices, most suspicious first."""
        index = np.flatnonzero(self.flagged)
        return index[np.argsort(-self.score[index], kind="stable")]

    def flow(self) -> np.ndarray:
        """Matrix of counts from given label to suggested label (flagged only)."""
        matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        np.add.at(matrix, (self.given[self.flagged], self.suggested[self.flagged]), 1)
        return matrix

    def summary(self) -> dict:
        flow = self.flow()
        np.fill_diagonal(flow, 0)
        pairs = []
        for position in np.argsort(-flow, axis=None)[:5]:
            source, target = np.unravel_index(position, flow.shape)
            if flow[source, target]:
                pairs.append(
                    {
                        "given": int(source),
                        "suggested": int(target),
                        "count": int(flow[source, target]),
                    }
                )
        return {
            "samples": len(self.given),
            "flagged": int(self.flagged.sum()),
            "flagged_rate": round(self.flagged_rate, 4),
            "relabel": int((self.action == RELABEL).sum()),
            "drop": int((self.action == DROP).sum()),
            "top_label_flows": pairs,
        }


def audit_dataset(
    dataset: DigitDataset, folds: int = 5, k: int = 15, seed: int = 0
) -> AuditReport:
    """Score every sample and recommend keep, relabel or drop.

    A sample is relabelled only when both views name the same replacement
    class. When a single view objects, the sample is dropped instead: losing a
    good sample costs less than writing a wrong label into the data.
    """
    x, y = dataset.flat, dataset.labels
    rows = np.arange(len(y))
    space = pca_project(x)

    # Pass 1: provisional trusted set from the neighbour view alone.
    trusted = neighbour_votes(space, y, k=k).argmax(axis=1) == y
    if trusted.sum() < 2 * folds:
        trusted = np.ones(len(y), dtype=bool)

    # Pass 2: both views, informed by trusted samples only.
    votes = neighbour_votes(space, y, trusted, k=k)
    proba = out_of_fold_proba(x, y, trusted, folds=folds, seed=seed)

    neighbour_choice = votes.argmax(axis=1)
    confident = confident_labels(proba, y, trusted)
    neighbours_object = neighbour_choice != y
    model_objects = (confident >= 0) & (confident != y)
    agree = model_objects & neighbours_object & (confident == neighbour_choice)

    action = np.full(len(y), KEEP, dtype=object)
    action[model_objects | neighbours_object] = DROP
    action[agree] = RELABEL
    combined = 0.5 * proba + 0.5 * votes
    suggested = np.where(agree, confident, combined.argmax(axis=1))
    score = 1.0 - combined[rows, y]
    return AuditReport(y.copy(), suggested, score, action, proba, votes)


def apply_actions(dataset: DigitDataset, action: np.ndarray, suggested: np.ndarray):
    """Return the repaired dataset and the indices of the samples it kept."""
    kept = np.flatnonzero(action != DROP)
    if len(kept) == 0:
        raise ValueError("every sample would be dropped")
    labels = np.where(action == RELABEL, suggested, dataset.labels)
    repaired = DigitDataset(dataset.images[kept].copy(), labels[kept])
    return repaired, kept
