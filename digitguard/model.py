"""A small NumPy neural network with sample weights and a robust loss.

The network is written from scratch so that DigitGuard needs neither PyTorch
nor scikit-learn, and so that the defences can control the per-sample weight
and the loss function directly.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .data import NUM_CLASSES


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class MLPClassifier:
    """ReLU network with one or more hidden layers, trained with Adam.

    ``loss="ce"`` is weighted cross-entropy. ``loss="gce"`` is the generalised
    cross-entropy ``(1 - p_y ** q) / q``, whose gradient is the cross-entropy
    gradient multiplied by ``p_y ** q``: samples whose label the model finds
    implausible therefore pull less on the weights.
    """

    def __init__(
        self,
        hidden: int | tuple[int, ...] = 128,
        epochs: int = 12,
        batch_size: int = 128,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-4,
        loss: str = "ce",
        q: float = 0.7,
        seed: int = 0,
    ) -> None:
        if loss not in ("ce", "gce"):
            raise ValueError(f"unknown loss: {loss}")
        if not 0.0 < q <= 1.0:
            raise ValueError("q must be in (0, 1]")
        self.hidden = (hidden,) if isinstance(hidden, int) else tuple(hidden)
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.loss = loss
        self.q = q
        self.seed = seed
        self.params: list[np.ndarray] = []

    def _initialise(self, features: int, rng: np.random.Generator) -> None:
        sizes = (features, *self.hidden, NUM_CLASSES)
        self.params = []
        for layer, (rows, columns) in enumerate(pairwise(sizes)):
            gain = 1.0 if layer == len(self.hidden) else 2.0
            weights = rng.normal(0.0, np.sqrt(gain / rows), (rows, columns))
            self.params += [
                weights.astype(np.float32),
                np.zeros(columns, dtype=np.float32),
            ]
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._step = 0

    def _forward(self, x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Return the input of every layer and the output probabilities."""
        inputs = [x]
        for layer in range(len(self.hidden)):
            weights, bias = self.params[2 * layer : 2 * layer + 2]
            inputs.append(np.maximum(inputs[-1] @ weights + bias, 0.0))
        return inputs, softmax(inputs[-1] @ self.params[-2] + self.params[-1])

    def _gradients(
        self, x: np.ndarray, y: np.ndarray, weight: np.ndarray
    ) -> list[np.ndarray]:
        inputs, probs = self._forward(x)
        rows = np.arange(len(y))
        scale = weight / max(float(weight.sum()), 1e-8)
        if self.loss == "gce":
            scale = scale * probs[rows, y] ** self.q
        delta = probs.copy()
        delta[rows, y] -= 1.0
        delta *= scale[:, None]
        grads: list[np.ndarray] = []
        for layer in range(len(self.hidden), -1, -1):
            weights = self.params[2 * layer]
            decay = self.weight_decay * weights
            grads = [inputs[layer].T @ delta + decay, delta.sum(axis=0), *grads]
            if layer:
                delta = (delta @ weights.T) * (inputs[layer] > 0)
        return grads

    def _adam(self, grads: list[np.ndarray]) -> None:
        self._step += 1
        beta1, beta2 = 0.9, 0.999
        rate = (
            self.learning_rate
            * np.sqrt(1.0 - beta2**self._step)
            / (1.0 - beta1**self._step)
        )
        for param, grad, m, v in zip(self.params, grads, self._m, self._v):
            m *= beta1
            m += (1.0 - beta1) * grad
            v *= beta2
            v += (1.0 - beta2) * grad * grad
            param -= (rate * m / (np.sqrt(v) + 1e-8)).astype(np.float32)

    def fit(
        self, x: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None
    ) -> MLPClassifier:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if len(x) != len(y) or len(x) == 0:
            raise ValueError("x and y must be non-empty and have the same length")
        if weight is None:
            weight = np.ones(len(y), dtype=np.float32)
        weight = np.asarray(weight, dtype=np.float32)
        if weight.shape != y.shape or weight.min() < 0 or weight.sum() == 0:
            raise ValueError("weights must be non-negative and not all zero")
        keep = np.flatnonzero(weight > 0)
        rng = np.random.default_rng(self.seed)
        self._initialise(x.shape[1], rng)
        for _ in range(self.epochs):
            order = rng.permutation(keep)
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                self._adam(self._gradients(x[batch], y[batch], weight[batch]))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self.params:
            raise RuntimeError("the model has not been trained")
        x = np.asarray(x, dtype=np.float32)
        chunks = [self._forward(x[i : i + 4096])[1] for i in range(0, len(x), 4096)]
        return np.concatenate(chunks)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(x) == y).mean())


def out_of_fold_proba(
    x: np.ndarray,
    y: np.ndarray,
    trusted: np.ndarray | None = None,
    folds: int = 5,
    seed: int = 0,
    **model_args,
) -> np.ndarray:
    """Predict every sample with a model that never saw that sample.

    A network can memorise a wrong label, so in-sample predictions would hide
    the poisoned samples that the audit is looking for. When ``trusted`` is
    given, models are fitted on trusted samples only but still predict all.
    """
    if not 2 <= folds <= len(y):
        raise ValueError("folds must be between 2 and the number of samples")
    if trusted is None:
        trusted = np.ones(len(y), dtype=bool)
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(len(y)), folds)
    proba = np.zeros((len(y), NUM_CLASSES), dtype=np.float32)
    for number, held_out in enumerate(parts):
        train = np.concatenate([p for i, p in enumerate(parts) if i != number])
        if trusted[train].any():
            train = train[trusted[train]]
        model = MLPClassifier(seed=seed + number, **model_args)
        proba[held_out] = model.fit(x[train], y[train]).predict_proba(x[held_out])
    return proba
