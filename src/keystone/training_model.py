"""Small classifiers trained on the CLIP embeddings Keystone already computes.

The image encoder stays frozen. Each trained model is a class-balanced softmax
over centred embeddings plus a familiarity check, so it learns from a handful of
examples in about a second on a CPU and needs no extra weights or libraries.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Classes seen in fewer separate moments than this cannot be tested on held-out images.
MIN_MOMENTS = 3
DEFAULT_THRESHOLD = 0.8
THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
TARGET_PRECISION = 0.9  # Stricter targets let one mistake in a small test cost many right names
_MAX_REFERENCES = 200
_FAMILIARITY_SLACK = 0.05
_L2 = 3e-4
_STEPS = 300


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


@dataclass
class Classifier:
    """``classes`` are class ids. Column order matches ``weights``."""

    classes: list[str]
    mean: np.ndarray
    weights: np.ndarray  # (classes, dim + 1), the last column is the bias
    references: np.ndarray
    reference_class: np.ndarray
    floors: np.ndarray  # lowest similarity to a class's own examples that still counts as familiar

    def predict(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (probabilities, familiar), both shaped (images, classes)."""
        x = unit(np.atleast_2d(np.asarray(vectors, dtype=np.float32)) - self.mean)
        probabilities = _softmax(x @ self.weights[:, :-1].T + self.weights[:, -1])
        sims = x @ self.references.T
        familiar = np.stack(
            [sims[:, self.reference_class == c].max(axis=1) >= self.floors[c] for c in range(len(self.classes))],
            axis=1,
        )
        return probabilities, familiar

    def dumps(self) -> bytes:
        buf = io.BytesIO()
        np.savez_compressed(
            buf, classes=np.array(self.classes), mean=self.mean, weights=self.weights,
            references=self.references.astype(np.float16), reference_class=self.reference_class, floors=self.floors,
        )
        return buf.getvalue()

    @classmethod
    def loads(cls, raw: bytes) -> Classifier:
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            return cls(
                [str(c) for c in data["classes"]], data["mean"], data["weights"],
                data["references"].astype(np.float32), data["reference_class"], data["floors"],
            )


def fit(vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray, classes: Sequence[str]) -> Classifier:
    """Train on ``labels`` (indices into ``classes``). ``groups`` marks images from the same moment."""
    count = len(classes)
    vectors = np.asarray(vectors, dtype=np.float32)
    # Average the classes, not the images, so a large class does not shift the centre.
    mean = np.mean([vectors[labels == c].mean(axis=0) for c in range(count)], axis=0)
    x = unit(vectors - mean)
    design = np.hstack([x, np.ones((len(x), 1), dtype=np.float32)])
    target = np.eye(count, dtype=np.float32)[labels]
    sample_weight = (1.0 / (count * np.bincount(labels, minlength=count)))[labels].astype(np.float32)[:, None]
    penalty = np.full(design.shape[1], _L2, dtype=np.float32)
    penalty[-1] = 0.0
    weights = np.zeros((count, design.shape[1]), dtype=np.float32)
    momentum = weights
    # The softmax loss over unit rows plus a bias has a Lipschitz gradient of at most 1.
    step, t = 1.0 / (1.0 + _L2), 1.0
    for _ in range(_STEPS):
        gradient = ((_softmax(design @ momentum.T) - target) * sample_weight).T @ design + momentum * penalty
        updated = momentum - step * gradient
        t_next = (1 + (1 + 4 * t * t) ** 0.5) / 2
        momentum = updated + ((t - 1) / t_next) * (updated - weights)
        weights, t = updated, t_next

    references, reference_class, floors = [], [], []
    for c in range(count):
        rows = np.flatnonzero(labels == c)
        # Compare with other moments only: frames of one visit always look alike.
        sims = x[rows] @ x[rows].T
        sims[groups[rows][:, None] == groups[rows][None, :]] = -1.0
        nearest = sims.max(axis=1)
        nearest = nearest[nearest > -1.0]
        floors.append(float(np.quantile(nearest, 0.05)) - _FAMILIARITY_SLACK if len(nearest) else -1.0)
        if len(rows) > _MAX_REFERENCES:
            rows = rows[np.linspace(0, len(rows) - 1, _MAX_REFERENCES).round().astype(int)]
        references.append(x[rows])
        reference_class.append(np.full(len(rows), c))
    return Classifier(
        list(classes), mean, weights, np.concatenate(references), np.concatenate(reference_class),
        np.array(floors, dtype=np.float32),
    )


def _folds(labels: np.ndarray, groups: np.ndarray, count: int) -> np.ndarray:
    """Assign whole moments to folds while spreading each class evenly."""
    fold_of = np.zeros(len(labels), dtype=int)
    tally = np.zeros((count, labels.max() + 1))
    names, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    for g in sorted(range(len(names)), key=lambda i: (-sizes[i], i)):
        rows = inverse == g
        histogram = np.bincount(labels[rows], minlength=tally.shape[1])
        fold = min(range(count), key=lambda f: (float(tally[f] @ histogram), tally[f].sum(), f))
        fold_of[rows] = fold
        tally[fold] += histogram
    return fold_of


def held_out(
    vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray, classes: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Score every image with a model that never saw its moment. Returns (best class, confidence).

    Confidence is 0 where the winning class did not look familiar.
    """
    moments = min(len(np.unique(groups[labels == c])) for c in range(len(classes)))
    if moments < 2:
        raise ValueError("Each class needs images from at least two separate moments")
    fold_of = _folds(labels, groups, min(5, moments))
    best = np.zeros(len(labels), dtype=int)
    confidence = np.zeros(len(labels))
    for fold in np.unique(fold_of):
        test = fold_of == fold
        if len(np.unique(labels[~test])) < len(classes):
            continue  # Mixed moments can empty a class. Leave these images counted as unnamed.
        probabilities, familiar = fit(vectors[~test], labels[~test], groups[~test], classes).predict(vectors[test])
        winner = probabilities.argmax(axis=1)
        rows = np.arange(len(winner))
        best[test] = winner
        confidence[test] = np.where(familiar[rows, winner], probabilities[rows, winner], 0.0)
    return best, confidence


def report(labels: np.ndarray, best: np.ndarray, confidence: np.ndarray, classes: Sequence[str], other: str) -> dict:
    """Outcome counts at every selectable threshold, and the threshold to start with."""
    is_other = np.array([c == other for c in classes])
    curve = []
    for threshold in THRESHOLDS:
        named = (confidence >= threshold) & ~is_other[best]
        right = named & (best == labels)
        curve.append({
            "threshold": threshold,
            "right": int(right.sum()),
            "wrong": int((named & ~right).sum()),
            # Staying quiet on "something else" is correct.
            "quiet": int((~named & is_other[labels]).sum()),
            "classes": [
                {
                    "id": classes[c], "total": int((labels == c).sum()),
                    "right": int((right if not is_other[c] else ~named)[labels == c].sum()),
                    "wrong": int((named & ~right)[labels == c].sum()),
                }
                for c in range(len(classes))
            ],
        })
    good = [p for p in curve if p["right"] and p["right"] / (p["right"] + p["wrong"]) >= TARGET_PRECISION]
    # Prefer the usual threshold unless it names the wrong thing too often.
    start = next((p for p in good if p["threshold"] >= DEFAULT_THRESHOLD), good[-1] if good else curve[-1])
    return {"threshold": start["threshold"], "curve": curve, "images": len(labels)}
