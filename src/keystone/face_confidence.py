"""Turn a face match score into how sure Keystone is that it has the right person.

A score is a cosine similarity, not a chance: the right person often scores 0.6. The curve starts from a
cautious default and moves toward what the household's own confirmed photos show, compared with each other and
with other people's. Matches a person corrected count as other people.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_MID, _MID_SPREAD = 0.46, 0.03  # Score that is as likely right as wrong
_SLOPE, _SLOPE_SPREAD = 0.035, 0.3  # Score step that makes it about 2.7 times likelier (spread is in log units)
_MAX_WEIGHT = 40  # A large gallery should not drown out the cautious default
MAX_SURE = 0.99


@dataclass(frozen=True)
class Confidence:
    mid: float = _MID
    slope: float = _SLOPE

    def sure(self, score: float) -> float:
        return min(MAX_SURE, float(1.0 / (1.0 + np.exp(-np.clip((score - self.mid) / self.slope, -50, 50)))))


def fit(same: Sequence[float], other: Sequence[float]) -> Confidence:
    """The most likely curve for scores of the right person (``same``) and of anyone else (``other``)."""
    if not len(same) or not len(other):
        return Confidence()
    mids = np.linspace(_MID - 0.1, _MID + 0.1, 41)[:, None]
    slopes = _SLOPE * np.exp(np.linspace(-1.0, 1.0, 21))[None, :]
    fitness = -((mids - _MID) / _MID_SPREAD) ** 2 / 2 - (np.log(slopes / _SLOPE) / _SLOPE_SPREAD) ** 2 / 2
    for scores, sign in ((np.asarray(same, dtype=np.float64), -1.0), (np.asarray(other, dtype=np.float64), 1.0)):
        loss = np.logaddexp(0.0, sign * (scores[:, None, None] - mids) / slopes).sum(axis=0)
        fitness = fitness - loss * min(1.0, _MAX_WEIGHT / len(scores))
    best = np.unravel_index(int(fitness.argmax()), fitness.shape)
    return Confidence(float(mids[best[0], 0]), float(slopes[0, best[1]]))
