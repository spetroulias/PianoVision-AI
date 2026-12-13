"""Independent, exact subsequence alignment and dynamic time warping."""

import math
import numpy as np
from .matching import onset_groups


def _encode(groups):
    pitches = np.zeros((len(groups), 88), dtype=bool)
    for i, group in enumerate(groups):
        pitches[i, np.asarray(group.pitches) - 21] = True
    times = np.asarray([group.time for group in groups], dtype=float)
    return pitches, times


# Cumulative minima: https://numpy.org/doc/stable/reference/generated/numpy.ufunc.accumulate.html
def _prefix_choice(values):
    minima = np.minimum.accumulate(values)
    indices = np.maximum.accumulate(
        np.where(values <= minima, np.arange(len(values)), -1)
    )
    return minima, indices


def _subsequence(query, reference, method, gap=0.65):
    q, _ = query
    r, rt = reference
    m, n = len(q), len(r)
    prev = np.zeros(n + 1)
    prev_start = np.arange(n + 1)
    counts = r.sum(axis=1)
    for i in range(m):
        indices = np.flatnonzero(q[i])
        overlap = r[:, indices].sum(axis=1)
        # Jaccard distance: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html
        cost = 1 - overlap / (len(indices) + counts - overlap)
        # Subsequence dynamic time warping: https://audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_SubsequenceDTW.html
        if method == "dtw":
            diagonal = prev[:-1] <= prev[1:]
            base = np.minimum(prev[:-1], prev[1:])
            starts = np.where(diagonal, prev_start[:-1], prev_start[1:])
            cumulative = np.concatenate(([0.0], np.cumsum(cost)))
            minimum, choice = _prefix_choice(base - cumulative[:-1])
            current = np.concatenate(([np.inf], cumulative[1:] + minimum))
            current_start = np.concatenate(([0], starts[choice]))
        else:
            # Edit-distance recurrence: https://courses.grainger.illinois.edu/cs374al1/fa2025/notes/03-dynprog.pdf#page=19
            sub = prev[:-1] + cost
            delete = prev[1:] + gap
            diagonal = sub <= delete
            base = np.concatenate(([(i + 1) * gap], np.minimum(sub, delete)))
            starts = np.concatenate(
                ([0], np.where(diagonal, prev_start[:-1], prev_start[1:]))
            )
            positions = np.arange(n + 1) * gap
            minimum, choice = _prefix_choice(base - positions)
            current = minimum + positions
            current_start = starts[choice]
        prev, prev_start = current, current_start
    end = int(np.argmin(prev[1:])) + 1
    start = min(int(prev_start[end]), end - 1)
    distance = max(0.0, float(prev[end]) / m)
    return math.exp(-distance), float(rt[start]), distance


class SequenceMatcher:
    def __init__(self, library):
        self.library = []
        for entry, events in library:
            groups = onset_groups(events)
            if groups:
                self.library.append((entry, _encode(groups)))

    def rank(self, events, method):
        if method not in ("dtw", "alignment"):
            raise ValueError(f"Unknown sequence method: {method}")
        groups = onset_groups(events)
        if len(groups) < 4:
            raise ValueError(
                "Insufficient evidence: at least four onset groups required"
            )
        query = _encode(groups)
        results = []
        for entry, reference in self.library:
            score, start, distance = _subsequence(query, reference, method)
            results.append(
                {
                    **entry,
                    "score": score,
                    "matched_start_sec": start,
                    "components": {"normalized_cost": distance},
                }
            )
        return sorted(results, key=lambda row: (-row["score"], row["recording_id"]))
