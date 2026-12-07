"""Musical fingerprints and window-based similarity matching."""

from collections import Counter
from dataclasses import dataclass
from math import log2, sqrt
from statistics import median


@dataclass(frozen=True)
class Onset:
    time: float
    pitches: tuple
    durations: tuple


def onset_groups(events, tolerance=0.045):
    groups = []
    for event in sorted(events, key=lambda e: (e.onset_sec, e.pitch)):
        if not groups or event.onset_sec - groups[-1][0].onset_sec > tolerance:
            groups.append([])
        groups[-1].append(event)
    onsets = []
    for group in groups:
        pitches = tuple(sorted({event.pitch for event in group}))
        durations = tuple(
            event.duration_sec for event in group if event.duration_sec is not None
        )
        onsets.append(Onset(group[0].onset_sec, pitches, durations))
    return onsets


def _bin(ratio):
    return max(-12, min(12, round(2 * log2(max(ratio, 1e-6)))))


def fingerprint(groups):
    gaps = [b.time - a.time for a, b in zip(groups, groups[1:])]
    scale = median(gaps) if gaps else 1.0
    pitches = Counter()
    transitions = Counter()
    intervals = Counter()
    triples = Counter()
    for group in groups:
        pitches.update(group.pitches)
    # N-gram counting concept: https://web.stanford.edu/~jurafsky/slp3/old_jan25/3.pdf
    for first, second in zip(groups, groups[1:]):
        for pitch in first.pitches:
            for next_pitch in second.pitches:
                transitions[pitch, next_pitch] += 1
                intervals[next_pitch - pitch] += 1
    for first, second, third in zip(groups, groups[1:], groups[2:]):
        triple = (max(first.pitches), max(second.pitches), max(third.pitches))
        triples[triple] += 1
    rhythm = Counter(_bin(g / scale) for g in gaps)
    rhythmic_pitches = Counter(
        (p, _bin(g / scale))
        for g, onset in zip(gaps, groups[1:])
        for p in onset.pitches
    )
    durations = Counter(_bin(d / scale) for onset in groups for d in onset.durations)
    return {
        "pitch": pitches,
        "transition": transitions,
        "interval": intervals,
        "triple": triples,
        "rhythm": rhythm,
        "rhythmic_pitch": rhythmic_pitches,
        "duration": durations,
    }


# Cosine similarity formula: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html
def cosine(a, b):
    if not a or not b:
        return None
    dot_product = sum(value * b.get(key, 0) for key, value in a.items())
    length_a_squared = sum(value * value for value in a.values())
    length_b_squared = sum(value * value for value in b.values())
    return dot_product / sqrt(length_a_squared * length_b_squared)


BASELINE = {"pitch": 1.0}
CUSTOM = {
    "pitch": 0.15,
    "transition": 0.25,
    "interval": 0.10,
    "triple": 0.20,
    "rhythm": 0.10,
    "rhythmic_pitch": 0.15,
    "duration": 0.05,
}


def similarity(query, candidate, weights):
    scores = {name: cosine(query[name], candidate[name]) for name in weights}
    available = {
        name: weight for name, weight in weights.items() if scores[name] is not None
    }
    if not available:
        return 0.0, scores
    return sum(weight * scores[name] for name, weight in available.items()) / sum(
        available.values()
    ), scores


class Matcher:
    def __init__(self, library):
        self.library = [(entry, onset_groups(events)) for entry, events in library]
        self._cache = {}

    def _windows(self, n):
        for entry, groups in self.library:
            yield entry, self._piece_windows(groups, n)

    @staticmethod
    def _piece_windows(groups, n):
        lengths = set()
        for factor in (0.8, 1.0, 1.2):
            lengths.add(min(len(groups), max(4, round(n * factor))))
        for length in sorted(lengths):
            if not length:
                continue
            last = len(groups) - length
            starts = list(range(0, last + 1, max(1, n // 5)))
            if starts[-1] != last:
                starts.append(last)
            for start in starts:
                window = groups[start : start + length]
                yield window[0].time, fingerprint(window)

    def rank(self, events, weights=CUSTOM):
        return self.rank_many(events, {"score": weights})["score"]

    def rank_many(self, events, methods):
        groups = onset_groups(events)
        if len(groups) < 4:
            raise ValueError(
                "Insufficient evidence: at least four onset groups required"
            )
        query = fingerprint(groups)
        results = {method: [] for method in methods}
        feature_names = set()
        for weights in methods.values():
            feature_names.update(weights.keys())
        for entry, windows in self._windows(len(groups)):
            best = {method: None for method in methods}
            for start, candidate in windows:
                scores = {
                    name: cosine(query[name], candidate[name]) for name in feature_names
                }
                for method, weights in methods.items():
                    components = {name: scores[name] for name in weights}
                    available = {
                        name: weight
                        for name, weight in weights.items()
                        if scores[name] is not None
                    }
                    score = 0.0
                    if available:
                        weighted_sum = sum(
                            weight * scores[name] for name, weight in available.items()
                        )
                        score = weighted_sum / sum(available.values())
                    if best[method] is None or score > best[method][0]:
                        best[method] = score, start, components
            for method, value in best.items():
                if value is not None:
                    results[method].append(
                        {
                            **entry,
                            "score": value[0],
                            "matched_start_sec": value[1],
                            "components": value[2],
                        }
                    )
        for method, rows in results.items():
            results[method] = sorted(
                rows, key=lambda row: (-row["score"], row["recording_id"])
            )
        return results


def fuse_rankings(midi, sheet, midi_weight=0.6):
    if not 0 <= midi_weight <= 1:
        raise ValueError("midi_weight must be between zero and one")
    sheets = {row["recording_id"]: row["score"] for row in sheet}
    results = []
    for row in midi:
        other = sheets.get(row["recording_id"])
        score = row["score"]
        if other is not None:
            score = midi_weight * row["score"] + (1 - midi_weight) * other
        results.append(
            {**row, "midi_score": row["score"], "sheet_score": other, "score": score}
        )
    return sorted(results, key=lambda row: (-row["score"], row["recording_id"]))
