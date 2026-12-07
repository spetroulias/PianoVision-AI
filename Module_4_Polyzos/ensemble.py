"""Parallel independent retrieval methods and weighted mean rank fusion."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from .matching import Matcher, BASELINE, CUSTOM
from .sequence import SequenceMatcher


NGRAM = {"transition": 0.4, "triple": 0.6}
METHODS = ("cosine", "weighted", "ngram", "dtw", "alignment")
DEFAULT_WEIGHTS = dict.fromkeys(METHODS, 1.0)
_library = None
_fingerprints = None
_sequence = None


def _init_worker(library):
    global _library, _fingerprints, _sequence
    _library = library
    _fingerprints = _sequence = None


def _fingerprint_job(events, matcher):
    return matcher.rank_many(
        events, {"cosine": BASELINE, "weighted": CUSTOM, "ngram": NGRAM}
    )


def _job(group, events):
    global _fingerprints, _sequence
    if group == "fingerprints":
        if _fingerprints is None:
            _fingerprints = Matcher(_library)
        return _fingerprint_job(events, _fingerprints)
    if _sequence is None:
        _sequence = SequenceMatcher(_library)
    return {group: _sequence.rank(events, group)}


# Rank aggregation concepts: https://www.nature.com/nature-index/topics/l4/rank-aggregation-methods-in-information-retrieval
def fuse_methods(rankings, weights=None, fusion="mean_rank"):
    if fusion not in ("mean_rank", "reciprocal_rank"):
        raise ValueError("Unknown fusion strategy")
    if weights is None:
        weights = DEFAULT_WEIGHTS
    if (
        set(weights) != set(rankings)
        or any(not 0 <= w < float("inf") for w in weights.values())
        or not sum(weights.values())
    ):
        raise ValueError(
            "Provide finite nonnegative weights for every method, with positive total"
        )
    ids = {row["recording_id"] for row in next(iter(rankings.values()))}
    if not ids:
        return []
    if any(
        len(rows) != len(ids) or {r["recording_id"] for r in rows} != ids
        for rows in rankings.values()
    ):
        raise ValueError("All methods must rank the same candidate set exactly once")
    combined = {}
    for method, rows in rankings.items():
        i = 0
        while i < len(rows):
            end = i + 1
            while (
                end < len(rows) and abs(rows[end]["score"] - rows[i]["score"]) < 1e-12
            ):
                end += 1
            rank = (i + 1 + end) / 2
            for row in rows[i:end]:
                rid = row["recording_id"]
                if rid not in combined:
                    combined[rid] = {
                        **row,
                        "components": {},
                        "method_scores": {},
                        "method_ranks": {},
                        "method_starts_sec": {},
                    }
                record = combined[rid]
                record["method_scores"][method] = row["score"]
                record["method_ranks"][method] = rank
                record["method_starts_sec"][method] = row["matched_start_sec"]
            i = end
    for row in combined.values():
        mean_rank = sum(weights[m] * row["method_ranks"][m] for m in weights) / sum(
            weights.values()
        )
        if fusion == "mean_rank":
            row["score"] = 1 - (mean_rank - 1) / max(1, len(ids) - 1)
        else:
            # Weighted reciprocal-rank variant: https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf
            row["score"] = sum(
                weights[m] * 3 / (2 + row["method_ranks"][m]) for m in weights
            ) / sum(weights.values())
        row["components"] = {"weighted_mean_rank": mean_rank, "fusion": fusion}
        row.pop("matched_start_sec", None)
    return sorted(
        combined.values(), key=lambda row: (-row["score"], row["recording_id"])
    )


class EnsembleMatcher:
    def __init__(self, library, workers=3):
        if workers < 1:
            raise ValueError("workers must be at least one")
        self.library = library
        self.workers = min(workers, 3)
        self.pool = None
        self.fingerprints = self.sequence = None

    def __enter__(self):
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_worker,
                initargs=(self.library,),
            )
        else:
            self.fingerprints = Matcher(self.library)
            self.sequence = SequenceMatcher(self.library)
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def rank_all(self, events, weights=None, fusion="mean_rank"):
        start = perf_counter()
        if self.pool is not None:
            futures = []
            for group in ("fingerprints", "dtw", "alignment"):
                futures.append(self.pool.submit(_job, group, events))
            ranks = {}
            for future in futures:
                ranks.update(future.result())
        elif self.fingerprints is not None:
            ranks = _fingerprint_job(events, self.fingerprints)
            for method in ("dtw", "alignment"):
                ranks[method] = self.sequence.rank(events, method)
        else:
            raise RuntimeError("Use EnsembleMatcher as a context manager")
        ranks["ensemble"] = fuse_methods(ranks, weights, fusion)
        return ranks, perf_counter() - start
