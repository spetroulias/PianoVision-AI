"""MIDI recognition experiments and ensemble weight tuning."""

import argparse
import json
from pathlib import Path
from random import Random
from Module_4_Polyzos.note_events import NoteEvent
from .matching import onset_groups, Matcher, BASELINE, CUSTOM
from .library import load_library
from statistics import median
from .ensemble import EnsembleMatcher, METHODS, DEFAULT_WEIGHTS, fuse_methods
from collections import defaultdict
import sys


def perturb(events, rng, drop=0, wrong=0, jitter=0, speed=1):
    result = {}
    origin = events[0].onset_sec
    for event in events:
        if rng.random() < drop:
            continue
        pitch = event.pitch
        if rng.random() < wrong:
            pitch = min(108, max(21, pitch + rng.choice((-2, -1, 1, 2))))
        onset = max(
            0, (event.onset_sec - origin) / speed + rng.uniform(-jitter, jitter)
        )
        duration = None if event.duration_sec is None else event.duration_sec / speed
        result[pitch, onset] = NoteEvent(pitch, onset, duration)
    return sorted(result.values(), key=lambda event: (event.onset_sec, event.pitch))


def evaluate_midi(library, target_groups=32, seed=42, limit=None):
    rng = Random(seed)
    matcher = Matcher(library)
    scenarios = {
        "clean": {},
        "noisy": {"drop": 0.12, "wrong": 0.08, "jitter": 0.025, "speed": 1.15},
    }
    rows = []
    skipped = []
    for entry, events in library[:limit]:
        groups = onset_groups(events)
        if len(groups) < target_groups:
            skipped.append(
                {
                    "recording_id": entry["recording_id"],
                    "reason": "fewer onset groups than requested",
                    "onset_groups": len(groups),
                }
            )
            continue
        start = rng.randrange(len(groups) - target_groups + 1)
        begin = groups[start].time
        end = (
            groups[start + target_groups].time
            if start + target_groups < len(groups)
            else float("inf")
        )
        excerpt = [e for e in events if begin <= e.onset_sec < end]
        for scenario, params in scenarios.items():
            query = perturb(excerpt, rng, **params)
            if len(onset_groups(query)) < 4:
                skipped.append(
                    {
                        "recording_id": entry["recording_id"],
                        "scenario": scenario,
                        "reason": "insufficient query evidence",
                    }
                )
                continue
            for name, weights in (("baseline", BASELINE), ("custom", CUSTOM)):
                rankings = matcher.rank(query, weights)
                rank = next(
                    i
                    for i, row in enumerate(rankings, 1)
                    if row["recording_id"] == entry["recording_id"]
                )
                rows.append(
                    {
                        "recording_id": entry["recording_id"],
                        "scenario": scenario,
                        "method": name,
                        "rank": rank,
                        "predicted": rankings[0]["recording_id"],
                    }
                )
    summary = []
    for scenario in scenarios:
        for method in ("baseline", "custom"):
            subset = [
                r for r in rows if r["scenario"] == scenario and r["method"] == method
            ]
            if subset:
                summary.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "queries": len(subset),
                        "top1": sum(r["rank"] == 1 for r in subset) / len(subset),
                        "top3": sum(r["rank"] <= 3 for r in subset) / len(subset),
                        "mrr": sum(1 / r["rank"] for r in subset) / len(subset),
                    }
                )
    return {
        "experiment": "same-recording MIDI excerpts; synthetic perturbations",
        "seed": seed,
        "target_groups": target_groups,
        "skipped": skipped,
        "summary": summary,
        "queries": rows,
    }


SCENARIOS = {
    "short_clean": dict(groups=8, drop=0, wrong=0, extra=0, jitter=0, drift=0),
    "moderate": dict(
        groups=16, drop=0.20, wrong=0.15, extra=0.10, jitter=0.035, drift=0.30
    ),
    "severe": dict(
        groups=12, drop=0.35, wrong=0.25, extra=0.20, jitter=0.065, drift=0.55
    ),
}


def make_query(events, settings, rng):
    groups = onset_groups(events)
    count = min(settings["groups"], len(groups))
    if count < 4:
        return []
    start = rng.randrange(len(groups) - count + 1)
    begin = groups[start].time
    end = groups[start + count].time if start + count < len(groups) else float("inf")
    excerpt = [e for e in events if begin <= e.onset_sec < end]
    span = max(excerpt[-1].onset_sec - begin, 0.001)
    result = {}
    for event in excerpt:
        if rng.random() < settings["drop"]:
            continue
        pitch = event.pitch
        if rng.random() < settings["wrong"]:
            pitch = min(108, max(21, pitch + rng.choice((-3, -2, -1, 1, 2, 3))))
        t = event.onset_sec - begin
        drift = settings["drift"]
        warped = t * (1 - drift / 2 + drift * t / span)
        onset = max(0.0, warped + rng.uniform(-settings["jitter"], settings["jitter"]))
        dur = event.duration_sec
        if drift and rng.random() < 0.25:
            dur = None
        result[pitch, onset] = NoteEvent(pitch, onset, dur)
        if rng.random() < settings["extra"]:
            extra_pitch = min(108, max(21, pitch + rng.choice((-5, -2, 2, 5))))
            extra_time = max(0.0, onset + rng.uniform(-0.08, 0.08))
            result[extra_pitch, extra_time] = NoteEvent(extra_pitch, extra_time, None)
    return sorted(result.values(), key=lambda event: (event.onset_sec, event.pitch))


def evaluate_benchmark(library, scenarios, seed=42, limit=None, workers=3):
    rows = []
    with EnsembleMatcher(library, workers) as matcher:
        for scenario in scenarios:
            rng = Random(seed)
            for entry, events in library[:limit]:
                rid = entry["recording_id"]
                query = make_query(events, SCENARIOS[scenario], rng)
                count = len(onset_groups(query))
                if count < 4:
                    rows.extend(
                        {
                            "scenario": scenario,
                            "recording_id": rid,
                            "method": method,
                            "rank": None,
                            "predicted": None,
                            "query_groups": count,
                            "elapsed_sec": 0.0,
                        }
                        for method in (*METHODS, "ensemble")
                    )
                    continue
                rankings, elapsed = matcher.rank_all(query)
                for method, ranking in rankings.items():
                    rank = next(
                        i
                        for i, row in enumerate(ranking, 1)
                        if row["recording_id"] == rid
                    )
                    rows.append(
                        {
                            "scenario": scenario,
                            "recording_id": rid,
                            "method": method,
                            "rank": rank,
                            "predicted": ranking[0]["recording_id"],
                            "query_groups": count,
                            "elapsed_sec": elapsed,
                            "correct_score": ranking[rank - 1]["score"],
                            "candidate_scores": [
                                {"recording_id": r["recording_id"], "score": r["score"]}
                                for r in ranking
                            ],
                            "winning_margin": ranking[0]["score"] - ranking[1]["score"]
                            if len(ranking) > 1
                            else None,
                        }
                    )
                print(
                    f"{scenario}: {entry['title']} ({count} groups, {elapsed:.2f}s)",
                    flush=True,
                )
    summary = []
    for scenario in scenarios:
        for method in (*METHODS, "ensemble"):
            sample = [
                r for r in rows if r["scenario"] == scenario and r["method"] == method
            ]
            if sample:
                summary.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "queries": len(sample),
                        "insufficient": sum(r["rank"] is None for r in sample),
                        "top1": sum(r["rank"] == 1 for r in sample) / len(sample),
                        "top3": sum(
                            r["rank"] is not None and r["rank"] <= 3 for r in sample
                        )
                        / len(sample),
                        "mrr": sum(1 / r["rank"] if r["rank"] else 0 for r in sample)
                        / len(sample),
                        "median_ensemble_wall_sec": median(
                            r["elapsed_sec"] for r in sample
                        ),
                    }
                )
    return {
        "experiment": "synthetic same-recording retrieval, not independent performance/video accuracy",
        "seed": seed,
        "workers": workers,
        "settings": {s: SCENARIOS[s] for s in scenarios},
        "summary": summary,
        "queries": rows,
    }


def _queries(report):
    result = defaultdict(dict)
    for row in report["queries"]:
        if row["method"] not in METHODS:
            continue
        key = (row["scenario"], row["recording_id"])
        if row["rank"] is None:
            result[key][row["method"]] = None
        else:
            result[key][row["method"]] = [
                {**candidate, "matched_start_sec": None}
                for candidate in row["candidate_scores"]
            ]
    return result


def _measure(queries, ids, weights, fusion="mean_rank"):
    ranks = []
    for (_, rid), methods in queries.items():
        if rid not in ids:
            continue
        if any(methods.get(method) is None for method in METHODS):
            ranks.append(None)
            continue
        fused = fuse_methods(methods, weights, fusion)
        ranks.append(
            next(i for i, row in enumerate(fused, 1) if row["recording_id"] == rid)
        )
    if not ranks:
        raise ValueError("No queries for split")
    return {
        "queries": len(ranks),
        "top1": sum(r == 1 for r in ranks) / len(ranks),
        "top3": sum(r is not None and r <= 3 for r in ranks) / len(ranks),
        "mrr": sum(1 / r if r else 0 for r in ranks) / len(ranks),
    }


def tune(report, catalog):
    queries = _queries(report)
    dev = {row["recording_id"] for row in catalog if row["split"] == "train"}
    test = {row["recording_id"] for row in catalog if row["split"] == "ext-train"}
    if not dev or not test or dev & test:
        raise ValueError("Expected disjoint train and ext-train recording IDs")
    grid = [dict(DEFAULT_WEIGHTS)]
    for method in METHODS:
        grid.append({**DEFAULT_WEIGHTS, method: 2.0})
        grid.append({**DEFAULT_WEIGHTS, method: 0.0})
        grid.append({name: float(name == method) for name in METHODS})
    candidates = [
        (weights, fusion, _measure(queries, dev, weights, fusion))
        for fusion in ("mean_rank", "reciprocal_rank")
        for weights in grid
    ]
    selected, fusion, score = max(
        candidates, key=lambda pair: (pair[2]["top1"], pair[2]["mrr"])
    )
    return {
        "experiment": "same-recording synthetic queries; piece-disjoint weight selection only",
        "development_split": "train",
        "heldout_split": "ext-train",
        "selected_weights": selected,
        "selected_fusion": fusion,
        "development_selected": score,
        "heldout_selected": _measure(queries, test, selected, fusion),
        "development_equal": _measure(queries, dev, DEFAULT_WEIGHTS),
        "heldout_equal": _measure(queries, test, DEFAULT_WEIGHTS),
        "development_candidates": [
            {"weights": w, "fusion": f, **s} for w, f, s in candidates
        ],
    }


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path("Data/library/midi"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/recognition_evaluation.json")
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.groups < 4:
        parser.error("--groups must be at least four")
    result = evaluate_midi(
        load_library(args.library),
        target_groups=args.groups,
        seed=args.seed,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def benchmark_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare all five methods and ensemble on hard, synthetic same-recording excerpts."
    )
    parser.add_argument("--library", type=Path, default=Path("Data/library/midi"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/advanced_benchmark.json")
    )
    parser.add_argument(
        "--scenario", choices=SCENARIOS, nargs="+", default=list(SCENARIOS)
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    result = evaluate_benchmark(
        load_library(args.library), args.scenario, args.seed, args.limit, args.workers
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


def tune_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Select ensemble weights on development pieces, then report held-out pieces."
    )
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--catalog", type=Path, default=Path("Data/library/midi/catalog.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/ensemble_weights.json")
    )
    args = parser.parse_args(argv)
    result = tune(
        json.loads(args.report.read_text()), json.loads(args.catalog.read_text())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "development_candidates"}, indent=2
        )
    )


def main():
    commands = {
        "evaluate": evaluate_main,
        "benchmark": benchmark_main,
        "tune": tune_main,
    }
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        commands[sys.argv[1]](sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(commands))
    parser.parse_args()


if __name__ == "__main__":
    main()
