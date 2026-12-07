"""Run from repo root: python -m Module_4_Polyzos.cli --help."""

import argparse
import json
from pathlib import Path
from Module_4_Polyzos.note_events import read_note_events
from .library import build_library, load_library
from .matching import Matcher, BASELINE, CUSTOM, fuse_rankings
from .ensemble import EnsembleMatcher, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--dataset", type=Path, default=Path("Data"))
    build.add_argument("--output", type=Path, default=Path("Data/library/midi"))
    match = commands.add_parser("match")
    match.add_argument("query", type=Path)
    match.add_argument("--library", type=Path, default=Path("Data/library/midi"))
    match.add_argument("--sheet-library", type=Path)
    match.add_argument("--midi-weight", type=float, default=0.6)
    match.add_argument("--baseline", action="store_true")
    match.add_argument(
        "--method",
        choices=(*METHODS, "ensemble"),
        default=None,
        help="Default: dtw; ensemble when --weights is supplied",
    )
    match.add_argument("--workers", type=int, default=3)
    match.add_argument(
        "--weights",
        type=Path,
        help="JSON from experiments tune, or a method-to-weight mapping",
    )
    match.add_argument(
        "--fusion", choices=("mean_rank", "reciprocal_rank"), default=None
    )
    match.add_argument(
        "--compare",
        action="store_true",
        help="Return top candidates from every method in one parallel run",
    )
    match.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.command == "build":
        catalog = build_library(args.dataset, args.output)
        print(
            f"Built {len(catalog)} references, {sum(x['note_count'] for x in catalog)} notes"
        )
    else:
        events = read_note_events(args.query)
        if args.compare and (
            args.sheet_library or args.baseline or args.method not in (None, "ensemble")
        ):
            parser.error(
                "--compare runs the MIDI ensemble only; omit other method and sheet-library options"
            )
        method = (
            "cosine"
            if args.baseline
            else args.method or ("ensemble" if args.weights else "dtw")
        )
        if args.compare:
            method = "ensemble"
        if (args.weights or args.fusion) and method != "ensemble":
            parser.error("--weights and --fusion require --method ensemble")
        ensemble_weights = None
        fusion = args.fusion or "mean_rank"
        if args.weights:
            ensemble_weights = json.loads(args.weights.read_text())
            fusion = args.fusion or ensemble_weights.get("selected_fusion", "mean_rank")
            ensemble_weights = ensemble_weights.get(
                "selected_weights", ensemble_weights
            )
        if args.compare:
            with EnsembleMatcher(load_library(args.library), args.workers) as matcher:
                rankings, elapsed = matcher.rank_all(events, ensemble_weights, fusion)
            print(
                json.dumps(
                    {
                        "elapsed_sec": elapsed,
                        "rankings": {
                            name: rows[: args.top] for name, rows in rankings.items()
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return

        def rank(directory):
            library = load_library(directory)
            if method in ("cosine", "weighted"):
                return Matcher(library).rank(
                    events, BASELINE if method == "cosine" else CUSTOM
                )
            if method in ("dtw", "alignment"):
                from .sequence import SequenceMatcher

                return SequenceMatcher(library).rank(events, method)
            if method == "ngram":
                from .ensemble import NGRAM

                return Matcher(library).rank(events, NGRAM)
            with EnsembleMatcher(library, args.workers) as matcher:
                rankings, elapsed = matcher.rank_all(events, ensemble_weights, fusion)
                return rankings["ensemble"]

        results = rank(args.library)
        if args.sheet_library:
            sheet = rank(args.sheet_library)
            results = fuse_rankings(results, sheet, args.midi_weight)
        print(json.dumps(results[: args.top], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
