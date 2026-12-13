#AI-generated code (ChatGPT):

"""Build visual score fingerprints and rank them without invented timing."""

import argparse
import json
from pathlib import Path
import numpy as np
from .omr import analyze_pdf
from .matching import onset_groups


def build_visual_library(manifest, output):
    manifest, output = Path(manifest), Path(output)
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    catalog = []
    for entry in entries:
        rid = entry["recording_id"]
        if not rid or Path(rid).name != rid:
            raise ValueError("Unsafe recording ID")
        result = analyze_pdf(
            manifest.parent / entry["pdf"],
            output / rid,
            entry.get("first_page", 1),
            entry.get("last_page", 1),
            entry.get("dpi", 240),
            tuple(entry.get("clefs", ["treble", "bass"])),
            entry.get("key_signature", {}),
            entry.get("header_spaces", 7.0),
            entry.get("threshold", 0.66),
        )
        if result["onset_groups"] < 4:
            print(f"Skipped {rid}: fewer than four detected groups", flush=True)
            continue
        catalog.append(
            {
                **entry,
                "file": f"{rid}/report.json",
                "note_count": result["note_count"],
                "onset_groups": result["onset_groups"],
                "timing_mode": "ordinal_not_seconds",
            }
        )
        print(
            f"{entry['title']}: {result['note_count']} pitches in {result['onset_groups']} groups",
            flush=True,
        )
    (output / "visual_catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return catalog


# Subsequence variant of edit distance: https://courses.grainger.illinois.edu/cs374al1/fa2025/notes/03-dynprog.pdf#page=19
def _edit_distance(query, reference, gap=0.65):
    if not len(query) or not len(reference):
        return 1.0
    ref = np.asarray(reference)
    pos = np.arange(len(ref) + 1) * gap
    previous = np.zeros(len(ref) + 1)
    for i, pitch in enumerate(query, 1):
        cost = (ref != pitch).astype(float)
        base = np.concatenate(
            ([i * gap], np.minimum(previous[:-1] + cost, previous[1:] + gap))
        )
        previous = np.minimum.accumulate(base - pos) + pos
    return max(0.0, float(previous[1:].min()) / len(query))


def rank_visual(events, directory):
    groups = onset_groups(events)
    if len(groups) < 4:
        raise ValueError("At least four onset groups required")
    query = np.asarray([max(g.pitches) for g in groups])
    query_intervals = np.diff(query)
    directory = Path(directory)
    catalog = json.loads(
        (directory / "visual_catalog.json").read_text(encoding="utf-8")
    )
    rankings = []
    for entry in catalog:
        report = json.loads((directory / entry["file"]).read_text(encoding="utf-8"))
        reference = np.asarray(
            [max(g["pitches"]) for g in report["groups"] if g["pitches"]]
        )
        if len(reference) < 4:
            continue
        candidates = []
        for shift in range(-12, 13):
            distance = _edit_distance(query + shift, reference)
            candidates.append((distance, abs(shift), shift))
        best = min(candidates)
        interval_cost = _edit_distance(query_intervals, np.diff(reference))
        similarity = float(np.exp(-(0.7 * best[0] + 0.3 * interval_cost)))
        rankings.append(
            {
                **entry,
                "score": similarity,
                "transposition_semitones": best[2],
                "components": {
                    "pitch_sequence_cost": best[0],
                    "interval_sequence_cost": interval_cost,
                },
            }
        )
    return sorted(rankings, key=lambda row: (-row["score"], row["recording_id"]))


def rank_hybrid(events, midi_directory, visual_directory, midi_weight=0.6):
    from .library import load_library
    from .matching import Matcher, CUSTOM
    from .ensemble import fuse_methods

    if not 0 <= midi_weight <= 1:
        raise ValueError("MIDI weight must be between zero and one")
    visual = rank_visual(events, visual_directory)
    ids = {row["recording_id"] for row in visual}
    common_library = []
    for entry, notes in load_library(midi_directory):
        if entry["recording_id"] in ids:
            common_library.append((entry, notes))
    midi = Matcher(common_library).rank(events, CUSTOM)
    if not midi:
        raise ValueError("No common candidate IDs for hybrid matching")
    common = {row["recording_id"] for row in midi}
    visual = [
        {**row, "matched_start_sec": None}
        for row in visual
        if row["recording_id"] in common
    ]
    return fuse_methods(
        {"midi": midi, "visual": visual},
        {"midi": midi_weight, "visual": 1 - midi_weight},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("manifest", type=Path)
    build.add_argument(
        "--output", type=Path, default=Path("Data/library/visual_scores")
    )
    match = sub.add_parser("match")
    match.add_argument("query", type=Path)
    match.add_argument(
        "--library", type=Path, default=Path("Data/library/visual_scores")
    )
    match.add_argument("--top", type=int, default=5)
    hybrid = sub.add_parser("hybrid")
    hybrid.add_argument("query", type=Path)
    hybrid.add_argument(
        "--library", type=Path, default=Path("Data/library/visual_scores")
    )
    hybrid.add_argument("--midi-library", type=Path, default=Path("Data/library/midi"))
    hybrid.add_argument("--midi-weight", type=float, default=0.6)
    hybrid.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.command == "build":
        print(
            f"Built {len(build_visual_library(args.manifest, args.output))} visual references"
        )
    elif args.command == "match":
        from Module_4_Polyzos.note_events import read_note_events

        print(
            json.dumps(
                rank_visual(read_note_events(args.query), args.library)[: args.top],
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        from Module_4_Polyzos.note_events import read_note_events

        results = rank_hybrid(
            read_note_events(args.query),
            args.midi_library,
            args.library,
            args.midi_weight,
        )
        print(
            json.dumps(
                {
                    "candidate_scope": "intersection_of_midi_and_visual_libraries",
                    "results": results[: args.top],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
