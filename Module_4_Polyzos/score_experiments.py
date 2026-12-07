"""Visual score experiments and validation."""

import argparse
import json
from pathlib import Path
from random import Random
from .matching import onset_groups, Matcher, CUSTOM
from .library import load_library
from .ensemble import fuse_methods
from .visual_score_library import rank_visual
from .experiments import perturb
import csv
import cv2
from .pdf_render import render_pdf
from .omr import deskew_page, analyze_page, make_overlay
import sys


def evaluate_visual_scores(
    midi_directory, visual_directory, lengths=(8, 16, 24), seed=42, include_noisy=True
):
    visual_directory = Path(visual_directory)
    catalog = json.loads(
        (visual_directory / "visual_catalog.json").read_text(encoding="utf-8")
    )
    ids = {entry["recording_id"] for entry in catalog}
    references = [
        (entry, notes)
        for entry, notes in load_library(midi_directory)
        if entry["recording_id"] in ids
    ]
    matcher = Matcher(references)
    rows = []
    rng = Random(seed)
    scenarios = ("clean", "noisy") if include_noisy else ("clean",)
    for scenario in scenarios:
        for length in lengths:
            for entry, notes in references:
                groups = onset_groups(notes)
                end = groups[length].time if len(groups) > length else float("inf")
                query = [event for event in notes if event.onset_sec < end]
                if scenario == "noisy":
                    query = perturb(
                        query, rng, drop=0.20, wrong=0.15, jitter=0.035, speed=1.15
                    )
                if len(onset_groups(query)) < 4:
                    for name in ("midi", "visual", "hybrid_60_40"):
                        rows.append(
                            {
                                "piece": entry["title"],
                                "recording_id": entry["recording_id"],
                                "query_groups": length,
                                "scenario": scenario,
                                "method": name,
                                "rank": None,
                                "predicted": None,
                                "score": None,
                            }
                        )
                    continue
                midi = matcher.rank(query, CUSTOM)
                visual = [
                    {**row, "matched_start_sec": None}
                    for row in rank_visual(query, visual_directory)
                ]
                combined = fuse_methods(
                    {"midi": midi, "visual": visual}, {"midi": 0.6, "visual": 0.4}
                )
                for name, ranking in (
                    ("midi", midi),
                    ("visual", visual),
                    ("hybrid_60_40", combined),
                ):
                    rid = entry["recording_id"]
                    rank = next(
                        i
                        for i, row in enumerate(ranking, 1)
                        if row["recording_id"] == rid
                    )
                    rows.append(
                        {
                            "piece": entry["title"],
                            "recording_id": rid,
                            "query_groups": length,
                            "scenario": scenario,
                            "method": name,
                            "rank": rank,
                            "predicted": ranking[0]["title"],
                            "score": ranking[0]["score"],
                        }
                    )
    summary = []
    for scenario in scenarios:
        for length in lengths:
            for method in ("midi", "visual", "hybrid_60_40"):
                sample = [
                    r
                    for r in rows
                    if r["query_groups"] == length
                    and r["method"] == method
                    and r["scenario"] == scenario
                ]
                summary.append(
                    {
                        "query_groups": length,
                        "scenario": scenario,
                        "method": method,
                        "queries": len(sample),
                        "top1": sum(r["rank"] == 1 for r in sample),
                        "top3": sum(
                            r["rank"] is not None and r["rank"] <= 3 for r in sample
                        ),
                    }
                )
    return {
        "experiment": "Opening MIDI excerpts compared to independent first-page sheet music. Same-recording MIDI baseline, independent score sources; not video accuracy. Candidate set restricted to common IDs.",
        "seed": seed,
        "noise": {
            "drop": 0.20,
            "wrong_pitch": 0.15,
            "jitter_seconds": 0.035,
            "speed": 1.15,
        },
        "summary": summary,
        "rows": rows,
    }


PAGE_OFFSETS = {
    "2024-02-15_15-13-10": 2,
    "2024-02-15_21-40-43": 4,
    "2024-09-04_20-20-07": 3,
    "2024-09-04_20-59-20": 2,
    "2024-09-04_22-06-40": 2,
}


def probe(sources, output):
    sources, output = Path(sources), Path(output)
    result = []
    with sources.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["status"] != "downloaded":
            continue
        rid = row["recording_id"]
        page = PAGE_OFFSETS.get(rid, 1)
        target = output / rid
        image_path = render_pdf(
            sources.parent / row["local_filename"], target, page, page
        )[0]
        image, angle = deskew_page(cv2.imread(str(image_path)))
        staffs, heads = analyze_page(image)
        cv2.imwrite(
            str(target / "geometry_overlay.png"),
            make_overlay(image, staffs, heads, show_pitch=False),
        )
        result.append(
            {
                "recording_id": rid,
                "piece": row["piece"],
                "page": page,
                "deskew_degrees": angle,
                "staves": len(staffs),
                "notehead_candidates": len(heads),
                "geometry_only": True,
                "warning": "Incomplete or non-paired staff geometry"
                if not staffs or len(staffs) % 2
                else None,
            }
        )
        print(
            f"{row['piece']}: {len(staffs)} staves, {len(heads)} head candidates",
            flush=True,
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "geometry_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def validate(annotation_path, library):
    annotations = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    library = Path(library)
    rows = []
    for annotation in annotations:
        result = json.loads(
            (library / annotation["recording_id"] / "report.json").read_text(
                encoding="utf-8"
            )
        )
        page = next(p for p in result["pages"] if p["page"] == annotation["page"])
        heads = sorted(
            (h for h in page["heads"] if h["staff"] == annotation["staff"]),
            key=lambda h: h["x"],
        )
        predicted = (
            heads if annotation["complete_staff"] else heads[: len(annotation["pitch"])]
        )
        pitch = [h["pitch"] for h in predicted]
        durations = [h["duration_quarters_estimate"] for h in predicted]
        rows.append(
            {
                "recording_id": annotation["recording_id"],
                "scope": annotation["scope"],
                "expected_count": len(annotation["pitch"]),
                "detected_count": len(predicted),
                "pitch_sequence_exact": pitch == annotation["pitch"],
                "duration_sequence_exact": durations == annotation["quarters"],
                "predicted_pitch": pitch,
                "predicted_quarters": durations,
            }
        )
    return {
        "experiment": "Exploratory manually annotated score regions, not a held-out OMR accuracy estimate",
        "regions": rows,
    }


def evaluate_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reproducible opening-excerpt comparison against independent score images."
    )
    parser.add_argument("--midi-library", default="Data/library/midi")
    parser.add_argument("--visual-library", default="Data/library/visual_scores")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/visual_score_evaluation.json")
    )
    args = parser.parse_args(argv)
    result = evaluate_visual_scores(args.midi_library, args.visual_library)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result["summary"], indent=2))


def probe_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Probe geometry on a musical page of every downloaded score, not accuracy."
    )
    parser.add_argument("sources", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/omr_probe"))
    args = parser.parse_args(argv)
    print(f"Probed {len(probe(args.sources, args.output))} score pages")


def validate_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare explicitly annotated score regions against raster detector output."
    )
    parser.add_argument("annotations", type=Path)
    parser.add_argument(
        "--library", type=Path, default=Path("Data/library/visual_scores")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/omr_manual_validation.json")
    )
    args = parser.parse_args(argv)
    result = validate(args.annotations, args.library)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    commands = {
        "evaluate": evaluate_main,
        "probe": probe_main,
        "validate": validate_main,
    }
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        commands[sys.argv[1]](sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(commands))
    parser.parse_args()


if __name__ == "__main__":
    main()
