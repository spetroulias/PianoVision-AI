"""Run the independent PianoVision modules on one silent video excerpt."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from Module_3_Tzioumari.music_transcription import (
    transcribe_notes,
    normalize_keyboard_map,
    evaluate_transcription,
)
from Module_4_Polyzos.note_events import NoteEvent, read_note_events, write_note_events
from Module_4_Polyzos.ensemble import EnsembleMatcher
from Module_4_Polyzos.matching import onset_groups
from Module_4_Polyzos.library import load_library
from Module_4_Polyzos.visual_score_library import rank_hybrid

ROOT = Path(__file__).resolve().parent


def adapt_detector_events(payload):
    events = []
    for i, event in enumerate(payload["events"]):
        events.append(
            {
                "event_id": f"e{i:06d}",
                "pitch": event["pitch"],
                "start": event["onset"],
                "end": event["offset"],
            }
        )
    return {"recording_id": payload["recording_id"], "events": events}


def transcribe_to_csv(keyboard, payload, output):
    sequence = transcribe_notes(keyboard, adapt_detector_events(payload))
    events = []
    for note in sequence["notes"]:
        events.append(NoteEvent(note["pitch"], note["start"], note["duration"]))
    write_note_events(output, events)
    return sequence


def rank_query(events, midi_library, workers=3, visual_library=None):
    groups = len(onset_groups(events))
    if groups < 4:
        return {
            "status": "insufficient_evidence",
            "onset_groups": groups,
            "rankings": {},
        }
    library = load_library(midi_library)
    with EnsembleMatcher(library, workers) as matcher:
        rankings, elapsed = matcher.rank_all(events)
    result = {
        "status": "ranked",
        "selected_method": "dtw",
        "prediction": rankings["dtw"][0],
        "onset_groups": groups,
        "elapsed_sec": elapsed,
        "midi_candidate_count": len(library),
        "rankings": rankings,
    }
    if visual_library is not None:
        hybrid = rank_hybrid(events, midi_library, visual_library)
        result["hybrid"] = {
            "candidate_scope": "intersection_only",
            "midi_weight": 0.6,
            "candidate_count": len(hybrid),
            "ranking": hybrid,
        }
    return result


def generate_keyboard_map(recording_id, output, video_path=None):
    from Module_1_Petroulias import keyboard_detection as kd

    video = video_path or kd.VIDEOS_DIR / f"{recording_id}.mp4"
    capture = kd.cv2.VideoCapture(str(video))
    total_frames = int(capture.get(kd.cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    frame_indices = [i for i in kd.FRAME_INDICES if i < total_frames]
    if not frame_indices:
        frame_indices = [
            int(total_frames * fraction) for fraction in (0.1, 0.25, 0.5, 0.75)
        ]
    best = None
    for frame_index in frame_indices:
        try:
            frame = kd.extract_frame(video, frame_index)
            keyboard, bounds = kd.locate_keyboard(frame)
            black, key_bounds, score, _ = kd.detect_black_keys(keyboard)
            white = kd.detect_white_keys(keyboard, key_bounds, black)
            keys = kd.assign_pitches(black, white)
        except (ValueError, kd.cv2.error):
            continue
        if best is None or score > best[0]:
            best = (score, frame, frame_index, bounds, keys)
    if best is None:
        raise ValueError(f"No valid keyboard geometry for {recording_id}")
    return kd.export_keyboard_map(video, *best[1:], output_dir=output)


def show_keyboard(video_path, keyboard):
    import cv2
    from Module_1_Petroulias.keyboard_detection import extract_frame

    frame = extract_frame(video_path, keyboard["frame_index"])
    # Drawing rectangles and text: https://docs.opencv.org/4.13.0/dc/da5/tutorial_py_drawing_functions.html
    for key in keyboard["keys"]:
        x, y, w, h = key["bbox"]
        color = (0, 210, 0) if key["type"] == "white" else (0, 180, 255)
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), color, 1)
        cv2.putText(
            frame,
            key["note"],
            (x + 1, y + h - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
        )
    x, y, w, h = keyboard["keyboard_bounds"]
    crop = frame[max(0, y - 25) : y + h + 25, x : x + w]
    crop = cv2.resize(crop, (1280, max(180, round(1280 * crop.shape[0] / w))))
    crop = cv2.copyMakeBorder(
        crop, 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25)
    )
    cv2.putText(
        crop,
        "MODULE 1 - KEYBOARD MAPPING | 88 KEYS",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        crop,
        "Press any key to continue",
        (930, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (100, 220, 255),
        1,
    )
    # Display and wait for a key event: https://docs.opencv.org/4.1.1/d7/dfc/group__highgui.html
    cv2.imshow("PianoVision - Module 1: Keyboard and note mapping", crop)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def show_text_screen(title, lines, milliseconds):
    import cv2
    import numpy as np

    # Filled image array: https://numpy.org/doc/stable/reference/generated/numpy.full.html
    canvas = np.full((max(260, 145 + 42 * len(lines)), 1060, 3), 28, dtype=np.uint8)
    # Text drawing: https://docs.opencv.org/4.13.0/dc/da5/tutorial_py_drawing_functions.html
    cv2.putText(
        canvas, title, (24, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 220, 255), 2
    )
    for i, line in enumerate(lines):
        text = line.encode("ascii", errors="replace").decode("ascii")
        cv2.putText(
            canvas,
            text[:95],
            (24, 95 + i * 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67,
            (245, 245, 245),
            1,
        )
    if milliseconds == 0:
        cv2.putText(
            canvas,
            "Press any key to continue / close",
            (24, canvas.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (100, 220, 255),
            1,
        )
    # Display and wait for a key event: https://docs.opencv.org/4.1.1/d7/dfc/group__highgui.html
    cv2.imshow("PianoVision - " + title, canvas)
    cv2.waitKey(milliseconds)
    cv2.destroyAllWindows()


def note_preview(sequence):
    lines = [
        f"{len(sequence['notes'])} note events | onset and duration in seconds",
        "NOTE        ONSET       DURATION",
    ]
    for note in sequence["notes"][:8]:
        lines.append(
            f"{note['note']:<12}{note['start']:>7.3f}       {note['duration']:.3f}"
        )
    return lines


def prediction_lines(result, input_video):
    lines = [f"Input video: {input_video}"]
    if result["status"] != "ranked":
        return lines + ["Insufficient note evidence for recognition."]
    match = result["prediction"]
    lines.extend(
        [
            f"Identified song: {match['title']} - {match['composer']}",
            "Method: Dynamic Time Warping (DTW)",
            "Top 3 matches (similarity score, not probability):",
        ]
    )
    for rank, row in enumerate(result["rankings"]["dtw"][:3], 1):
        lines.append(
            f"{rank}. {row['title']} - {row['composer']}  |  {row['score']:.3f}"
        )
    return lines


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def summarize_batch(rows):
    from Module_4_Polyzos.ensemble import METHODS

    count = len(rows)
    if not count:
        raise ValueError("No attempted videos")
    methods = {}
    for method in (*METHODS, "ensemble"):
        ranks = [
            r.get("evaluation", {}).get("true_ranks", {}).get(method) for r in rows
        ]
        methods[method] = {
            "top1": sum(rank == 1 for rank in ranks) / count,
            "top3": sum(rank is not None and rank <= 3 for rank in ranks) / count,
            "mrr": sum(1 / rank for rank in ranks if rank is not None) / count,
        }
    metrics = [
        r["evaluation"]["note_metrics_unaligned"][0]
        for r in rows
        if r.get("evaluation", {}).get("note_metrics_unaligned")
    ]
    return {
        "attempted": count,
        "ranked": sum(r["status"] == "ranked" for r in rows),
        "methods": methods,
        "note_metrics_count": len(metrics),
        "macro_note_metrics_50ms_unaligned": {
            k: sum(m[k] for m in metrics) / len(metrics)
            for k in ("precision", "recall", "f1")
        }
        if metrics
        else {},
        "videos": rows,
    }


def run_video(
    recording_id,
    output,
    *,
    start=0,
    duration=15,
    samples=120,
    workers=3,
    refresh_geometry=False,
    hybrid=False,
    evaluate=False,
    video_path=None,
    display_video=False,
):
    from Module_2_Sofikitis import pressed_key_detection as detector

    if Path(recording_id).name != recording_id or not recording_id:
        raise ValueError("Expected a recording ID, not a path")
    if (
        not math.isfinite(start)
        or not math.isfinite(duration)
        or start < 0
        or duration <= 0
        or samples < 1
    ):
        raise ValueError("Invalid excerpt or background sample count")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    video_path = (
        Path(video_path)
        if video_path is not None
        else detector.VIDEOS_DIR / f"{recording_id}.mp4"
    )
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    started = perf_counter()
    print(f"\nInput video: {video_path.name}", flush=True)
    print(f"Excerpt: {start:g}s to {start + duration:g}s (audio not used)", flush=True)
    print("\nMODULE 1 - Stamatios Petroulias: Keyboard detection", flush=True)
    if video_path != detector.VIDEOS_DIR / f"{recording_id}.mp4":
        refresh_geometry = True
    keyboard = (
        generate_keyboard_map(recording_id, output, video_path)
        if refresh_geometry
        else detector.load_keyboard_map(recording_id)
    )
    normalize_keyboard_map(keyboard)
    save_json(output / "keyboard_map.json", keyboard)
    print(f"Mapped {len(keyboard['keys'])} piano keys to MIDI pitches.", flush=True)
    if display_video:
        show_keyboard(video_path, keyboard)
    print("\nMODULE 2 - Nikolaos Efraim Sofikitis: Pressed-key detection", flush=True)
    print("Estimating the resting keyboard background...", flush=True)
    detector.estimate_background(
        recording_id,
        samples,
        keyboard_map=keyboard,
        output_dir=output,
        video_path=video_path,
    )
    detector.detect_pressed_keys(
        recording_id,
        start,
        duration,
        keyboard_map=keyboard,
        output_dir=output,
        display_video=display_video,
        video_path=video_path,
    )
    payload = json.loads((output / f"{recording_id}_note_events.json").read_text())
    print("\nMODULE 3 - Aikaterini Maria Tzioumari: Musical transcription", flush=True)
    sequence = transcribe_to_csv(keyboard, payload, output / "query.csv")
    save_json(output / "transcription.json", sequence)
    for line in note_preview(sequence):
        print(line, flush=True)
    if display_video:
        show_text_screen("MODULE 3 - Musical transcription", note_preview(sequence), 0)
    print("\nMODULE 4 - Anargyros Polyzos: Song recognition", flush=True)
    print("Matching the detected sequence against the MIDI library...", flush=True)
    if display_video:
        show_text_screen(
            "MODULE 4 - Song recognition",
            ["Comparing detected notes with the reference music library..."],
            1000,
        )
    result = rank_query(
        read_note_events(output / "query.csv"),
        ROOT / "Data/library/midi",
        workers,
        ROOT / "Data/library/visual_scores" if hybrid else None,
    )
    result.update(
        {
            "recording_id": recording_id,
            "input_video": video_path.name,
            "start_seconds": payload["start_seconds"],
            "end_seconds": payload["end_seconds"],
            "background_samples_requested": samples,
            "geometry_source": "regenerated" if refresh_geometry else "cached",
            "transcription": sequence["summary"],
            "pipeline_elapsed_sec": perf_counter() - started,
        }
    )
    if evaluate:
        from Module_3_Tzioumari.music_transcription import load_reference_notes

        reference = load_reference_notes(
            ROOT / "Data/reference" / f"{recording_id}.mid",
            payload["start_seconds"],
            payload["end_seconds"],
        )
        result["evaluation"] = {
            "note_metrics_unaligned": [
                evaluate_transcription(sequence, reference, t) for t in (0.05, 0.1, 0.2)
            ],
            "true_ranks": {
                method: next(
                    (
                        i
                        for i, row in enumerate(rows, 1)
                        if row["recording_id"] == recording_id
                    ),
                    None,
                )
                for method, rows in result["rankings"].items()
            },
        }
        if "hybrid" in result:
            result["evaluation"]["hybrid_rank"] = next(
                (
                    i
                    for i, row in enumerate(result["hybrid"]["ranking"], 1)
                    if row["recording_id"] == recording_id
                ),
                None,
            )
    save_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording_id", nargs="?", help="Dataset recording ID or MP4 path (default: bundled Sonatine demo)"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start", type=float, help="Start in seconds (demo: 15, supplied input: 0)")
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refresh-geometry", action="store_true")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.start is None:
        args.start = 15 if args.recording_id is None else 0
    if args.recording_id is None:
        args.recording_id = str(ROOT / "Data/demo/Sonatine_Op36.mp4")
    video_path = Path(args.recording_id)
    if video_path.suffix.lower() == ".mp4":
        if not video_path.is_file():
            parser.error(f"Video not found: {video_path}")
        recording_id = video_path.stem
        video_path = video_path.absolute()
    else:
        recording_id = args.recording_id
        video_path = ROOT / "Data/videos" / f"{recording_id}.mp4"
    if (
        args.evaluate
        and not (ROOT / "Data/reference" / f"{recording_id}.mid").is_file()
    ):
        parser.error("--evaluate requires a known dataset recording ID")
    output = args.output or ROOT / "Data/runs" / recording_id
    result = run_video(
        recording_id,
        output,
        start=args.start,
        duration=args.duration,
        samples=args.samples,
        workers=args.workers,
        refresh_geometry=args.refresh_geometry,
        hybrid=args.hybrid,
        evaluate=args.evaluate,
        video_path=video_path,
        display_video=True,
    )
    lines = prediction_lines(result, video_path.name)
    print("\n" + "=" * 65)
    print("PIANOVISION - FINAL RESULT")
    print("=" * 65)
    for line in lines:
        print(line)
    if "hybrid" in result and result["hybrid"]["ranking"]:
        hybrid_match = result["hybrid"]["ranking"][0]
        print(f"Hybrid match: {hybrid_match['title']} - {hybrid_match['composer']}")
    if "evaluation" in result:
        evaluation = result["evaluation"]
        print(f"Reference rank: {evaluation['true_ranks'].get('dtw')}")
        print(f"Note F1 (50 ms): {evaluation['note_metrics_unaligned'][0]['f1']:.2%}")
    print(f"Full results: {output / 'results.json'}", flush=True)
    show_text_screen("MODULE 4 - Final song prediction", lines, 0)


if __name__ == "__main__":
    main()
