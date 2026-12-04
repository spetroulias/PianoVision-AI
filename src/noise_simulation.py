"""Simulate noisy visual transcriptions from reference MIDI.

Real note events from video do not exist yet, so this module produces
plausible ones from the reference MIDI of each PianoVAM recording. It is used
to study how detection errors affect the transcription metrics and to compare
noise filters before real data arrives.

The simulated detector sees the keyboard only at frame times ``k / fps``:

* a note is visible in every frame whose time lies in ``[start, end)``;
  a note shorter than one frame interval may fall between frames and vanish;
* its onset is the first visible frame and its end is the frame after the
  last visible one;
* on top of this, random errors are added (see ``NOISE_LEVELS``).

The error model and its rates are assumptions, not measurements. Results on
simulated noise show trends; they do not predict accuracy on real video.

Run the filter comparison with::

    python -m src.noise_simulation --fps 30
"""

import argparse
import math
import random
from pathlib import Path

from src.music_transcription import (
    evaluate_transcription,
    filter_notes,
    load_reference_notes,
    pitch_to_name,
)


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "data" / "reference"

LOWEST_PITCH = 21   # A0
HIGHEST_PITCH = 108  # C8

# Rates per reference note; jitter is the standard deviation in frames.
NOISE_LEVELS = {
    "frames_only": {},
    "low": {
        "drop_rate": 0.05, "split_rate": 0.05, "onset_jitter_frames": 0.5,
        "false_positive_rate": 0.05, "pitch_error_rate": 0.02,
    },
    "medium": {
        "drop_rate": 0.10, "split_rate": 0.10, "onset_jitter_frames": 1.0,
        "false_positive_rate": 0.10, "pitch_error_rate": 0.05,
    },
    "high": {
        "drop_rate": 0.20, "split_rate": 0.20, "onset_jitter_frames": 1.5,
        "false_positive_rate": 0.20, "pitch_error_rate": 0.10,
    },
}


def simulate_detection(
    reference_notes,
    fps=30.0,
    seed=0,
    drop_rate=0.0,
    split_rate=0.0,
    onset_jitter_frames=0.0,
    false_positive_rate=0.0,
    pitch_error_rate=0.0,
    video_id="simulated",
):
    """Return a musical sequence as a noisy video-based detector might see it.

    Errors, each applied independently per reference note:

    * ``drop_rate``: the note is missed (e.g. hidden by the hand);
    * ``pitch_error_rate``: the note is assigned to a key 1 or 2 semitones away;
    * ``onset_jitter_frames``: the whole note shifts by a whole number of
      frames, drawn from a normal distribution with this standard deviation;
    * ``split_rate``: a note is split in two by a dropout of 1 or 2 frames,
      if it is long enough to leave at least one frame on each side;
    * ``false_positive_rate``: a spurious 1- or 2-frame note appears on a
      neighboring key near the onset (e.g. a finger resting on a key).

    The same ``seed`` always gives the same result.
    """
    if not fps > 0:
        raise ValueError(f"Invalid fps {fps!r}")
    for name, value in (
        ("drop_rate", drop_rate), ("split_rate", split_rate),
        ("false_positive_rate", false_positive_rate),
        ("pitch_error_rate", pitch_error_rate),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}")
    if onset_jitter_frames < 0:
        raise ValueError("onset_jitter_frames must not be negative")

    rng = random.Random(seed)
    pieces = []  # (pitch, first_frame, last_frame), frames inclusive

    for ref in sorted(reference_notes, key=lambda n: (n["start"], n["pitch"], n["end"])):
        # Draw every random value up front so that one error type does not
        # change the random sequence seen by the others.
        dropped = rng.random() < drop_rate
        wrong_pitch = rng.random() < pitch_error_rate
        pitch_shift = rng.choice((-2, -1, 1, 2))
        shift = round(rng.gauss(0, onset_jitter_frames)) if onset_jitter_frames else 0
        split = rng.random() < split_rate
        split_position = rng.random()
        gap = rng.choice((1, 2))
        false_positive = rng.random() < false_positive_rate
        fp_pitch_shift = rng.choice((-2, -1, 1, 2))
        fp_offset = rng.randint(-3, 3)
        fp_length = rng.choice((1, 2))

        first, last = _visible_frames(ref["start"], ref["end"], fps)

        if false_positive and first is not None:
            fp_first = max(0, first + fp_offset)
            fp_pitch = _clamp_pitch(ref["pitch"] + fp_pitch_shift)
            pieces.append((fp_pitch, fp_first, fp_first + fp_length - 1))

        if dropped or first is None:
            continue

        pitch = _clamp_pitch(ref["pitch"] + pitch_shift) if wrong_pitch else ref["pitch"]
        first, last = first + shift, last + shift
        if last < 0:
            continue
        first = max(0, first)

        if split and last - first >= gap + 1:
            # Frames cut .. cut + gap - 1 are lost; both pieces keep >= 1 frame.
            cut = first + 1 + int(split_position * (last - gap - first))
            pieces.append((pitch, first, cut - 1))
            pieces.append((pitch, cut + gap, last))
        else:
            pieces.append((pitch, first, last))

    pieces.sort(key=lambda p: (p[1], p[0], p[2]))
    notes = []
    for index, (pitch, first, last) in enumerate(pieces):
        start = first / fps
        end = (last + 1) / fps
        notes.append({
            "event_id": f"s{index:06d}",
            "pitch": pitch,
            "note": pitch_to_name(pitch),
            "start": start,
            "end": end,
            "duration": end - start,
        })

    return {
        "schema_version": 1,
        "video_id": video_id,
        "notes": notes,
        "unmatched_events": [],
        "removed_duplicates": [],
        "summary": {
            "total_events": len(notes), "matched": len(notes),
            "unmatched": 0, "unmatched_rate": 0.0,
        },
    }


def _visible_frames(start, end, fps):
    """Return the first and last frame index with time in [start, end)."""
    first = math.ceil(start * fps - 1e-9)
    last = math.ceil(end * fps - 1e-9) - 1
    if last < first:
        return None, None
    return first, last


def _clamp_pitch(pitch):
    return min(HIGHEST_PITCH, max(LOWEST_PITCH, pitch))


# ---------------------------------------------------------------------------
# Filter comparison experiment
# ---------------------------------------------------------------------------

def filter_configurations(fps):
    """Filter settings to compare, with thresholds between frame multiples."""
    frame = 1 / fps
    return {
        "none": {},
        "merge<=1f": {"max_gap": 1.5 * frame},
        "merge<=2f": {"max_gap": 2.5 * frame},
        "drop1f": {"min_duration": 1.5 * frame},
        "merge<=2f+drop1f": {"max_gap": 2.5 * frame, "min_duration": 1.5 * frame},
        "merge<=2f+drop2f": {"max_gap": 2.5 * frame, "min_duration": 2.5 * frame},
    }


def run_experiment(reference_dir=REFERENCE_DIR, fps=30.0, seed=0, onset_tolerance=None):
    """Return micro-averaged precision/recall/F1 per noise level and filter."""
    if onset_tolerance is None:
        onset_tolerance = 2 / fps  # two frame intervals, as in the team guide

    paths = sorted(Path(reference_dir).glob("*.mid"))
    if not paths:
        raise FileNotFoundError(f"No reference MIDI files in {reference_dir}")
    references = [load_reference_notes(p) for p in paths]
    configs = filter_configurations(fps)

    results = {}
    for level, noise in NOISE_LEVELS.items():
        totals = {name: [0, 0, 0] for name in configs}  # matched, estimated, reference
        for file_index, reference in enumerate(references):
            simulated = simulate_detection(reference, fps=fps, seed=seed + file_index, **noise)
            for name, config in configs.items():
                metrics = evaluate_transcription(
                    filter_notes(simulated, **config), reference, onset_tolerance
                )
                totals[name][0] += metrics["matched_notes"]
                totals[name][1] += metrics["estimated_notes"]
                totals[name][2] += metrics["reference_notes"]
        results[level] = {name: _micro_scores(*counts) for name, counts in totals.items()}

    return {
        "fps": fps,
        "onset_tolerance": onset_tolerance,
        "files": len(paths),
        "reference_notes": sum(len(r) for r in references),
        "results": results,
    }


def _micro_scores(matched, estimated, reference):
    precision = matched / estimated if estimated else 0.0
    recall = matched / reference if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=None,
                        help="onset tolerance in seconds (default: two frames)")
    args = parser.parse_args()

    report = run_experiment(fps=args.fps, seed=args.seed, onset_tolerance=args.tolerance)
    print(
        f"{report['files']} files, {report['reference_notes']} reference notes, "
        f"{report['fps']:g} fps, onset tolerance {report['onset_tolerance'] * 1000:.0f} ms"
    )

    names = list(filter_configurations(args.fps))
    width = max(len(n) for n in names) + 2
    print("\nF1 (precision / recall)")
    print("noise".ljust(12) + "".join(n.rjust(width + 8) for n in names))
    for level, scores in report["results"].items():
        row = level.ljust(12)
        for name in names:
            s = scores[name]
            row += f"{s['f1']:.3f} ({s['precision']:.2f}/{s['recall']:.2f})".rjust(width + 8)
        print(row)


if __name__ == "__main__":
    main()
