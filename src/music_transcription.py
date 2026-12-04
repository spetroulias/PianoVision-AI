"""Combine the keyboard map and visual note events into a musical sequence.

Input contracts are not final yet, so this module accepts:

* keyboard maps in the team-guide format (``video_id``, ``bbox`` as
  ``[x_min, y_min, x_max, y_max]``) and in the current output format of
  ``keyboard_detection.py`` (``recording_id``, ``bbox`` as ``[x, y, w, h]``
  plus a ``polygon``);
* note events that identify their key by ``key_id``, by ``pitch`` or by
  coordinates (``x`` and optionally ``y``).

Both inputs are normalized first; the transcription logic only sees the
normalized form. Events that cannot be assigned to exactly one key are never
guessed: they are reported in ``unmatched_events`` with a reason.

Matching policy for coordinate events:

* ``x`` and ``y`` given: the key whose bounding box contains the point. If a
  black and a white box both contain it, the black key wins, because black
  keys lie on top of white keys. Any other multiple match is ambiguous.
* only ``x`` given: the key whose lane (or, without lanes, whose bounding
  box) satisfies ``x_min <= x < x_max``. More than one match is ambiguous.
"""

import bisect
import json
import math
from pathlib import Path


SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)

# Reasons reported in ``unmatched_events``.
NO_KEY = "no_key"
AMBIGUOUS = "ambiguous"
UNKNOWN_KEY_ID = "unknown_key_id"
PITCH_NOT_ON_KEYBOARD = "pitch_not_on_keyboard"
CONFLICTING_IDENTIFIERS = "conflicting_identifiers"
NO_IDENTIFIER = "no_identifier"
INCOMPLETE_TIMING = "incomplete_timing"


class TranscriptionError(ValueError):
    """Raised when the inputs are invalid or incompatible."""


def pitch_to_name(pitch):
    """Return the display name of a MIDI pitch using sharps (60 -> C4)."""
    if not _is_int(pitch) or not 0 <= pitch <= 127:
        raise TranscriptionError(f"Invalid MIDI pitch: {pitch!r}")
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


# ---------------------------------------------------------------------------
# Input normalization and validation
# ---------------------------------------------------------------------------

def normalize_keyboard_map(keyboard_map):
    """Return the keyboard map in the internal format.

    Keys are returned sorted by pitch, each with ``key_id``, ``pitch``,
    ``type`` (``"black"``/``"white"``), ``bbox`` as
    ``[x_min, y_min, x_max, y_max]`` (exclusive upper bounds) and ``lane``
    as ``[x_min, x_max]`` or ``None``.
    """
    if not isinstance(keyboard_map, dict):
        raise TranscriptionError("Keyboard map must be a dictionary")

    _check_schema_version(keyboard_map, "keyboard map")
    video_id = _video_id(keyboard_map, "keyboard map")
    width, height = _frame_size(keyboard_map, "keyboard map")

    raw_keys = keyboard_map.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise TranscriptionError("Keyboard map has no keys")

    # The current keyboard_detection.py output uses [x, y, w, h].
    default_format = "xywh" if "recording_id" in keyboard_map else "xyxy"
    bbox_format = keyboard_map.get("bbox_format", default_format)
    if bbox_format not in ("xyxy", "xywh"):
        raise TranscriptionError(f"Unknown bbox_format: {bbox_format!r}")

    keys = []
    for index, raw in enumerate(raw_keys):
        if not isinstance(raw, dict):
            raise TranscriptionError(f"Key #{index} must be a dictionary")

        pitch = raw.get("pitch")
        if not _is_int(pitch) or not 0 <= pitch <= 127:
            raise TranscriptionError(f"Key #{index} has invalid pitch {pitch!r}")

        key_id = raw.get("key_id", f"p{pitch}")
        if not isinstance(key_id, str) or not key_id:
            raise TranscriptionError(f"Key #{index} has invalid key_id")

        bbox = _key_bbox(raw, bbox_format, index)
        _check_inside_frame(bbox, width, height, f"Key {key_id}")

        lane = raw.get("lane")
        if lane is not None:
            if (
                not isinstance(lane, (list, tuple)) or len(lane) != 2
                or not all(_is_number(v) for v in lane)
                or lane[1] <= lane[0]
            ):
                raise TranscriptionError(f"Key {key_id} has invalid lane {lane!r}")
            lane = [lane[0], lane[1]]

        key_type = raw.get("type")
        if key_type is None:
            key_type = "black" if pitch % 12 in BLACK_PITCH_CLASSES else "white"
        elif key_type not in ("black", "white"):
            raise TranscriptionError(f"Key {key_id} has invalid type {key_type!r}")

        keys.append({
            "key_id": key_id,
            "pitch": pitch,
            "type": key_type,
            "bbox": bbox,
            "lane": lane,
        })

    _check_unique([k["key_id"] for k in keys], "key_id")
    _check_unique([k["pitch"] for k in keys], "pitch")

    keys.sort(key=lambda k: k["pitch"])

    return {
        "video_id": video_id,
        "frame_width": width,
        "frame_height": height,
        "strike_y": keyboard_map.get("strike_y"),
        "keys": keys,
    }


def normalize_note_events(note_events):
    """Return the note events in the internal format.

    Malformed events raise ``TranscriptionError``. An event whose ``end`` is
    missing (for example, a note still sounding when the video ends) is kept
    with ``end = None`` and later reported as unmatched; its timing is never
    invented.
    """
    if not isinstance(note_events, dict):
        raise TranscriptionError("Note events must be a dictionary")

    _check_schema_version(note_events, "note events")
    video_id = _video_id(note_events, "note events")
    width, height = _frame_size(note_events, "note events", required=False)

    raw_events = note_events.get("events")
    if not isinstance(raw_events, list):
        raise TranscriptionError("Note events must contain an 'events' list")

    events = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, dict):
            raise TranscriptionError(f"Event #{index} must be a dictionary")

        event_id = raw.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise TranscriptionError(f"Event #{index} has no valid event_id")

        start = raw.get("start")
        end = raw.get("end")
        if not _is_number(start) or start < 0:
            raise TranscriptionError(f"Event {event_id} has invalid start {start!r}")
        if end is not None and (not _is_number(end) or end <= start):
            raise TranscriptionError(
                f"Event {event_id} has invalid end {end!r} (start {start})"
            )

        for field in ("x", "y"):
            value = raw.get(field)
            if value is not None and not _is_number(value):
                raise TranscriptionError(f"Event {event_id} has invalid {field}")
        if raw.get("y") is not None and raw.get("x") is None:
            raise TranscriptionError(f"Event {event_id} has y but no x")

        pitch = raw.get("pitch")
        if pitch is not None and (not _is_int(pitch) or not 0 <= pitch <= 127):
            raise TranscriptionError(f"Event {event_id} has invalid pitch")

        events.append({
            "event_id": event_id,
            "start": start,
            "end": end,
            "key_id": raw.get("key_id"),
            "pitch": pitch,
            "x": raw.get("x"),
            "y": raw.get("y"),
        })

    return {
        "video_id": video_id,
        "frame_width": width,
        "frame_height": height,
        "strike_y": note_events.get("strike_y"),
        "events": events,
    }


def check_compatibility(keyboard, events):
    """Reject normalized inputs that describe different videos or layouts."""
    if keyboard["video_id"] != events["video_id"]:
        raise TranscriptionError(
            f"video_id mismatch: keyboard map {keyboard['video_id']!r}, "
            f"note events {events['video_id']!r}"
        )

    if events["frame_width"] is not None and (
        (keyboard["frame_width"], keyboard["frame_height"])
        != (events["frame_width"], events["frame_height"])
    ):
        raise TranscriptionError(
            "Frame size mismatch: keyboard map "
            f"{keyboard['frame_width']}x{keyboard['frame_height']}, note events "
            f"{events['frame_width']}x{events['frame_height']}"
        )

    # Real-footage maps may have no strike line; compare only when both do.
    if (
        keyboard["strike_y"] is not None and events["strike_y"] is not None
        and keyboard["strike_y"] != events["strike_y"]
    ):
        raise TranscriptionError(
            f"strike_y mismatch: keyboard map {keyboard['strike_y']}, "
            f"note events {events['strike_y']}"
        )


def remove_duplicate_events(events):
    """Drop events whose ``event_id`` repeats with identical content.

    Returns ``(unique_events, removed_ids)``. The same ``event_id`` with
    different content is an error. Distinct events with the same pitch are
    legitimate repeated notes and are always kept.
    """
    seen = {}
    unique = []
    removed = []

    for event in events:
        previous = seen.get(event["event_id"])
        if previous is None:
            seen[event["event_id"]] = event
            unique.append(event)
        elif previous == event:
            removed.append(event["event_id"])
        else:
            raise TranscriptionError(
                f"Conflicting events share event_id {event['event_id']!r}"
            )

    return unique, removed


# ---------------------------------------------------------------------------
# Matching events to keys
# ---------------------------------------------------------------------------

def match_event(event, keys):
    """Return ``(key, None)`` for a unique match or ``(None, reason)``."""
    by_id = None
    if event["key_id"] is not None:
        by_id = next((k for k in keys if k["key_id"] == event["key_id"]), None)
        if by_id is None:
            return None, UNKNOWN_KEY_ID

    by_pitch = None
    if event["pitch"] is not None:
        by_pitch = next((k for k in keys if k["pitch"] == event["pitch"]), None)
        if by_pitch is None:
            return None, PITCH_NOT_ON_KEYBOARD

    if by_id is not None and by_pitch is not None and by_id is not by_pitch:
        return None, CONFLICTING_IDENTIFIERS

    # Explicit identifiers take precedence over coordinates.
    if by_id is not None or by_pitch is not None:
        return by_id or by_pitch, None

    if event["x"] is None:
        return None, NO_IDENTIFIER

    if event["y"] is not None:
        candidates = _keys_containing_point(keys, event["x"], event["y"])
        if len(candidates) == 2:
            # A black key covers part of the neighboring white key.
            black = [k for k in candidates if k["type"] == "black"]
            if len(black) == 1:
                candidates = black
    else:
        candidates = _keys_in_lane(keys, event["x"])

    if not candidates:
        return None, NO_KEY
    if len(candidates) > 1:
        return None, AMBIGUOUS
    return candidates[0], None


def _keys_containing_point(keys, x, y):
    return [
        k for k in keys
        if k["bbox"][0] <= x < k["bbox"][2] and k["bbox"][1] <= y < k["bbox"][3]
    ]


def _keys_in_lane(keys, x):
    matches = []
    for key in keys:
        x_min, x_max = key["lane"] if key["lane"] else key["bbox"][0::2]
        if x_min <= x < x_max:
            matches.append(key)
    return matches


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------

def transcribe_notes(keyboard_map, note_events):
    """Map visual events to musical pitches and durations.

    Returns a dictionary with ``notes`` (sorted by start time, then pitch),
    ``unmatched_events`` (each with a ``reason``), ``removed_duplicates``
    and a ``summary`` of counts. Times are absolute seconds from the start
    of the video.
    """
    keyboard = normalize_keyboard_map(keyboard_map)
    events = normalize_note_events(note_events)
    check_compatibility(keyboard, events)

    unique_events, removed = remove_duplicate_events(events["events"])

    notes = []
    unmatched = []

    for event in unique_events:
        if event["end"] is None:
            unmatched.append(_unmatched(event, INCOMPLETE_TIMING))
            continue

        key, reason = match_event(event, keyboard["keys"])
        if key is None:
            unmatched.append(_unmatched(event, reason))
            continue

        notes.append({
            "event_id": event["event_id"],
            "key_id": key["key_id"],
            "pitch": key["pitch"],
            "note": pitch_to_name(key["pitch"]),
            "start": event["start"],
            "end": event["end"],
            "duration": event["end"] - event["start"],
        })

    # Deterministic order: time, then pitch for simultaneous notes.
    notes.sort(key=lambda n: (n["start"], n["pitch"], n["end"], n["event_id"]))
    unmatched.sort(key=lambda u: (u["start"], u["event_id"]))

    total = len(unique_events)
    return {
        "schema_version": SCHEMA_VERSION,
        "video_id": keyboard["video_id"],
        "notes": notes,
        "unmatched_events": unmatched,
        "removed_duplicates": removed,
        "summary": {
            "total_events": total,
            "matched": len(notes),
            "unmatched": len(unmatched),
            "unmatched_rate": len(unmatched) / total if total else 0.0,
        },
    }


def _unmatched(event, reason):
    entry = {k: v for k, v in event.items() if v is not None}
    entry["reason"] = reason
    return entry


# ---------------------------------------------------------------------------
# Optional noise filtering
# ---------------------------------------------------------------------------

def filter_notes(sequence, max_gap=None, min_duration=None):
    """Return a copy of ``sequence`` with optional noise filters applied.

    Filters run in this order, and each is skipped when its value is None:

    1. ``max_gap``: notes of the same pitch separated by at most ``max_gap``
       seconds (or overlapping) are merged into one note. This repairs a
       press split in two by a brief detection dropout. In the PianoVAM
       reference MIDI, under 1% of real repeated notes follow each other
       within 50 ms.
    2. ``min_duration``: notes shorter than ``min_duration`` seconds are
       removed. Use with care: in PianoVAM about 16% of real notes last less
       than 50 ms.

    With frame-quantized times, choose thresholds halfway between frame
    multiples (for example ``1.5 / fps``) to avoid floating-point ties.
    The changes are listed in ``filtering`` so that no note disappears
    silently. ``summary`` still describes the events before filtering.
    """
    for name, value in (("max_gap", max_gap), ("min_duration", min_duration)):
        if value is not None and (not _is_number(value) or value < 0):
            raise TranscriptionError(f"Invalid {name} {value!r}")

    notes = [dict(n) for n in sequence["notes"]]
    merged = []
    removed_short = []

    if max_gap is not None:
        notes, merged = _merge_split_notes(notes, max_gap)

    if min_duration is not None:
        removed_short = [n["event_id"] for n in notes if n["duration"] < min_duration]
        notes = [n for n in notes if n["duration"] >= min_duration]

    notes.sort(key=lambda n: (n["start"], n["pitch"], n["end"], n["event_id"]))

    result = dict(sequence)
    result["notes"] = notes
    result["filtering"] = {
        "max_gap": max_gap,
        "min_duration": min_duration,
        "merged": merged,
        "removed_short": removed_short,
    }
    return result


def group_chords(sequence, onset_window=0.05):
    """Return a copy of ``sequence`` with notes grouped by near-equal onset.

    Notes are taken in time order. A note joins the current group if its
    onset is at most ``onset_window`` seconds after the group's **first**
    onset; otherwise it starts a new group. Anchoring on the first onset
    keeps a fast run of single notes from chaining into one long group.

    Every note belongs to exactly one group; a single note is a group of
    size 1. ``notes`` keeps the order of ``transcribe_notes`` and the groups
    are added as ``chords``:

    * ``chord_id``: ``"c0001"``, ``"c0002"``, ... in time order;
    * ``start``: first onset; ``end``: latest end of its notes;
    * ``pitches`` / ``note_names``: distinct pitches, ascending;
    * ``event_ids``: the grouped notes, in the order of ``notes``;
    * ``size``: number of distinct pitches.

    The 50 ms default comes from the PianoVAM reference MIDI: gaps between
    consecutive onsets are mostly below 30 ms (notes of one chord) or above
    80 ms (successive notes), with few in between.
    """
    if not _is_number(onset_window) or onset_window < 0:
        raise TranscriptionError(f"Invalid onset_window {onset_window!r}")

    notes = sorted(
        sequence["notes"],
        key=lambda n: (n["start"], n["pitch"], n["end"], n["event_id"]),
    )

    groups = []
    for note in notes:
        # The small epsilon keeps frame-quantized onsets on the boundary inside.
        if groups and note["start"] - groups[-1][0]["start"] <= onset_window + 1e-9:
            groups[-1].append(note)
        else:
            groups.append([note])

    chords = []
    for index, members in enumerate(groups, start=1):
        pitches = sorted({n["pitch"] for n in members})
        chords.append({
            "chord_id": f"c{index:04d}",
            "start": members[0]["start"],
            "end": max(n["end"] for n in members),
            "pitches": pitches,
            "note_names": [pitch_to_name(p) for p in pitches],
            "event_ids": [n["event_id"] for n in members],
            "size": len(pitches),
        })

    result = dict(sequence)
    result["notes"] = notes
    result["chords"] = chords
    result["chord_onset_window"] = onset_window
    return result


def _merge_split_notes(notes, max_gap):
    """Merge same-pitch notes separated by at most ``max_gap`` seconds."""
    notes = sorted(notes, key=lambda n: (n["pitch"], n["start"], n["end"], n["event_id"]))
    result = []
    merged = []
    current = None
    absorbed = []

    def close():
        if current is not None:
            current["duration"] = current["end"] - current["start"]
            result.append(current)
            if absorbed:
                merged.append({"event_id": current["event_id"], "absorbed": list(absorbed)})

    for note in notes:
        if (
            current is not None and note["pitch"] == current["pitch"]
            and note["start"] - current["end"] <= max_gap
        ):
            current["end"] = max(current["end"], note["end"])
            absorbed.append(note["event_id"])
        else:
            close()
            current = note
            absorbed = []
    close()

    merged.sort(key=lambda m: m["event_id"])
    return result, merged


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def save_sequence_json(sequence, path):
    """Write a musical sequence to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(sequence, file, indent=4)


def save_sequence_midi(sequence, path, velocity=80, program=0):
    """Write the notes of a musical sequence to a MIDI file.

    The video does not show how hard keys are pressed, so every note gets the
    same velocity.
    """
    import pretty_midi

    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=program, name="Piano")
    for note in sequence["notes"]:
        piano.notes.append(pretty_midi.Note(
            velocity=velocity,
            pitch=note["pitch"],
            start=float(note["start"]),
            end=float(note["end"]),
        ))
    midi.instruments.append(piano)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


# ---------------------------------------------------------------------------
# Evaluation against reference notes
# ---------------------------------------------------------------------------

def load_reference_notes(midi_path, start=None, end=None):
    """Return the notes of a reference MIDI file sorted by start and pitch.

    Each note is ``{"pitch", "start", "end"}`` in seconds. Drum tracks are
    skipped. ``start``/``end`` keep only notes whose onset lies in
    ``[start, end)``, for evaluating an excerpt of a long recording.
    """
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [
        {"pitch": n.pitch, "start": float(n.start), "end": float(n.end)}
        for instrument in midi.instruments if not instrument.is_drum
        for n in instrument.notes
        if (start is None or n.start >= start) and (end is None or n.start < end)
    ]
    notes.sort(key=lambda n: (n["start"], n["pitch"], n["end"]))
    return notes


def evaluate_transcription(sequence, reference_notes, onset_tolerance=0.05):
    """Compare transcribed notes with ground-truth notes.

    Matching is one-to-one and greedy by onset difference (ties broken
    deterministically). Two matchings are computed:

    * note level: same pitch and ``|onset difference| <= onset_tolerance``;
      gives precision, recall, F1 and onset/duration mean absolute errors.
    * onset only: pitch ignored, same pairs preferred; ``pitch_accuracy`` is
      the fraction of these pairs whose pitch is correct.

    Offsets do not affect matching; duration error is reported separately.
    The default 50 ms tolerance is the usual one for onset-only evaluation;
    at 30 fps one frame lasts about 33 ms.
    """
    if not _is_number(onset_tolerance) or onset_tolerance < 0:
        raise TranscriptionError(f"Invalid onset tolerance {onset_tolerance!r}")

    estimated = sequence["notes"]
    pairs = _match_onsets(estimated, reference_notes, onset_tolerance, same_pitch=True)

    n_est = len(estimated)
    n_ref = len(reference_notes)
    n_match = len(pairs)
    precision = n_match / n_est if n_est else 0.0
    recall = n_match / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    onset_errors = [abs(e["start"] - r["start"]) for e, r in pairs]
    duration_errors = [
        abs((e["end"] - e["start"]) - (r["end"] - r["start"])) for e, r in pairs
    ]

    loose = _match_onsets(estimated, reference_notes, onset_tolerance, same_pitch=False)
    correct_pitch = sum(1 for e, r in loose if e["pitch"] == r["pitch"])

    summary = sequence.get("summary", {})
    return {
        "onset_tolerance": onset_tolerance,
        "estimated_notes": n_est,
        "reference_notes": n_ref,
        "matched_notes": n_match,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "onset_mae": _mean(onset_errors),
        "duration_mae": _mean(duration_errors),
        "onset_matched_pairs": len(loose),
        "pitch_accuracy": correct_pitch / len(loose) if loose else None,
        "unmatched_event_rate": summary.get("unmatched_rate"),
    }


def shift_notes(notes, offset):
    """Return copies of ``notes`` with ``start`` and ``end`` moved by ``offset`` s."""
    return [dict(n, start=n["start"] + offset, end=n["end"] + offset) for n in notes]


def estimate_offset(sequence, reference_notes, max_offset=2.0, onset_tolerance=0.05):
    """Estimate the time offset between a transcription and its reference.

    ``offset`` is video time minus reference time: the reference matches the
    transcription best after ``shift_notes(reference_notes, offset)``.

    For every pair of an estimated and a reference note with the same pitch
    whose onsets differ by at most ``max_offset``, the difference is
    collected. A true offset makes many differences agree, so the offset is
    the window of width ``2 * onset_tolerance`` holding the most differences,
    refined to their median. Repeated musical patterns can create other
    peaks, so the best peak at least ``2 * onset_tolerance`` away is also
    reported: when ``peak_ratio`` (best / second count) is close to 1, the
    estimate is unreliable. It is None when there is no second peak.

    Returns ``offset`` (None if no same-pitch pair exists), the peak counts,
    and F1 at offset 0 and at the estimated offset.
    """
    for name, value in (("max_offset", max_offset), ("onset_tolerance", onset_tolerance)):
        if not _is_number(value) or value <= 0:
            raise TranscriptionError(f"Invalid {name} {value!r}")

    estimated = sequence["notes"]
    ref_by_pitch = {}
    for ref in reference_notes:
        ref_by_pitch.setdefault(ref["pitch"], []).append(ref["start"])
    for starts in ref_by_pitch.values():
        starts.sort()

    diffs = []
    for est in estimated:
        starts = ref_by_pitch.get(est["pitch"], [])
        first = bisect.bisect_left(starts, est["start"] - max_offset)
        last = bisect.bisect_right(starts, est["start"] + max_offset)
        diffs.extend(est["start"] - s for s in starts[first:last])
    diffs.sort()

    result = {
        "offset": None,
        "max_offset": max_offset,
        "onset_tolerance": onset_tolerance,
        "pairs": len(diffs),
        "peak_count": 0,
        "second_offset": None,
        "second_count": 0,
        "peak_ratio": None,
        "f1_at_zero": evaluate_transcription(sequence, reference_notes, onset_tolerance)["f1"],
        "f1_at_offset": None,
    }
    if not diffs:
        return result

    # Count the differences in each window [d_i, d_i + width] (two pointers).
    width = 2 * onset_tolerance
    windows = []  # (count, center)
    end = 0
    for i, start in enumerate(diffs):
        while end < len(diffs) and diffs[end] <= start + width:
            end += 1
        windows.append((end - i, start + onset_tolerance))

    best_count, best_center = max(windows, key=lambda w: (w[0], -abs(w[1])))
    inside = [d for d in diffs if abs(d - best_center) <= onset_tolerance]
    offset = inside[len(inside) // 2] if len(inside) % 2 else (
        (inside[len(inside) // 2 - 1] + inside[len(inside) // 2]) / 2
    )

    others = [w for w in windows if abs(w[1] - best_center) > width]
    if others:
        second_count, second_center = max(others, key=lambda w: (w[0], -abs(w[1])))
        result["second_offset"] = second_center
        result["second_count"] = second_count
        result["peak_ratio"] = best_count / second_count
    # Without a second peak, peak_ratio stays None (no competing offset).
    result["offset"] = offset
    result["peak_count"] = best_count
    result["f1_at_offset"] = evaluate_transcription(
        sequence, shift_notes(reference_notes, offset), onset_tolerance
    )["f1"]
    return result


def _match_onsets(estimated, reference, tolerance, same_pitch):
    """Greedy one-to-one matching of notes by onset difference."""
    # Only reference notes inside the onset window can match; find them by
    # binary search so that long recordings stay fast.
    order = sorted(range(len(reference)), key=lambda j: reference[j]["start"])
    ref_starts = [reference[j]["start"] for j in order]

    candidates = []
    for i, est in enumerate(estimated):
        first = bisect.bisect_left(ref_starts, est["start"] - tolerance)
        last = bisect.bisect_right(ref_starts, est["start"] + tolerance)
        for j in order[first:last]:
            ref = reference[j]
            pitch_differs = est["pitch"] != ref["pitch"]
            if same_pitch and pitch_differs:
                continue
            diff = abs(est["start"] - ref["start"])
            if diff <= tolerance:
                candidates.append((pitch_differs, diff, i, j))

    candidates.sort()
    used_est, used_ref, pairs = set(), set(), []
    for _, _, i, j in candidates:
        if i not in used_est and j not in used_ref:
            used_est.add(i)
            used_ref.add(j)
            pairs.append((estimated[i], reference[j]))
    return pairs


def _mean(values):
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_number(value):
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_schema_version(data, name):
    # Missing version is accepted: the current keyboard map has none yet.
    version = data.get("schema_version")
    if version is not None and version not in SUPPORTED_SCHEMA_VERSIONS:
        raise TranscriptionError(f"Unsupported {name} schema_version {version!r}")


def _video_id(data, name):
    video_id = data.get("video_id", data.get("recording_id"))
    if not isinstance(video_id, str) or not video_id:
        raise TranscriptionError(f"The {name} has no video_id")
    return video_id


def _frame_size(data, name, required=True):
    width = data.get("frame_width", data.get("image_width"))
    height = data.get("frame_height", data.get("image_height"))

    if width is None and height is None and not required:
        return None, None
    if not (_is_int(width) and _is_int(height) and width > 0 and height > 0):
        raise TranscriptionError(f"The {name} has an invalid frame size")
    return width, height


def _key_bbox(raw, bbox_format, index):
    polygon = raw.get("polygon")
    if polygon is not None:
        # The polygon is unambiguous regardless of the bbox convention.
        try:
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
        except (TypeError, IndexError, KeyError):
            raise TranscriptionError(f"Key #{index} has an invalid polygon")
        bbox = [min(xs), min(ys), max(xs), max(ys)]
    else:
        bbox = raw.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise TranscriptionError(f"Key #{index} has an invalid bbox")
        bbox = list(bbox)
        if bbox_format == "xywh":
            bbox = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]

    if not all(_is_number(v) for v in bbox) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise TranscriptionError(f"Key #{index} has an invalid bbox {bbox!r}")
    return bbox


def _check_inside_frame(bbox, width, height, label):
    x_min, y_min, x_max, y_max = bbox
    if x_min < 0 or y_min < 0 or x_max > width or y_max > height:
        raise TranscriptionError(f"{label} bbox {bbox} is outside the frame")


def _check_unique(values, field):
    seen = set()
    for value in values:
        if value in seen:
            raise TranscriptionError(f"Duplicate {field} in keyboard map: {value!r}")
        seen.add(value)
