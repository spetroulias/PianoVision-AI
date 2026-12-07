"""Combine the keyboard map and visual note events into a musical sequence."""

import bisect
import json
import math
from pathlib import Path


SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = (1,)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)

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
    if not _is_int(pitch) or not 0 <= pitch <= 127:
        raise TranscriptionError(f"Invalid MIDI pitch: {pitch!r}")
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


def normalize_keyboard_map(keyboard_map):
    if not isinstance(keyboard_map, dict):
        raise TranscriptionError("Keyboard map must be a dictionary")

    _check_schema_version(keyboard_map, "keyboard map")
    video_id = _video_id(keyboard_map, "keyboard map")
    width, height = _frame_size(keyboard_map, "keyboard map")

    raw_keys = keyboard_map.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise TranscriptionError("Keyboard map has no keys")

    default_format = "xyxy"
    if "recording_id" in keyboard_map:
        default_format = "xywh"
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
                not isinstance(lane, (list, tuple))
                or len(lane) != 2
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

        keys.append(
            {
                "key_id": key_id,
                "pitch": pitch,
                "type": key_type,
                "bbox": bbox,
                "lane": lane,
            }
        )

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

        events.append(
            {
                "event_id": event_id,
                "start": start,
                "end": end,
                "key_id": raw.get("key_id"),
                "pitch": pitch,
                "x": raw.get("x"),
                "y": raw.get("y"),
            }
        )

    return {
        "video_id": video_id,
        "frame_width": width,
        "frame_height": height,
        "strike_y": note_events.get("strike_y"),
        "events": events,
    }


def check_compatibility(keyboard, events):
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

    if (
        keyboard["strike_y"] is not None
        and events["strike_y"] is not None
        and keyboard["strike_y"] != events["strike_y"]
    ):
        raise TranscriptionError(
            f"strike_y mismatch: keyboard map {keyboard['strike_y']}, "
            f"note events {events['strike_y']}"
        )


def remove_duplicate_events(events):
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


def match_event(event, keys):
    by_id = None
    if event["key_id"] is not None:
        for key in keys:
            if key["key_id"] == event["key_id"]:
                by_id = key
                break
        if by_id is None:
            return None, UNKNOWN_KEY_ID

    by_pitch = None
    if event["pitch"] is not None:
        for key in keys:
            if key["pitch"] == event["pitch"]:
                by_pitch = key
                break
        if by_pitch is None:
            return None, PITCH_NOT_ON_KEYBOARD

    if by_id is not None and by_pitch is not None and by_id is not by_pitch:
        return None, CONFLICTING_IDENTIFIERS

    if by_id is not None or by_pitch is not None:
        return by_id or by_pitch, None

    if event["x"] is None:
        return None, NO_IDENTIFIER

    if event["y"] is not None:
        candidates = _keys_containing_point(keys, event["x"], event["y"])
        if len(candidates) == 2:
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
    matches = []
    for key in keys:
        left, top, right, bottom = key["bbox"]
        if left <= x < right and top <= y < bottom:
            matches.append(key)
    return matches


def _keys_in_lane(keys, x):
    matches = []
    for key in keys:
        if key["lane"]:
            x_min, x_max = key["lane"]
        else:
            x_min = key["bbox"][0]
            x_max = key["bbox"][2]
        if x_min <= x < x_max:
            matches.append(key)
    return matches


def transcribe_notes(keyboard_map, note_events):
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

        notes.append(
            {
                "event_id": event["event_id"],
                "key_id": key["key_id"],
                "pitch": key["pitch"],
                "note": pitch_to_name(key["pitch"]),
                "start": event["start"],
                "end": event["end"],
                "duration": event["end"] - event["start"],
            }
        )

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


def filter_notes(sequence, max_gap=None, min_duration=None):
    for name, value in (("max_gap", max_gap), ("min_duration", min_duration)):
        if value is not None and (not _is_number(value) or value < 0):
            raise TranscriptionError(f"Invalid {name} {value!r}")

    notes = [dict(n) for n in sequence["notes"]]
    merged = []
    removed_short = []

    if max_gap is not None:
        notes, merged = _merge_split_notes(notes, max_gap)

    if min_duration is not None:
        kept_notes = []
        for note in notes:
            if note["duration"] < min_duration:
                removed_short.append(note["event_id"])
            if note["duration"] >= min_duration:
                kept_notes.append(note)
        notes = kept_notes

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
    if not _is_number(onset_window) or onset_window < 0:
        raise TranscriptionError(f"Invalid onset_window {onset_window!r}")

    notes = sorted(
        sequence["notes"],
        key=lambda n: (n["start"], n["pitch"], n["end"], n["event_id"]),
    )

    groups = []
    for note in notes:
        if groups and note["start"] - groups[-1][0]["start"] <= onset_window + 1e-9:
            groups[-1].append(note)
        else:
            groups.append([note])

    chords = []
    for index, members in enumerate(groups, start=1):
        pitches = sorted({n["pitch"] for n in members})
        chords.append(
            {
                "chord_id": f"c{index:04d}",
                "start": members[0]["start"],
                "end": max(n["end"] for n in members),
                "pitches": pitches,
                "note_names": [pitch_to_name(p) for p in pitches],
                "event_ids": [n["event_id"] for n in members],
                "size": len(pitches),
            }
        )

    result = dict(sequence)
    result["notes"] = notes
    result["chords"] = chords
    result["chord_onset_window"] = onset_window
    return result


def _merge_split_notes(notes, max_gap):
    notes = sorted(
        notes, key=lambda n: (n["pitch"], n["start"], n["end"], n["event_id"])
    )
    result = []
    merged = []
    current = None
    absorbed = []

    def close():
        if current is not None:
            current["duration"] = current["end"] - current["start"]
            result.append(current)
            if absorbed:
                merged.append(
                    {"event_id": current["event_id"], "absorbed": list(absorbed)}
                )

    for note in notes:
        if (
            current is not None
            and note["pitch"] == current["pitch"]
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


def save_sequence_json(sequence, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(sequence, file, indent=4)


def save_sequence_midi(sequence, path, velocity=80, program=0):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=program, name="Piano")
    for note in sequence["notes"]:
        piano.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=note["pitch"],
                start=float(note["start"]),
                end=float(note["end"]),
            )
        )
    midi.instruments.append(piano)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def load_reference_notes(midi_path, start=None, end=None):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    notes = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            if (start is None or note.start >= start) and (
                end is None or note.start < end
            ):
                notes.append(
                    {
                        "pitch": note.pitch,
                        "start": float(note.start),
                        "end": float(note.end),
                    }
                )
    notes.sort(key=lambda n: (n["start"], n["pitch"], n["end"]))
    return notes


# Note-level precision, recall and F1 conventions: https://mir-eval.readthedocs.io/stable/api/transcription.html
def evaluate_transcription(sequence, reference_notes, onset_tolerance=0.05):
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
    return [dict(n, start=n["start"] + offset, end=n["end"] + offset) for n in notes]


def estimate_offset(sequence, reference_notes, max_offset=2.0, onset_tolerance=0.05):
    for name, value in (
        ("max_offset", max_offset),
        ("onset_tolerance", onset_tolerance),
    ):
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
        # Binary search over onset ranges: https://docs.python.org/3/library/bisect.html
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
        "f1_at_zero": evaluate_transcription(
            sequence, reference_notes, onset_tolerance
        )["f1"],
        "f1_at_offset": None,
    }
    if not diffs:
        return result

    width = 2 * onset_tolerance
    windows = []
    end = 0
    for i, start in enumerate(diffs):
        while end < len(diffs) and diffs[end] <= start + width:
            end += 1
        windows.append((end - i, start + onset_tolerance, i))

    best_count, best_center, first = max(windows, key=lambda w: (w[0], -abs(w[1])))
    inside = diffs[first : first + best_count]
    middle = len(inside) // 2
    if len(inside) % 2:
        offset = inside[middle]
    else:
        offset = (inside[middle - 1] + inside[middle]) / 2

    others = [w for w in windows if abs(w[1] - best_center) > width]
    if others:
        second_count, second_center, _ = max(others, key=lambda w: (w[0], -abs(w[1])))
        result["second_offset"] = second_center
        result["second_count"] = second_count
        result["peak_ratio"] = best_count / second_count
    result["offset"] = offset
    result["peak_count"] = best_count
    result["f1_at_offset"] = evaluate_transcription(
        sequence, shift_notes(reference_notes, offset), onset_tolerance
    )["f1"]
    return result


def _match_onsets(estimated, reference, tolerance, same_pitch):
    order = sorted(range(len(reference)), key=lambda j: reference[j]["start"])
    ref_starts = [reference[j]["start"] for j in order]

    candidates = []
    for i, est in enumerate(estimated):
        # Binary search over onset ranges: https://docs.python.org/3/library/bisect.html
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


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_schema_version(data, name):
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
