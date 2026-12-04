# Music transcription

**Module:** `src/music_transcription.py` · **Owner:** Katerina · **Tests:** `tests/test_music_transcription.py`

This module turns visual events into musical notes. It takes the keyboard map from keyboard detection and the note events from note detection, assigns each event to a piano key, and returns a sorted sequence of notes with MIDI pitch, start time and duration. Song recognition uses this sequence as its input.

```
keyboard_detection  ──► keyboard_map ──┐
                                       ├──► transcribe_notes() ──► musical_sequence ──► song_recognition
note_detection      ──► note_events  ──┘
```

The module does no image processing. It never guesses: if an event cannot be assigned to exactly one key, it is reported with a reason and is not used as a note.

## Usage

```python
from src.music_transcription import transcribe_notes, save_sequence_json, save_sequence_midi

sequence = transcribe_notes(keyboard_map, note_events)    # two dicts
save_sequence_json(sequence, "outputs/demo_01_musical_sequence.json")
save_sequence_midi(sequence, "outputs/demo_01_transcription.mid")  # optional
```

Invalid or incompatible inputs raise `TranscriptionError`, a subclass of `ValueError`, with a message naming the problem. The input dictionaries are not modified.

## Inputs

The input formats have not been agreed by the team yet, so the module accepts the variants below. Each input is first converted to one internal form, and the matching logic only sees that form. Once the team agrees on a schema, the variants that are no longer needed can be removed without touching the matching logic.

### Keyboard map

Two formats are accepted:

| Field | Team guide format | Current `keyboard_detection.py` output |
|---|---|---|
| Video identifier | `video_id` | `recording_id` |
| Frame size | `frame_width`, `frame_height` | `image_width`, `image_height` |
| Key box | `bbox: [x_min, y_min, x_max, y_max]` | `bbox: [x, y, w, h]` and `polygon` |
| `schema_version` | required to be `1` if present | absent (accepted) |
| `strike_y`, `lane`, `key_id` | optional | absent (accepted) |

Rules:

- The bbox format is detected automatically: `[x, y, w, h]` if the map has `recording_id`, `[x_min, y_min, x_max, y_max]` otherwise. An explicit `"bbox_format": "xyxy"` or `"xywh"` overrides this.
- If a key has a `polygon`, its bounding rectangle is used instead of `bbox`, because a polygon is unambiguous.
- Upper bounds are exclusive: a key with `x_min = 100, x_max = 140` covers `100 <= x < 140`.
- Every key needs a `pitch` (MIDI, 0–127). `key_id` defaults to `"p<pitch>"` (e.g. `"p60"`), and `type` (`"black"` / `"white"`) is derived from the pitch if missing.
- Key IDs and pitches must be unique, and every box must lie inside the frame.

> **For keyboard detection (Stamatis):** both formats work today, so nothing has to change on your side. If the team adopts the guide format, the useful additions for this module are `schema_version`, `video_id` and `bbox` as `[x_min, y_min, x_max, y_max]`. A `key_id` per key is optional.

### Note events

```json
{
  "schema_version": 1,
  "video_id": "demo_01",
  "frame_width": 1280,
  "frame_height": 720,
  "events": [
    {"event_id": "e01", "x": 110, "y": 600, "start": 0.5, "end": 1.0},
    {"event_id": "e02", "key_id": "p62", "start": 1.0, "end": 1.5},
    {"event_id": "e03", "pitch": 64, "start": 1.5, "end": null}
  ]
}
```

- `event_id` (non-empty string) and `start` (seconds from the video start, `>= 0`) are required.
- `end` must be greater than `start`. It may be `null` when the note is still sounding at the end of the video: the event is then reported as `incomplete_timing` and its end is not invented.
- `frame_width`/`frame_height` and `strike_y` are optional. When they are present, they must equal the keyboard map's values.
- Each event identifies its key with **one or more** of:
  - `key_id`: a key ID from the keyboard map,
  - `pitch`: a MIDI pitch,
  - `x`, optionally with `y`: a point in original-frame pixels.

> **For note detection (Nikos):** with real piano footage there is no strike line, so the team guide's `x`-at-`strike_y` contract does not apply directly. All three options above work today. Please tell us which one you will use so that it can become the agreed schema.

### Compatibility checks

The two inputs are rejected if they differ in `video_id`, frame size or `strike_y` (when both have them), or if either has an unsupported `schema_version`.

## Matching policy

Each event is matched in this order:

1. **Explicit identifiers win.** If `key_id` and/or `pitch` are given, the event is assigned to that key; any coordinates are ignored. If both are given and point to different keys, the event is `conflicting_identifiers`.
2. **Point `(x, y)`:** the key whose box contains the point. On real footage a black key's box can overlap part of a white key's box; if exactly one black and one white key contain the point, the **black key wins**, because it lies on top. Any other multiple match is `ambiguous`.
3. **`x` only:** the key whose `lane` satisfies `x_min <= x < x_max`. If the keyboard map has no lanes, the key's box is used. More than one match is `ambiguous`. Note that with the current keyboard detection output, black and white key boxes overlap horizontally, so an `x` near a black key is often ambiguous. Sending `y` as well avoids this.

### Reasons for unmatched events

| Reason | Meaning |
|---|---|
| `no_key` | The point or `x` is not on any key |
| `ambiguous` | More than one key matches |
| `unknown_key_id` | `key_id` is not in the keyboard map |
| `pitch_not_on_keyboard` | `pitch` has no key in the keyboard map |
| `conflicting_identifiers` | `key_id` and `pitch` point to different keys |
| `no_identifier` | No `key_id`, `pitch` or `x` |
| `incomplete_timing` | `end` is `null` |

Unmatched events are kept in the output with their original fields and the reason, for diagnostics.

### Duplicates and repeated notes

- Two events with the **same `event_id` and identical content** are treated as a duplicate detection: one is kept and the ID is listed in `removed_duplicates`.
- The same `event_id` with **different content** raises an error.
- Distinct events on the same key (e.g. C4 C4 C4) are legitimate repeated notes and are **always kept**. Nothing is merged based on pitch or time alone.

## Output: `musical_sequence`

```json
{
  "schema_version": 1,
  "video_id": "demo_01",
  "notes": [
    {"event_id": "e01", "key_id": "k01", "pitch": 60, "note": "C4", "start": 0.5, "end": 1.0, "duration": 0.5},
    {"event_id": "e02", "key_id": "k03", "pitch": 62, "note": "D4", "start": 1.0, "end": 1.5, "duration": 0.5}
  ],
  "unmatched_events": [],
  "removed_duplicates": [],
  "summary": {"total_events": 2, "matched": 2, "unmatched": 0, "unmatched_rate": 0.0}
}
```

- `notes` are sorted by `start`, then `pitch` (lower first for simultaneous notes), then `end`, then `event_id`. The order is therefore the same regardless of the input order.
- Times are absolute seconds from the start of the video. No tempo normalization is applied.
- `note` uses sharps and C4 = 60.
- `unmatched_events` are sorted by `start`, then `event_id`.
- `summary.total_events` counts events after duplicate removal.

> **For song recognition (Argyris):** the fields from the team guide (`event_id`, `pitch`, `note`, `start`, `duration`) are all present. `key_id`, `end`, `removed_duplicates` and `summary` are additions you can ignore. Notes can overlap in time, because real performances are polyphonic.

### MIDI export

`save_sequence_midi(sequence, path, velocity=80, program=0)` writes the notes to a single piano track. The video does not show how hard a key is pressed, so every note gets the same velocity.

## Evaluation

PianoVAM provides the exact MIDI of each recorded performance (`data/reference/<video_id>.mid`), so transcriptions can be scored without manual annotation:

```python
from src.music_transcription import load_reference_notes, evaluate_transcription

reference = load_reference_notes("data/reference/2024-02-14_19-10-09.mid", start=0, end=60)
metrics = evaluate_transcription(sequence, reference, onset_tolerance=0.05)
```

`load_reference_notes` keeps the notes whose onset lies in `[start, end)`, so an excerpt can be compared with the matching part of the reference.

Matching is one-to-one and greedy by onset difference. Offsets do not affect matching.

| Metric | Definition |
|---|---|
| `precision`, `recall`, `f1` | A note is correct if it has the same pitch and its onset is within `onset_tolerance` (default 50 ms) of an unused reference note |
| `onset_mae` | Mean absolute onset error over correct notes (s) |
| `duration_mae` | Mean absolute duration error over correct notes (s) |
| `pitch_accuracy` | Notes are paired by onset only, preferring same-pitch pairs; the fraction of pairs with the correct pitch |
| `unmatched_event_rate` | Copied from the sequence's `summary`: events that could not be assigned to a key |

At 30 fps one frame lasts about 33 ms, so 50 ms allows roughly one frame of error. Use the `onset_tolerance` argument to evaluate at other tolerances.

The video and the reference MIDI are assumed to start at the same time. This has not been verified yet on PianoVAM. If they are offset, the onset metrics will be wrong, and the offset should be measured before reporting results.

## Tests

```
.\.venv\Scripts\python.exe -m pytest tests/test_music_transcription.py
```

The tests use the fixtures in `tests/fixtures/`:

| File | Content |
|---|---|
| `keyboard_map_guide.json`, `note_events_guide.json` | The example from the team guide |
| `musical_sequence_guide.json` | The exact expected output for the guide example |
| `keyboard_map_detector.json` | A five-key keyboard (C4–E4) in the current `keyboard_detection.py` format |
| `note_events_real.json` | Events using points, `key_id` and `pitch`, covering every match outcome |

They cover lane boundaries, missing keys, ambiguous lanes, invalid timestamps, repeated notes, simultaneous notes, incompatible inputs, JSON/MIDI export and the evaluation metrics. One test reads a real reference MIDI from `data/reference/` and is skipped if none is present.

The fixtures are hand-built mock data. Passing tests show that the logic is correct; they say nothing about accuracy on real video.

## Limitations and open points

- **Input schemas are not final.** See the requests to note detection and keyboard detection above.
- **No noise filtering.** Real-footage detection will produce very short false presses and notes split into pieces. Filtering (e.g. a minimum duration) should be a separate, optional step, tuned once real note events exist.
- **No chord grouping.** Simultaneous notes are kept as separate notes, sorted by pitch. Grouping near-simultaneous onsets into chords is a possible extension.
- **Perspective.** Key boxes are axis-aligned rectangles, while the keyboard in PianoVAM is slightly tilted. Points near key edges may be assigned to the wrong neighbour until keyboard detection corrects the perspective.
- **No velocity.** MIDI export uses a constant velocity.
