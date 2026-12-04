# Music transcription

**Modules:** `src/music_transcription.py`, `src/noise_simulation.py` · **Owner:** Katerina · **Tests:** `tests/test_music_transcription.py`, `tests/test_noise_simulation.py`

This module turns visual events into musical notes. It takes the keyboard map from keyboard detection and the note events from note detection, assigns each event to a piano key, and returns a sorted sequence of notes with MIDI pitch, start time and duration. Song recognition uses this sequence as its input.

```
keyboard_detection  ──► keyboard_map ──┐
                                       ├──► transcribe_notes() ──► musical_sequence ──► song_recognition
note_detection      ──► note_events  ──┘
```

The module does no image processing. It never guesses: if an event cannot be assigned to exactly one key, it is reported with a reason and is not used as a note.

## Notes for the team

What this work found that affects the other modules. Details are in the sections linked below.

### Everyone

- **The videos are real camera footage of a pianist, not Synthesia-style animations.** There are no falling bars and no strike line, so the `strike_y` and `lane` parts of the team guide do not apply as written. The README still says "Synthesia-style" and should be corrected.
- **Frame rate and size:** the video checked (`2024-02-14_19-10-09.mp4`) is 1920×1080 at **60 fps**. The other videos are not checked yet.
- **Ground truth is already available.** Each video has the MIDI of the same performance in `data/reference/<video_id>.mid`. Its length matches the video (744.7 s vs 745.5 s). A manual check of `2024-02-14_19-10-09` found no offset or drift at the resolution of one second (see [Video–MIDI offset](#videomidi-offset)). A smaller offset will be measured by `estimate_offset` from detected notes. Every module can be evaluated against it without manual annotation (see [Evaluation](#evaluation)).
- **The performances are polyphonic** (chords, two hands) from the first second, not monophonic as the MVP assumed.
- **Shared file `pytest.ini`** (added on branch `Katia`) lets `python -m pytest` run from the repository root and import `src.…` modules. Your tests can rely on it.
- **Branches:** this work is on branch `Katia`. The `develop` branch from the guide does not exist yet, so we need to decide where pull requests go.

### Stamatis (keyboard detection)

- Nothing has to change: the current `keyboard_map` format is accepted as is (see [Keyboard map](#keyboard-map)).
- **Black and white key boxes overlap horizontally.** An event with only an `x` coordinate near a black key is then `ambiguous`. Either note detection sends `y` as well, or the keyboard map adds a non-overlapping `lane: [x_min, x_max]` per key.
- **Perspective:** the keyboard is slightly tilted (e.g. `Point_LT` y = 355, `Point_RT` y = 345), but boxes are axis-aligned. Correcting the perspective would make assignments near key edges more reliable.
- **Possible evaluation:** the keyboard corners `Point_LT/RT/RB/LB` in `data/metadata.json` are manual reference positions. They can measure the accuracy of `locate_keyboard`.

### Nikos (note detection)

- **Please choose how an event names its key:** `key_id`, `pitch` or coordinates. If coordinates, send `y` as well as `x` (see [Matching policy](#matching-policy)).
- **Event rules:** a unique `event_id`, `start` and `end` in seconds from the video start, and `end: null` for a note still held when the video ends (see [Note events](#note-events)).
- **Process every frame.** In the reference MIDI, 16% of notes last under 50 ms (3 frames at 60 fps) and 40% under 100 ms (6 frames). Skipping frames will lose many notes.
- **You do not need to clean up split or very short presses yourself.** `filter_notes` merges same-key presses split by a gap of up to 2 frames and can drop 1-frame presses (see [Noise filtering](#noise-filtering)). Missed notes and onset shifts cannot be repaired afterwards, and in the simulation they cause most of the errors.
- **Evaluating your events:** run them through `transcribe_notes` with Stamatis's keyboard map, then `evaluate_transcription` against the reference MIDI. This gives precision, recall and onset error per note. Run `estimate_offset` first: if the video and the MIDI are offset, every onset looks wrong (see [Video–MIDI offset](#videomidi-offset)).

### Argyris (song recognition)

- **Input:** the guide's fields (`event_id`, `pitch`, `note`, `start`, `duration`) are all present; the rest can be ignored (see [Output](#output-musical_sequence)). Times are absolute seconds; tempo normalization is not done here.
- **The PianoVAM reference MIDI files are full polyphonic performances**, from 22 seconds to 19 minutes long and with up to 11,243 notes per file. They are not monophonic melodies, as the guide assumed. Matching an excerpt must handle chords and be fast enough for long references.
- **Expect noisy input.** Missed notes, extra notes, notes on a neighbouring key (±1–2 semitones) and onset shifts of a few frames are all likely. If you compare chords, use partial overlap rather than an identical pitch set (see [Chord grouping](#chord-grouping)).
- **Test data for your module:** `simulate_detection()` in `src/noise_simulation.py` turns any reference MIDI into a noisy `musical_sequence` at several noise levels (see [Simulated noise](#simulated-noise)). Excerpts of it can serve as queries to test robustness before real video output exists.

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

> **For song recognition (Argyris):** the fields from the team guide (`event_id`, `pitch`, `note`, `start`, `duration`) are all present. `key_id`, `end`, `removed_duplicates` and `summary` are additions you can ignore. Notes can overlap in time, because real performances are polyphonic. Optional `filtering` and `chords` entries are added by `filter_notes` and `group_chords` (see below).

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

At 60 fps one frame lasts about 17 ms, so 50 ms allows about three frames of error. The team guide suggests two frame intervals for note detection (33 ms at 60 fps). Use the `onset_tolerance` argument to evaluate at other tolerances.

### Video–MIDI offset

The metrics assume that the video and the reference MIDI start at the same time. For `2024-02-14_19-10-09`, the video lasts 745.5 s and the MIDI ends at 744.7 s, and a manual check (below) confirms agreement to within about one second. If they are offset, every onset is wrong by the same amount and F1 collapses, so the offset must be measured before results are reported:

```python
from src.music_transcription import estimate_offset, shift_notes, evaluate_transcription

check = estimate_offset(sequence, reference, max_offset=2.0)
# check["offset"]: video time minus MIDI time, in seconds
metrics = evaluate_transcription(sequence, shift_notes(reference, check["offset"]))
```

**Method.** For every pair of a transcribed and a reference note with the same pitch whose onsets differ by at most `max_offset`, the difference is collected. Wrong pairs give scattered differences; the true offset makes many of them agree. The offset is the window of width `2 × onset_tolerance` holding the most differences, refined to their median. The precision is therefore not limited by a search step.

**Reliability.** Repeated musical patterns can create a second peak. The result reports it as `second_offset` / `second_count`, together with `peak_ratio` (best count divided by second count; `None` if there is no second peak). A ratio close to 1 means the estimate cannot be trusted. `f1_at_zero` and `f1_at_offset` show how much the shift helps. `max_offset` must cover the real offset: an offset outside the range cannot be found.

**Test on simulated data.** A random offset between −1.5 and +1.5 s was applied to simulated 60 fps detections of all 20 files, and the recommended filter was used:

| Excerpt | Noise | Found within 1 frame | Median error | Lowest `peak_ratio` |
|---|---|---|---|---|
| whole recording | low / medium / high | 20/20 each | 8 ms | 3.6 / 3.6 / 3.9 |
| first 60 s | low / medium / high | 20/20 each | 8 ms | 3.2 / 3.3 / 3.0 |
| first 20 s | low / medium / high | 20/20 each | 8 ms | 2.6 / 2.4 / 2.6 |

The 8 ms median error is half a frame. A camera sees a press only in the next frame, so detected onsets are on average half a frame late. This latency belongs to the detector and is included in the measured offset, so it does not need a separate correction.

The simulated errors are random. A detector with systematic errors (e.g. always two frames late on black keys) would shift the estimate by that bias. Results on real note events should be checked with `peak_ratio`, and against the manual check below for at least one video.

**Manual check without note events.** In a video player with frame stepping, note the video time of these presses in `2024-02-14_19-10-09.mp4` and compare them with the MIDI times. The same difference at all three points means a constant offset. A difference that grows towards the end means drift, which a single offset cannot correct.

| MIDI time | Notes | Landmark |
|---|---|---|
| 6.684 s | large A chord (A4–A7) | first press of the recording |
| 30.015 s | A2 + E3 | after 5 s of silence |
| 722.681 s | A3 + A4 | after 2 s of silence, near the end |

**Result for `2024-02-14_19-10-09` (checked by hand in VLC, which shows whole seconds):** the first chord appears just before 0:07, the presses after the silence at 0:30 and at 12:02, and the silences at 0:25–0:30 and around 12:00 are visible. The video and the MIDI therefore agree to within about one second at the start and near the end. There is no large offset and no visible drift over 12 minutes. A smaller offset cannot be excluded at this resolution; `estimate_offset` will measure it on real note events.

## Noise filtering

`transcribe_notes` never removes or merges notes on its own. Detection from real footage will split presses and produce short false presses, so an optional filter is provided:

```python
from src.music_transcription import filter_notes

filtered = filter_notes(sequence, max_gap=1.5 / fps)                       # merge only
filtered = filter_notes(sequence, max_gap=2.5 / fps, min_duration=1.5 / fps)  # merge, then drop 1-frame notes
```

1. `max_gap`: notes of the **same pitch** separated by at most `max_gap` seconds, or overlapping, are merged. The merged note keeps the first piece's `event_id` and onset.
2. `min_duration`: notes shorter than `min_duration` seconds are removed. This runs after merging, so pieces of a split press are joined before their length is checked.

The result has a `filtering` entry listing the merged and removed `event_id`s. With frame-quantized times, set thresholds halfway between frame multiples (e.g. `1.5 / fps`) to avoid floating-point ties.

### What the reference MIDI says about safe thresholds

Statistics over the 20 PianoVAM reference files (72,073 notes):

| Quantity | Value |
|---|---|
| Notes shorter than 50 ms / 100 ms | 16% / 40% |
| Same-pitch repeats with a gap of at most 50 ms / 100 ms | 0.5% / 4% |

Merging with a small gap is therefore safe: real repeated notes are rarely that close. Removing short notes is risky: many real notes are very short.

### Simulated noise

Until real note events exist, `src/noise_simulation.py` produces noisy transcriptions from the reference MIDI. It samples each note at frame times (a note shorter than a frame interval can vanish) and adds random errors: missed notes, notes split by a 1–2 frame dropout, onset shifts of whole frames, 1–2 frame false presses on neighbouring keys, and wrong neighbouring keys. The error model and its rates (`NOISE_LEVELS`) are **assumptions**, not measurements.

```
.\.venv\Scripts\python.exe -m src.noise_simulation --fps 30
```

F1 over all 20 files, onset tolerance two frame intervals (seed 0):

| Noise | fps | none | merge ≤ 1 frame | merge ≤ 2 frames | merge ≤ 2 frames + drop 1-frame notes |
|---|---|---|---|---|---|
| frames only | 30 | 0.997 | 0.994 | 0.986 | 0.910 |
| low | 30 | 0.913 | **0.918** | 0.914 | 0.853 |
| medium | 30 | 0.771 | **0.778** | **0.778** | 0.733 |
| high | 30 | 0.553 | 0.564 | **0.567** | 0.543 |
| frames only | 60 | 0.999 | 0.997 | 0.996 | 0.992 |
| low | 60 | 0.910 | 0.919 | 0.928 | **0.934** |
| medium | 60 | 0.764 | 0.780 | 0.793 | **0.809** |
| high | 60 | 0.541 | 0.560 | 0.575 | **0.600** |

Findings, valid only under the simulated error model:

- **Merging helps a little** (about +0.5 to +3 F1 points) and costs almost nothing.
- **Dropping 1-frame notes depends on the frame rate.** At 30 fps a 1-frame note lasts 33 ms, and many real notes are that short, so dropping them loses about 6 F1 points. At 60 fps it gives the best result.
- **Filtering cannot fix most errors.** Missed notes and onset shifts dominate the loss, and they must be reduced in note detection itself.

The PianoVAM video checked so far (`2024-02-14_19-10-09.mp4`) is 1920×1080 at **60 fps**, so the 60 fps rows apply. The current recommendation is therefore `filter_notes(sequence, max_gap=2.5 / 60, min_duration=1.5 / 60)`, as long as note detection runs on every frame. If it skips frames, the effective frame rate is lower and dropping short notes may hurt. The thresholds should be chosen again on real note events, on validation videos only, once note detection produces output.

## Chord grouping

The PianoVAM performances are polyphonic, so notes that start together can be grouped into chords:

```python
from src.music_transcription import group_chords

sequence = group_chords(filtered, onset_window=0.05)
```

Notes are taken in time order. A note joins the current group if its onset is at most `onset_window` seconds after the group's **first** onset; otherwise it starts a new group. Anchoring on the first onset prevents a fast run of single notes from chaining into one long group. Every note belongs to exactly one group, and a single note is a group of size 1. `notes` is kept, and the groups are added as `chords`:

```json
"chords": [
  {"chord_id": "c0001", "start": 0.0, "end": 0.6, "pitches": [60, 64, 67],
   "note_names": ["C4", "E4", "G4"], "event_ids": ["e01", "e02", "e03"], "size": 3},
  {"chord_id": "c0002", "start": 0.5, "end": 0.7, "pitches": [72],
   "note_names": ["C5"], "event_ids": ["e04"], "size": 1}
],
"chord_onset_window": 0.05
```

`pitches` lists distinct pitches in ascending order. `size` is the number of distinct pitches.

### Choice of the 50 ms window

Gaps between consecutive onsets in the reference MIDI (72,053 gaps):

| Gap | Share | Interpretation |
|---|---|---|
| under 30 ms | 39% | notes of one chord: pianists never press them exactly together |
| 30–80 ms | 12% | few: the boundary falls here |
| over 80 ms | 49% | successive notes |

50 ms (3 frames at 60 fps) lies in the gap and leaves room for one frame of detection jitter.

### Robustness under simulated noise

A reference chord (2 or more notes) counts as recovered if a group with **exactly the same pitch set** starts within two frames of it. The test used 60 fps and the recommended filter:

| Noise | 20 ms | 35 ms | **50 ms** | 65 ms | 80 ms |
|---|---|---|---|---|---|
| frames only | 82% | 88% | **89%** | 89% | 90% |
| low | 52% | 63% | **66%** | 65% | 66% |
| medium | 28% | 39% | **44%** | 43% | 45% |

Windows above 50 ms bring no clear gain. Exact chords are fragile: one missed or extra note out of four makes the chord different.

> **For song recognition (Argyris):** if you compare chords, do not require an identical pitch set. A partial-overlap score (e.g. the share of common pitches) will tolerate detection errors far better. Comparing the individual notes in `notes` remains possible; `chords` is an additional view.

## Tests

```
.\.venv\Scripts\python.exe -m pytest
```

`tests/test_noise_simulation.py` covers the simulator: frame sampling, each error type, reproducibility with a fixed seed, and that more noise lowers F1.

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
- **Filter thresholds are not tuned on real data.** See "Noise filtering": the current recommendations come from simulated noise.
- **Chord grouping is time-based only.** A rolled (arpeggiated) chord wider than the window is split into several groups, and two hands starting different chords together are merged into one.
- **Perspective.** Key boxes are axis-aligned rectangles, while the keyboard in PianoVAM is slightly tilted. Points near key edges may be assigned to the wrong neighbour until keyboard detection corrects the perspective.
- **No velocity.** MIDI export uses a constant velocity.
