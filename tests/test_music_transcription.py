import copy
import json
from pathlib import Path

import pytest

from src.music_transcription import (
    AMBIGUOUS,
    CONFLICTING_IDENTIFIERS,
    INCOMPLETE_TIMING,
    NO_IDENTIFIER,
    NO_KEY,
    PITCH_NOT_ON_KEYBOARD,
    UNKNOWN_KEY_ID,
    TranscriptionError,
    estimate_offset,
    evaluate_transcription,
    filter_notes,
    group_chords,
    load_reference_notes,
    pitch_to_name,
    save_sequence_json,
    save_sequence_midi,
    shift_notes,
    transcribe_notes,
)
from src.noise_simulation import NOISE_LEVELS, simulate_detection


FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE_DIR = Path(__file__).resolve().parents[1] / "data" / "reference"


def load(name):
    with (FIXTURES / name).open(encoding="utf-8") as file:
        return json.load(file)


@pytest.fixture
def guide_keyboard():
    return load("keyboard_map_guide.json")


@pytest.fixture
def guide_events():
    return load("note_events_guide.json")


def events_with(base, *events):
    """Return a copy of ``base`` whose events are replaced by ``events``."""
    result = copy.deepcopy(base)
    result["events"] = list(events)
    return result


def event(event_id, start=0.0, end=0.5, **identifiers):
    return {"event_id": event_id, "start": start, "end": end, **identifiers}


def reasons(sequence):
    return {u["event_id"]: u["reason"] for u in sequence["unmatched_events"]}


def pitches(sequence):
    return [n["pitch"] for n in sequence["notes"]]


# ---------------------------------------------------------------------------
# Note names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pitch, name", [
    (21, "A0"), (59, "B3"), (60, "C4"), (61, "C#4"), (62, "D4"), (108, "C8"),
])
def test_pitch_to_name(pitch, name):
    assert pitch_to_name(pitch) == name


@pytest.mark.parametrize("pitch", [-1, 128, 60.0, True, None])
def test_pitch_to_name_rejects_invalid_pitch(pitch):
    with pytest.raises(TranscriptionError):
        pitch_to_name(pitch)


# ---------------------------------------------------------------------------
# Hand-constructed fixtures: exact expected results
# ---------------------------------------------------------------------------

def test_guide_fixture_gives_expected_sequence(guide_keyboard, guide_events):
    expected = load("musical_sequence_guide.json")
    assert transcribe_notes(guide_keyboard, guide_events) == expected


def test_detector_format_fixture():
    sequence = transcribe_notes(
        load("keyboard_map_detector.json"), load("note_events_real.json")
    )

    assert sequence["video_id"] == "mock_real_01"
    assert [(n["event_id"], n["note"]) for n in sequence["notes"]] == [
        ("e01", "C4"),   # point on the white key front
        ("e02", "C#4"),  # point on the black key
        ("e03", "D4"),   # x on the C4/D4 boundary belongs to D4
        ("e04", "E4"),   # by key_id
        ("e05", "D#4"),  # by pitch
    ]
    assert reasons(sequence) == {
        "e06": AMBIGUOUS,               # x only: C4 and C#4 overlap
        "e07": NO_KEY,                  # left of the keyboard
        "e08": PITCH_NOT_ON_KEYBOARD,
        "e09": INCOMPLETE_TIMING,       # still sounding, no end
    }
    assert sequence["summary"] == {
        "total_events": 9, "matched": 5, "unmatched": 4, "unmatched_rate": 4 / 9,
    }


def test_detector_bbox_is_converted_from_xywh():
    keyboard = load("keyboard_map_detector.json")
    for key in keyboard["keys"]:
        del key["polygon"]  # force use of the [x, y, w, h] bbox

    events = events_with(load("note_events_real.json"), event("e1", x=69, y=99))
    sequence = transcribe_notes(keyboard, events)

    assert pitches(sequence) == [64]


# ---------------------------------------------------------------------------
# Lane boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x, expected", [
    (100, 60),      # lower bound is inclusive
    (119.999, 60),
    (120, 61),      # upper bound is exclusive
    (139.5, 61),
    (140, 62),
    (179.999, 62),
])
def test_lane_boundaries(guide_keyboard, guide_events, x, expected):
    sequence = transcribe_notes(guide_keyboard, events_with(guide_events, event("e1", x=x)))
    assert pitches(sequence) == [expected]


@pytest.mark.parametrize("x", [99.999, 180, -5, 2000])
def test_event_outside_all_lanes_is_unmatched(guide_keyboard, guide_events, x):
    sequence = transcribe_notes(guide_keyboard, events_with(guide_events, event("e1", x=x)))
    assert sequence["notes"] == []
    assert reasons(sequence) == {"e1": NO_KEY}


def test_overlapping_lanes_are_ambiguous(guide_keyboard, guide_events):
    guide_keyboard["keys"][1]["lane"] = [115, 140]  # overlaps k01's lane
    sequence = transcribe_notes(guide_keyboard, events_with(guide_events, event("e1", x=117)))
    assert reasons(sequence) == {"e1": AMBIGUOUS}


def test_missing_key_leaves_gap(guide_keyboard, guide_events):
    del guide_keyboard["keys"][1]  # C#4 not detected
    sequence = transcribe_notes(guide_keyboard, events_with(guide_events, event("e1", x=130)))
    assert reasons(sequence) == {"e1": NO_KEY}


# ---------------------------------------------------------------------------
# Explicit key identifiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("identifiers, reason", [
    ({"key_id": "k99"}, UNKNOWN_KEY_ID),
    ({"pitch": 72}, PITCH_NOT_ON_KEYBOARD),
    ({"key_id": "k01", "pitch": 62}, CONFLICTING_IDENTIFIERS),
    ({}, NO_IDENTIFIER),
])
def test_identifier_problems_are_unmatched(guide_keyboard, guide_events, identifiers, reason):
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, event("e1", **identifiers))
    )
    assert sequence["notes"] == []
    assert reasons(sequence) == {"e1": reason}


def test_identifiers_take_precedence_over_coordinates(guide_keyboard, guide_events):
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, event("e1", key_id="k03", x=110))
    )
    assert pitches(sequence) == [62]


def test_unmatched_event_keeps_its_data(guide_keyboard, guide_events):
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, event("e1", start=1.0, end=2.0, x=5))
    )
    assert sequence["unmatched_events"] == [
        {"event_id": "e1", "start": 1.0, "end": 2.0, "x": 5, "reason": NO_KEY}
    ]


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start, end", [
    (1.0, 1.0),           # zero duration
    (1.0, 0.5),           # ends before it starts
    (-0.1, 0.5),          # before the video starts
    (float("nan"), 1.0),
    (0.0, float("inf")),
    ("0.0", 1.0),
    (None, 1.0),
    (True, 2.0),
])
def test_invalid_timestamps_raise(guide_keyboard, guide_events, start, end):
    events = events_with(guide_events, event("e1", start=start, end=end, x=110))
    with pytest.raises(TranscriptionError):
        transcribe_notes(guide_keyboard, events)


def test_missing_end_is_reported_not_invented(guide_keyboard, guide_events):
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, event("e1", start=3.0, end=None, x=110))
    )
    assert sequence["notes"] == []
    assert reasons(sequence) == {"e1": INCOMPLETE_TIMING}


def test_duration_and_absolute_times(guide_keyboard, guide_events):
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, event("e1", start=12.25, end=13.0, x=110))
    )
    note = sequence["notes"][0]
    assert (note["start"], note["end"], note["duration"]) == (12.25, 13.0, 0.75)


# ---------------------------------------------------------------------------
# Ordering, repeated notes and duplicates
# ---------------------------------------------------------------------------

def test_simultaneous_events_sorted_by_pitch(guide_keyboard, guide_events):
    events = [
        event("a", start=1.0, end=1.5, x=150),
        event("b", start=0.0, end=0.5, x=150),
        event("c", start=1.0, end=1.5, x=110),
        event("d", start=1.0, end=1.5, x=125),
    ]
    expected = [("b", 62), ("c", 60), ("d", 61), ("a", 62)]

    for ordering in (events, events[::-1], events[1:] + events[:1]):
        sequence = transcribe_notes(guide_keyboard, events_with(guide_events, *ordering))
        assert [(n["event_id"], n["pitch"]) for n in sequence["notes"]] == expected


def test_repeated_notes_are_preserved(guide_keyboard, guide_events):
    events = events_with(
        guide_events,
        event("e1", start=0.0, end=0.4, x=110),
        event("e2", start=0.5, end=0.9, x=110),
        event("e3", start=1.0, end=1.4, x=110),
    )
    sequence = transcribe_notes(guide_keyboard, events)
    assert [n["note"] for n in sequence["notes"]] == ["C4", "C4", "C4"]
    assert sequence["removed_duplicates"] == []


def test_identical_duplicate_event_is_removed(guide_keyboard, guide_events):
    duplicate = event("e1", x=110)
    sequence = transcribe_notes(
        guide_keyboard, events_with(guide_events, duplicate, dict(duplicate))
    )
    assert len(sequence["notes"]) == 1
    assert sequence["removed_duplicates"] == ["e1"]
    assert sequence["summary"]["total_events"] == 1


def test_conflicting_duplicate_event_id_raises(guide_keyboard, guide_events):
    events = events_with(guide_events, event("e1", x=110), event("e1", x=150))
    with pytest.raises(TranscriptionError, match="e1"):
        transcribe_notes(guide_keyboard, events)


def test_no_events_gives_empty_sequence(guide_keyboard, guide_events):
    sequence = transcribe_notes(guide_keyboard, events_with(guide_events))
    assert sequence["notes"] == []
    assert sequence["summary"]["unmatched_rate"] == 0.0


# ---------------------------------------------------------------------------
# Incompatible or invalid inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, message", [
    ("video_id", "demo_02", "video_id"),
    ("frame_width", 1920, "Frame size"),
    ("strike_y", 600, "strike_y"),
    ("schema_version", 2, "schema_version"),
])
def test_incompatible_events_raise(guide_keyboard, guide_events, field, value, message):
    guide_events[field] = value
    with pytest.raises(TranscriptionError, match=message):
        transcribe_notes(guide_keyboard, guide_events)


def test_events_without_frame_size_are_accepted(guide_keyboard, guide_events):
    del guide_events["frame_width"]
    del guide_events["frame_height"]
    assert len(transcribe_notes(guide_keyboard, guide_events)["notes"]) == 2


def test_missing_strike_line_on_one_side_is_accepted(guide_keyboard, guide_events):
    del guide_events["strike_y"]  # real footage has no strike line
    assert len(transcribe_notes(guide_keyboard, guide_events)["notes"]) == 2


def change_first_key(keyboard, **changes):
    keyboard["keys"][0].update(changes)
    return keyboard


@pytest.mark.parametrize("mutate", [
    lambda kb: kb.update(keys=[]),
    lambda kb: kb.pop("video_id"),
    lambda kb: kb.update(frame_width=0),
    lambda kb: change_first_key(kb, pitch=61),            # duplicate pitch
    lambda kb: change_first_key(kb, key_id="k02"),        # duplicate key_id
    lambda kb: change_first_key(kb, pitch=200),
    lambda kb: change_first_key(kb, bbox=[100, 550, 140, 721]),  # outside frame
    lambda kb: change_first_key(kb, bbox=[140, 550, 100, 720]),  # x_max < x_min
    lambda kb: change_first_key(kb, lane=[120, 100]),
    lambda kb: change_first_key(kb, type="red"),
    lambda kb: kb.update(bbox_format="cxcywh"),
])
def test_invalid_keyboard_map_raises(guide_keyboard, guide_events, mutate):
    mutate(guide_keyboard)
    with pytest.raises(TranscriptionError):
        transcribe_notes(guide_keyboard, guide_events)


@pytest.mark.parametrize("bad_event", [
    {"start": 0.0, "end": 0.5, "x": 110},                        # no event_id
    {"event_id": "e1", "start": 0.0, "end": 0.5, "y": 600},      # y without x
    {"event_id": "e1", "start": 0.0, "end": 0.5, "x": "110"},
    {"event_id": "e1", "start": 0.0, "end": 0.5, "pitch": 60.5},
    "e1",
])
def test_invalid_event_raises(guide_keyboard, guide_events, bad_event):
    with pytest.raises(TranscriptionError):
        transcribe_notes(guide_keyboard, events_with(guide_events, bad_event))


@pytest.mark.parametrize("keyboard, events", [(None, {}), ({}, None), ([], [])])
def test_non_dictionary_inputs_raise(keyboard, events):
    with pytest.raises(TranscriptionError):
        transcribe_notes(keyboard, events)


def test_inputs_are_not_modified(guide_keyboard, guide_events):
    keyboard_before = copy.deepcopy(guide_keyboard)
    events_before = copy.deepcopy(guide_events)
    transcribe_notes(guide_keyboard, guide_events)
    assert guide_keyboard == keyboard_before
    assert guide_events == events_before


# ---------------------------------------------------------------------------
# Noise filtering
# ---------------------------------------------------------------------------

def seq_note(event_id, pitch, start, end):
    return {
        "event_id": event_id, "key_id": f"p{pitch}", "pitch": pitch,
        "note": pitch_to_name(pitch), "start": start, "end": end,
        "duration": end - start,
    }


def test_filter_without_options_changes_nothing():
    sequence = {"notes": [seq_note("a", 60, 0.0, 0.5)], "summary": {}}
    result = filter_notes(sequence)
    assert result["notes"] == sequence["notes"]
    assert result["filtering"] == {
        "max_gap": None, "min_duration": None, "merged": [], "removed_short": [],
    }


def test_merge_joins_split_note():
    sequence = {"notes": [
        seq_note("a", 60, 0.0, 0.3),
        seq_note("b", 60, 0.33, 0.6),   # 30 ms dropout
        seq_note("c", 62, 0.31, 0.5),   # other pitch: untouched
    ]}
    result = filter_notes(sequence, max_gap=0.05)

    assert [(n["event_id"], n["start"], n["end"]) for n in result["notes"]] == [
        ("a", 0.0, 0.6), ("c", 0.31, 0.5),
    ]
    assert result["notes"][0]["duration"] == pytest.approx(0.6)
    assert result["filtering"]["merged"] == [{"event_id": "a", "absorbed": ["b"]}]


def test_merge_chains_several_pieces_and_overlaps():
    sequence = {"notes": [
        seq_note("a", 60, 0.0, 0.2),
        seq_note("b", 60, 0.22, 0.4),
        seq_note("c", 60, 0.3, 0.7),    # overlaps b
    ]}
    result = filter_notes(sequence, max_gap=0.05)
    assert [(n["start"], n["end"]) for n in result["notes"]] == [(0.0, 0.7)]
    assert result["filtering"]["merged"] == [{"event_id": "a", "absorbed": ["b", "c"]}]


def test_merge_keeps_repeated_notes_with_real_gap():
    sequence = {"notes": [seq_note("a", 60, 0.0, 0.3), seq_note("b", 60, 0.4, 0.7)]}
    result = filter_notes(sequence, max_gap=0.05)
    assert [n["event_id"] for n in result["notes"]] == ["a", "b"]
    assert result["filtering"]["merged"] == []


def test_short_notes_removed_after_merging():
    sequence = {"notes": [
        seq_note("a", 60, 0.0, 0.02),
        seq_note("b", 60, 0.04, 0.06),   # merged with a: 60 ms in total
        seq_note("c", 64, 1.0, 1.02),    # stays 20 ms: removed
    ]}
    result = filter_notes(sequence, max_gap=0.03, min_duration=0.05)
    assert [n["event_id"] for n in result["notes"]] == ["a"]
    assert result["filtering"]["removed_short"] == ["c"]


def test_filter_does_not_modify_input():
    sequence = {"notes": [seq_note("a", 60, 0.0, 0.3), seq_note("b", 60, 0.31, 0.6)]}
    before = copy.deepcopy(sequence)
    filter_notes(sequence, max_gap=0.05, min_duration=0.1)
    assert sequence == before


@pytest.mark.parametrize("options", [
    {"max_gap": -0.1}, {"min_duration": -1}, {"max_gap": "0.1"}, {"min_duration": float("nan")},
])
def test_filter_rejects_invalid_thresholds(options):
    with pytest.raises(TranscriptionError):
        filter_notes({"notes": []}, **options)


# ---------------------------------------------------------------------------
# Chord grouping
# ---------------------------------------------------------------------------

def chord_summary(sequence):
    return [(c["chord_id"], c["note_names"], c["event_ids"]) for c in sequence["chords"]]


def test_chords_group_near_simultaneous_onsets():
    sequence = {"notes": [
        seq_note("a", 60, 0.0, 0.5),
        seq_note("b", 64, 0.01, 0.4),
        seq_note("c", 67, 0.03, 0.6),
        seq_note("d", 72, 0.5, 0.7),
    ]}
    result = group_chords(sequence, onset_window=0.05)

    assert chord_summary(result) == [
        ("c0001", ["C4", "E4", "G4"], ["a", "b", "c"]),
        ("c0002", ["C5"], ["d"]),
    ]
    first = result["chords"][0]
    assert (first["start"], first["end"], first["size"]) == (0.0, 0.6, 3)
    assert result["chord_onset_window"] == 0.05
    assert result["notes"] == sequence["notes"]


def test_chord_window_is_anchored_on_first_onset():
    # Each onset is 30 ms after the previous one: without anchoring,
    # the whole run would chain into a single group.
    sequence = {"notes": [seq_note(str(i), 60 + i, i * 0.03, 1.0) for i in range(4)]}
    result = group_chords(sequence, onset_window=0.05)
    assert [c["event_ids"] for c in result["chords"]] == [["0", "1"], ["2", "3"]]


def test_chord_window_boundary_is_inclusive_for_frame_times():
    fps = 60
    sequence = {"notes": [seq_note("a", 60, 10 / fps, 1.0), seq_note("b", 64, 13 / fps, 1.0)]}
    assert len(group_chords(sequence, onset_window=3 / fps)["chords"]) == 1
    assert len(group_chords(sequence, onset_window=2.5 / fps)["chords"]) == 2


def test_chords_with_zero_window_group_only_identical_onsets():
    sequence = {"notes": [
        seq_note("a", 60, 1.0, 1.5), seq_note("b", 55, 1.0, 1.5), seq_note("c", 64, 1.001, 1.5),
    ]}
    result = group_chords(sequence, onset_window=0)
    assert chord_summary(result) == [
        ("c0001", ["G3", "C4"], ["b", "a"]),
        ("c0002", ["E4"], ["c"]),
    ]


def test_chord_pitches_are_distinct():
    # Two unmerged pieces of the same press end up in one group.
    sequence = {"notes": [seq_note("a", 60, 0.0, 0.1), seq_note("b", 60, 0.02, 0.2)]}
    chord = group_chords(sequence)["chords"][0]
    assert chord["pitches"] == [60]
    assert chord["event_ids"] == ["a", "b"]
    assert chord["size"] == 1


def test_chords_of_empty_sequence():
    assert group_chords({"notes": []})["chords"] == []


def test_group_chords_does_not_modify_input():
    sequence = {"notes": [seq_note("b", 64, 0.01, 0.4), seq_note("a", 60, 0.0, 0.5)]}
    before = copy.deepcopy(sequence)
    group_chords(sequence)
    assert sequence == before


@pytest.mark.parametrize("window", [-0.01, "0.05", None, float("inf")])
def test_group_chords_rejects_invalid_window(window):
    with pytest.raises(TranscriptionError):
        group_chords({"notes": []}, onset_window=window)


def test_full_pipeline_with_filter_and_chords(guide_keyboard, guide_events):
    events = events_with(
        guide_events,
        event("e1", start=0.0, end=0.3, x=110),
        event("e2", start=0.32, end=0.5, x=110),   # split press of e1
        event("e3", start=0.01, end=0.5, x=150),
    )
    sequence = group_chords(filter_notes(transcribe_notes(guide_keyboard, events), max_gap=0.05))
    assert chord_summary(sequence) == [("c0001", ["C4", "D4"], ["e1", "e3"])]
    assert sequence["notes"][0]["end"] == 0.5


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def test_json_export_round_trip(tmp_path, guide_keyboard, guide_events):
    sequence = transcribe_notes(guide_keyboard, guide_events)
    path = tmp_path / "out" / "musical_sequence.json"
    save_sequence_json(sequence, path)
    assert json.loads(path.read_text(encoding="utf-8")) == sequence


def test_midi_export_round_trip(tmp_path, guide_keyboard, guide_events):
    sequence = transcribe_notes(guide_keyboard, guide_events)
    path = tmp_path / "out" / "sequence.mid"
    save_sequence_midi(sequence, path)

    notes = load_reference_notes(path)
    assert [n["pitch"] for n in notes] == [60, 62]
    for written, read in zip(sequence["notes"], notes):
        assert read["start"] == pytest.approx(written["start"], abs=1e-3)
        assert read["end"] == pytest.approx(written["end"], abs=1e-3)


def test_reference_notes_excerpt_window(tmp_path, guide_keyboard, guide_events):
    sequence = transcribe_notes(guide_keyboard, guide_events)
    path = tmp_path / "sequence.mid"
    save_sequence_midi(sequence, path)

    assert [n["pitch"] for n in load_reference_notes(path, start=0.9)] == [62]
    assert [n["pitch"] for n in load_reference_notes(path, end=0.9)] == [60]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def note(pitch, start, end):
    return {"pitch": pitch, "start": start, "end": end}


def as_sequence(notes, unmatched_rate=0.0):
    return {"notes": notes, "summary": {"unmatched_rate": unmatched_rate}}


def test_evaluation_of_perfect_transcription():
    reference = [note(60, 0.0, 0.5), note(64, 0.0, 0.5), note(67, 1.0, 2.0)]
    result = evaluate_transcription(as_sequence(copy.deepcopy(reference)), reference)

    assert result["precision"] == result["recall"] == result["f1"] == 1.0
    assert result["onset_mae"] == result["duration_mae"] == 0.0
    assert result["pitch_accuracy"] == 1.0


def test_evaluation_counts_errors():
    reference = [note(60, 0.0, 0.5), note(62, 1.0, 1.5), note(64, 2.0, 2.5), note(65, 3.0, 3.5)]
    estimated = [
        note(60, 0.02, 0.62),  # correct, 20 ms late, 100 ms longer
        note(63, 1.0, 1.5),    # wrong pitch at the right time
        note(64, 2.2, 2.5),    # right pitch, onset too late
        note(70, 5.0, 5.5),    # false positive
    ]
    result = evaluate_transcription(as_sequence(estimated, 0.25), reference)

    assert result["matched_notes"] == 1
    assert result["precision"] == 0.25
    assert result["recall"] == 0.25
    assert result["onset_mae"] == pytest.approx(0.02)
    assert result["duration_mae"] == pytest.approx(0.1)
    # Onset-only pairs: (60, 60) and (63, 62); one has the right pitch.
    assert result["onset_matched_pairs"] == 2
    assert result["pitch_accuracy"] == 0.5
    assert result["unmatched_event_rate"] == 0.25


def test_evaluation_matching_is_one_to_one():
    reference = [note(60, 1.0, 1.2)]
    estimated = [note(60, 0.99, 1.2), note(60, 1.01, 1.2)]  # split detection
    result = evaluate_transcription(as_sequence(estimated), reference)

    assert result["matched_notes"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0


def test_evaluation_tolerance_is_configurable():
    reference = [note(60, 1.0, 1.5)]
    estimated = [note(60, 1.08, 1.5)]
    assert evaluate_transcription(as_sequence(estimated), reference)["recall"] == 0.0
    assert evaluate_transcription(as_sequence(estimated), reference, 0.1)["recall"] == 1.0


def test_evaluation_with_no_notes():
    result = evaluate_transcription(as_sequence([]), [])
    assert result["f1"] == 0.0
    assert result["onset_mae"] is None
    assert result["pitch_accuracy"] is None


def test_evaluation_rejects_negative_tolerance():
    with pytest.raises(TranscriptionError):
        evaluate_transcription(as_sequence([]), [], onset_tolerance=-0.1)


# ---------------------------------------------------------------------------
# Offset estimation
# ---------------------------------------------------------------------------

def melody(count=40, step=0.3):
    """Non-periodic test melody: pitches and gaps vary from note to note."""
    notes, t = [], 1.0
    for i in range(count):
        notes.append(note(48 + (i * 7) % 25, t, t + 0.2))
        t += step + 0.05 * ((i * 5) % 4)
    return notes


def test_shift_notes():
    shifted = shift_notes([note(60, 1.0, 1.5)], -0.25)
    assert shifted == [note(60, 0.75, 1.25)]


@pytest.mark.parametrize("true_offset", [0.0, 0.437, -0.8, 1.9])
def test_estimate_offset_recovers_exact_shift(true_offset):
    reference = melody()
    video = as_sequence(shift_notes(reference, true_offset))
    result = estimate_offset(video, reference)

    assert result["offset"] == pytest.approx(true_offset, abs=1e-9)
    assert result["f1_at_offset"] == 1.0
    assert result["peak_count"] == len(reference)


def test_estimate_offset_improves_f1():
    reference = melody()
    video = as_sequence(shift_notes(reference, 0.6))
    result = estimate_offset(video, reference)
    assert result["f1_at_zero"] < 0.2
    assert result["f1_at_offset"] == 1.0
    # This melody is not periodic: no competing peak at all.
    assert result["peak_ratio"] is None
    assert result["second_count"] == 0


@pytest.mark.skipif(not any(REFERENCE_DIR.glob("*.mid")), reason="no reference MIDI")
@pytest.mark.parametrize("true_offset", [-1.234, 0.5])
def test_estimate_offset_on_noisy_simulated_video(true_offset):
    fps = 60
    path = sorted(REFERENCE_DIR.glob("*.mid"))[0]
    reference = load_reference_notes(path, end=60)
    video = simulate_detection(
        shift_notes(reference, true_offset), fps=fps, seed=5, **NOISE_LEVELS["high"]
    )
    result = estimate_offset(video, reference)

    # Frame sampling delays onsets by up to one frame.
    assert abs(result["offset"] - true_offset) <= 1 / fps
    assert result["f1_at_offset"] > result["f1_at_zero"]


def test_estimate_offset_flags_periodic_music():
    # The same note every 0.5 s: shifts of 0.5 s fit almost as well.
    reference = [note(60, 1.0 + 0.5 * i, 1.2 + 0.5 * i) for i in range(20)]
    video = as_sequence(shift_notes(reference, 0.1))
    result = estimate_offset(video, reference)
    assert result["offset"] == pytest.approx(0.1)
    assert result["peak_ratio"] < 1.2


def test_estimate_offset_beyond_search_range_is_not_found():
    reference = melody()
    video = as_sequence(shift_notes(reference, 5.0))
    result = estimate_offset(video, reference, max_offset=2.0)
    # The true offset is outside the search range, so it cannot be found.
    assert result["offset"] is None or result["f1_at_offset"] < 0.5
    assert estimate_offset(video, reference, max_offset=6.0)["offset"] == pytest.approx(5.0)


def test_estimate_offset_without_common_pitches():
    result = estimate_offset(as_sequence([note(70, 1.0, 1.5)]), [note(60, 1.0, 1.5)])
    assert result["offset"] is None
    assert result["pairs"] == 0
    assert result["f1_at_offset"] is None


@pytest.mark.parametrize("options", [{"max_offset": 0}, {"onset_tolerance": -1}, {"max_offset": "2"}])
def test_estimate_offset_rejects_invalid_options(options):
    with pytest.raises(TranscriptionError):
        estimate_offset(as_sequence([]), [], **options)


@pytest.mark.skipif(not any(REFERENCE_DIR.glob("*.mid")), reason="no reference MIDI")
def test_real_reference_midi_matches_itself():
    path = sorted(REFERENCE_DIR.glob("*.mid"))[0]
    reference = load_reference_notes(path, start=0, end=60)
    assert reference, f"no notes in the first minute of {path.name}"

    result = evaluate_transcription(as_sequence(copy.deepcopy(reference)), reference)
    assert result["f1"] == 1.0
    assert result["pitch_accuracy"] == 1.0
