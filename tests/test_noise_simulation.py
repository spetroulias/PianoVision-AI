import pytest

from src.music_transcription import evaluate_transcription
from src.noise_simulation import NOISE_LEVELS, simulate_detection


FPS = 10.0  # one frame every 100 ms keeps the expected values readable


def ref(pitch, start, end):
    return {"pitch": pitch, "start": start, "end": end}


def spans(sequence):
    return [(n["pitch"], round(n["start"], 6), round(n["end"], 6)) for n in sequence["notes"]]


def test_frame_sampling_without_errors():
    reference = [
        ref(60, 0.0, 0.25),    # visible in frames 0, 1, 2
        ref(62, 0.31, 0.39),   # shorter than a frame and between frames: vanishes
        ref(64, 0.45, 0.55),   # visible in frame 5 only
    ]
    sequence = simulate_detection(reference, fps=FPS)
    assert spans(sequence) == [(60, 0.0, 0.3), (64, 0.5, 0.6)]


def test_output_is_a_valid_sorted_sequence():
    reference = [ref(60 + i % 12, i * 0.25, i * 0.25 + 0.4) for i in range(200)]
    sequence = simulate_detection(reference, fps=30, seed=3, **NOISE_LEVELS["high"])

    notes = sequence["notes"]
    assert notes
    assert len({n["event_id"] for n in notes}) == len(notes)
    assert notes == sorted(notes, key=lambda n: (n["start"], n["pitch"], n["end"]))
    for n in notes:
        assert n["end"] > n["start"] >= 0
        assert 21 <= n["pitch"] <= 108
        assert n["duration"] == pytest.approx(n["end"] - n["start"])


def test_same_seed_gives_same_result():
    reference = [ref(60, i * 0.5, i * 0.5 + 0.3) for i in range(50)]
    a = simulate_detection(reference, seed=7, **NOISE_LEVELS["medium"])
    b = simulate_detection(reference, seed=7, **NOISE_LEVELS["medium"])
    c = simulate_detection(reference, seed=8, **NOISE_LEVELS["medium"])
    assert a == b
    assert a != c


def test_drop_all_and_false_positive_all():
    reference = [ref(60, 1.0, 1.5)]
    assert simulate_detection(reference, fps=FPS, drop_rate=1.0)["notes"] == []

    sequence = simulate_detection(reference, fps=FPS, false_positive_rate=1.0)
    pitches = sorted(n["pitch"] for n in sequence["notes"])
    assert len(pitches) == 2 and 60 in pitches
    assert any(p in (58, 59, 61, 62) for p in pitches)


def test_split_creates_two_pieces_of_same_pitch():
    sequence = simulate_detection([ref(60, 0.0, 1.0)], fps=FPS, split_rate=1.0)
    notes = sequence["notes"]
    assert len(notes) == 2
    assert {n["pitch"] for n in notes} == {60}
    assert notes[0]["end"] < notes[1]["start"]


def test_pitch_error_moves_to_nearby_key():
    sequence = simulate_detection([ref(60, 0.0, 1.0)], fps=FPS, pitch_error_rate=1.0)
    assert sequence["notes"][0]["pitch"] in (58, 59, 61, 62)


def test_noise_lowers_f1():
    reference = [ref(48 + i % 24, i * 0.2, i * 0.2 + 0.3) for i in range(300)]
    scores = [
        evaluate_transcription(
            simulate_detection(reference, fps=30, seed=1, **NOISE_LEVELS[level]),
            reference, onset_tolerance=2 / 30,
        )["f1"]
        for level in ("frames_only", "low", "medium", "high")
    ]
    assert scores[0] == 1.0
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("options", [
    {"fps": 0}, {"drop_rate": 1.5}, {"split_rate": -0.1}, {"onset_jitter_frames": -1},
])
def test_invalid_options_raise(options):
    with pytest.raises(ValueError):
        simulate_detection([ref(60, 0.0, 1.0)], **options)
