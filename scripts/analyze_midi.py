
from pathlib import Path

import numpy as np
import pretty_midi


ROOT_DIR = Path(__file__).resolve().parents[1]
MIDI_DIR = ROOT_DIR / "data" / "reference"

BLACK_KEYS = {1, 3, 6, 8, 10}


def analyze_midi(path):
    midi = pretty_midi.PrettyMIDI(str(path))

    notes = [
        note
        for instrument in midi.instruments
        if not instrument.is_drum
        for note in instrument.notes
    ]

    if not notes:
        return None

    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    durations = ends - starts

    duration = float(ends.max() - starts.min())

    if duration <= 0:
        return None

    # Calculate polyphony every 20 ms.
    timeline = np.arange(
        starts.min(), ends.max(), 0.02
    )

    active = (
        np.searchsorted(
            np.sort(starts), timeline, side="right"
        )
        - np.searchsorted(
            np.sort(ends), timeline, side="right"
        )
    )

    sounding = active[active > 0]

    if sounding.size == 0:
        return None

    avg_polyphony = float(np.mean(sounding))
    max_polyphony = int(np.max(sounding))

    monophonic_ratio = float(
        np.mean(sounding == 1)
    )

    notes_per_second = len(notes) / duration

    black_key_ratio = np.mean([
        n.pitch % 12 in BLACK_KEYS
        for n in notes
    ])

    avg_duration = float(np.mean(durations))

    return {
        "recording": path.stem,
        "notes": len(notes),
        "duration": duration,
        "avg_polyphony": avg_polyphony,
        "max_polyphony": max_polyphony,
        "monophonic_ratio": monophonic_ratio,
        "notes_per_second": notes_per_second,
        "black_key_ratio": float(black_key_ratio),
        "avg_note_duration": avg_duration,
    }


def main():
    results = []

    for path in sorted(MIDI_DIR.glob("*.mid")):
        result = analyze_midi(path)

        if result is not None:
            results.append(result)

    results.sort(
        key=lambda r: (
            r["avg_polyphony"],
            r["notes_per_second"],
            r["black_key_ratio"],
        )
    )

    print("\n--- MIDI COMPLEXITY RANKING ---\n")

    for rank, r in enumerate(results, start=1):
        print(f"{rank}. {r['recording']}")
        print(f"   Notes: {r['notes']}")
        print(f"   Duration: {r['duration']:.2f}s")
        print(f"   Avg polyphony: {r['avg_polyphony']:.2f}")
        print(f"   Max polyphony: {r['max_polyphony']}")
        print(f"   Monophonic: {r['monophonic_ratio']:.1%}")
        print(f"   Notes/sec: {r['notes_per_second']:.2f}")
        print(f"   Black keys: {r['black_key_ratio']:.1%}")
        print(f"   Avg note duration: {r['avg_note_duration']:.3f}s")
        print()

    if results:
        print(
            "Simplest candidate:",
            results[0]["recording"]
        )


if __name__ == "__main__":
    main()
