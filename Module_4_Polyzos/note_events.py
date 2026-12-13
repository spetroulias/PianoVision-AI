"""Shared PianoVision v1 note-event CSV contract (standard library only)."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


FIELDS = ("pitch", "onset_sec", "duration_sec")


@dataclass(frozen=True)
class NoteEvent:
    pitch: int
    onset_sec: float
    duration_sec: Optional[float] = None

    def __post_init__(self):
        if type(self.pitch) is not int or not 21 <= self.pitch <= 108:
            raise ValueError("pitch must be an integer from 21 to 108")
        if not math.isfinite(self.onset_sec) or self.onset_sec < 0:
            raise ValueError("onset_sec must be finite and nonnegative")
        if self.duration_sec is not None and (
            not math.isfinite(self.duration_sec) or self.duration_sec <= 0
        ):
            raise ValueError("duration_sec must be finite and positive or None")


def _key(event):
    return event.onset_sec, event.pitch


def _validate(events):
    previous = None
    for event in events:
        key = _key(event)
        if previous is not None and key <= previous:
            raise ValueError(
                "Events must be sorted by onset_sec then pitch, without duplicates"
            )
        previous = key


def read_note_events(path):
    events = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, [])) != FIELDS:
            raise ValueError(f"Expected CSV header: {','.join(FIELDS)}")
        for row_number, row in enumerate(reader, 2):
            try:
                pitch, onset, duration = row
                events.append(
                    NoteEvent(
                        int(pitch), float(onset), float(duration) if duration else None
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid note event on row {row_number}: {error}"
                ) from error
    _validate(events)
    return events


def write_note_events(path, events: Iterable[NoteEvent]):
    ordered = sorted(events, key=_key)
    _validate(ordered)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for event in ordered:
            writer.writerow(
                (
                    event.pitch,
                    event.onset_sec,
                    "" if event.duration_sec is None else event.duration_sec,
                )
            )
