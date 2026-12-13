"""Read MIDI files and build the reference catalog."""

from collections import defaultdict, deque
from bisect import bisect_right
from pathlib import Path
import struct
from Module_4_Polyzos.note_events import NoteEvent, read_note_events, write_note_events
import json


# Standard MIDI file variable-length quantities: https://museinfo.sapp.org/doc/formats/midifile/
def _vlq(data, offset):
    value = 0
    for _ in range(4):
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 127)
        if byte < 128:
            return value, offset
    raise ValueError("Invalid MIDI variable-length quantity")


# MIDI track events and running status: https://museinfo.sapp.org/doc/formats/midifile/
def _track(data):
    tick = offset = 0
    running = None
    while offset < len(data):
        delta, offset = _vlq(data, offset)
        tick += delta
        status = data[offset]
        if status >= 128:
            offset += 1
            running = status if status < 240 else None
        elif running is not None:
            status = running
        else:
            raise ValueError("Missing running status")
        if status == 255:
            kind = data[offset]
            length, offset = _vlq(data, offset + 1)
            payload = data[offset : offset + length]
            offset += length
            if kind == 81 and length == 3:
                yield tick, "tempo", int.from_bytes(payload, "big")
            if kind == 47:
                break
        elif status in (240, 247):
            length, offset = _vlq(data, offset)
            offset += length
        elif status < 240:
            kind = status >> 4
            size = 1 if kind in (12, 13) else 2
            payload = data[offset : offset + size]
            if len(payload) != size:
                raise ValueError("Truncated MIDI event")
            offset += size
            if kind in (8, 9):
                pitch, velocity = payload
                event_type = "off"
                if kind == 9 and velocity:
                    event_type = "on"
                yield tick, event_type, (status & 15, pitch)
        else:
            raise ValueError(f"Unsupported MIDI status {status}")


# MIDI header, tracks and tempo events: https://museinfo.sapp.org/doc/formats/midifile/
def parse_midi(path):
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("Not a Standard MIDI File")
    header_length = int.from_bytes(data[4:8], "big")
    fmt, count, division = struct.unpack(">HHH", data[8:14])
    if fmt not in (0, 1) or not division or division & 0x8000:
        raise ValueError(
            "Only format 0/1 MIDI with ticks per quarter note is supported"
        )
    offset = 8 + header_length
    tempos = {0: 500000}
    notes = []
    for _ in range(count):
        if data[offset : offset + 4] != b"MTrk":
            raise ValueError("Missing MIDI track")
        length = int.from_bytes(data[offset + 4 : offset + 8], "big")
        start = offset + 8
        offset = start + length
        if offset > len(data):
            raise ValueError("Truncated MIDI track")
        active = defaultdict(deque)
        for tick, kind, value in _track(data[start:offset]):
            if kind == "tempo":
                if value <= 0:
                    raise ValueError("Invalid tempo")
                tempos[tick] = value
                continue
            channel, pitch = value
            if channel == 9 or not 21 <= pitch <= 108:
                continue
            if kind == "on":
                active[value].append(tick)
            elif active[value]:
                onset = active[value].popleft()
                if tick > onset:
                    notes.append((pitch, onset, tick))
        for (_, pitch), queue in active.items():
            notes.extend((pitch, onset, None) for onset in queue)
    ticks = sorted(tempos)
    elapsed = [0.0]
    for a, b in zip(ticks, ticks[1:]):
        elapsed.append(elapsed[-1] + (b - a) * tempos[a] / division / 1e6)

    def seconds(tick):
        i = bisect_right(ticks, tick) - 1
        return elapsed[i] + (tick - ticks[i]) * tempos[ticks[i]] / division / 1e6

    unique = {}
    for pitch, onset, end in notes:
        key = (pitch, onset)
        if key not in unique or (
            end is not None and (unique[key] is None or end > unique[key])
        ):
            unique[key] = end
    events = []
    ordered_notes = sorted(unique.items(), key=lambda item: (item[0][1], item[0][0]))
    for (pitch, onset), end in ordered_notes:
        start_seconds = seconds(onset)
        duration = None
        if end is not None:
            duration = seconds(end) - start_seconds
        events.append(NoteEvent(pitch, start_seconds, duration))
    tempo_map = [
        {"onset_sec": seconds(tick), "bpm": 60e6 / tempos[tick]} for tick in ticks
    ]
    return events, tempo_map


def read_midi(path):
    return parse_midi(path)[0]


def build_library(dataset_dir, output_dir):
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    config = json.loads((dataset_dir / "dataset_config.json").read_text())
    metadata = {
        row["record_time"]: row
        for row in json.loads((dataset_dir / "metadata.json").read_text()).values()
    }
    catalog = []
    for recording in config["recordings"]:
        rid = recording["id"]
        events, tempo_map = parse_midi(dataset_dir / "reference" / f"{rid}.mid")
        if not events:
            raise ValueError(f"No notes in {rid}")
        file = f"{rid}.csv"
        write_note_events(output_dir / file, events)
        catalog.append(
            {
                "recording_id": rid,
                "title": metadata[rid]["piece"],
                "composer": metadata[rid]["composer"],
                "split": recording["split"],
                "file": file,
                "note_count": len(events),
                "tempo_map": tempo_map,
            }
        )
    (output_dir / "catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return catalog


def load_library(directory):
    directory = Path(directory)
    catalog = json.loads((directory / "catalog.json").read_text(encoding="utf-8"))
    return [(entry, read_note_events(directory / entry["file"])) for entry in catalog]
