
class NoteTracker:
    def __init__(
        self,
        fps,
        press_seconds=0.08,
        release_seconds=0.08,
        min_duration=0.10,
    ):
        if fps <= 0:
            raise ValueError("Invalid FPS")

        self.fps = fps

        self.press_frames = max(
            1, round(press_seconds * fps)
        )

        self.release_frames = max(
            1, round(release_seconds * fps)
        )

        self.min_duration = min_duration
        self.states = {}
        self.events = []

    def update(self, pitch, note, candidate, frame_index):
        state = self.states.setdefault(
            pitch,
            {
                "pressed": False,
                "positive_count": 0,
                "negative_count": 0,
                "onset": None,
                "note": note,
            },
        )

        if candidate:
            state["positive_count"] += 1
            state["negative_count"] = 0

            if (
                not state["pressed"]
                and state["positive_count"] >= self.press_frames
            ):
                state["pressed"] = True

                state["onset"] = (
                    frame_index - self.press_frames + 1
                ) / self.fps

        else:
            state["negative_count"] += 1
            state["positive_count"] = 0

            if (
                state["pressed"]
                and state["negative_count"] >= self.release_frames
            ):
                offset = (
                    frame_index - self.release_frames + 1
                ) / self.fps

                self.close_note(pitch, offset)

        return state["pressed"]

    def close_note(self, pitch, offset):
        state = self.states[pitch]
        onset = state["onset"]

        if onset is not None:
            duration = offset - onset

            if duration >= self.min_duration:
                self.events.append({
                    "pitch": pitch,
                    "note": state["note"],
                    "onset": round(onset, 4),
                    "offset": round(offset, 4),
                    "duration": round(duration, 4),
                })

        state["pressed"] = False
        state["onset"] = None
        state["positive_count"] = 0
        state["negative_count"] = 0

    def finalize(self, frame_index):
        timestamp = frame_index / self.fps

        for pitch, state in self.states.items():
            if state["pressed"]:
                self.close_note(pitch, timestamp)

        return sorted(
            self.events,
            key=lambda event: (
                event["onset"],
                event["pitch"],
            ),
        )
