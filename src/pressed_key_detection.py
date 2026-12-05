from note_tracker import NoteTracker
import json
from pathlib import Path
import numpy as np

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT_DIR / "data" / "videos"
GEOMETRY_DIR = ROOT_DIR / "outputs" / "geometry_test"

RECORDING_ID = "2024-09-04_17-02-04"


def load_keyboard_map(recording_id):
    map_path = GEOMETRY_DIR / f"{recording_id}_keyboard_map.json"

    with map_path.open("r", encoding="utf-8") as file:
        keyboard_map = json.load(file)

    return keyboard_map


def extract_roi(frame, key):
    x, y, w, h = key["bbox"]
    return frame[y:y + h, x:x + w]


def estimate_background(recording_id, num_samples=120):
    keyboard_map = load_keyboard_map(recording_id)
    video_path = VIDEOS_DIR / f"{recording_id}.mp4"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    x, y, w, h = keyboard_map["keyboard_bounds"]

    # Skip the initial 5 seconds (experimental).
    start_frame = int(5 * fps)

    if fps <= 0 or total_frames <= start_frame:
        cap.release()
        raise RuntimeError("Invalid video duration or FPS")

    sample_indices = np.linspace(
        start_frame,
        total_frames - 1,
        num_samples,
        dtype=int,
    )

    samples = []

    try:
        for index in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = cap.read()

            if not success:
                continue

            keyboard_roi = frame[y:y + h, x:x + w]

            if keyboard_roi.shape[:2] != (h, w):
                continue

            samples.append(keyboard_roi.copy())

            print(f"Collected samples: {len(samples)}/{num_samples}")

    finally:
        cap.release()

    if not samples:
        raise RuntimeError("No valid background samples collected")

    background = np.median(
        np.stack(samples, axis=0),
        axis=0,
    ).astype(np.uint8)

    output_dir = ROOT_DIR / "outputs" / "note_detection"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{recording_id}_background.png"

    if not cv2.imwrite(str(output_path), background):
        raise RuntimeError(f"Could not save {output_path}")

    print(f"Background samples: {len(samples)}")
    print(f"Background shape: {background.shape}")
    print(f"Background saved: {output_path}")

    return background


def extract_features(current_roi, background_roi, previous_roi=None):
    current_gray = cv2.cvtColor(
        current_roi, cv2.COLOR_BGR2GRAY
    )

    background_gray = cv2.cvtColor(
        background_roi, cv2.COLOR_BGR2GRAY
    )

    difference = cv2.absdiff(
        current_gray, background_gray
    )

    background_score = float(np.mean(difference))

    changed_ratio = float(
        np.mean(difference > 25)
    )

    motion_score = 0.0

    if previous_roi is not None:
        previous_gray = cv2.cvtColor(
            previous_roi, cv2.COLOR_BGR2GRAY
        )

        motion = cv2.absdiff(
            current_gray, previous_gray
        )

        motion_score = float(np.mean(motion))

    return {
        "background_score": background_score,
        "changed_ratio": changed_ratio,
        "motion_score": motion_score,
    }


def is_pressed_candidate(features, key_type):
    background_score = features["background_score"]
    changed_ratio = features["changed_ratio"]

    if key_type == "white":
        return (
            background_score > 18
            and changed_ratio > 0.20
        )

    return (
        background_score > 12
        and changed_ratio > 0.15
    )


def process_video(recording_id):
    keyboard_map = load_keyboard_map(recording_id)
    keys = keyboard_map["keys"]

    video_path = VIDEOS_DIR / f"{recording_id}.mp4"
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS")

    print(f"Recording: {recording_id}")
    print(f"FPS: {fps}")
    print(f"Total keys: {len(keys)}")

    # Start at the keyboard calibration frame.
    frame_index = keyboard_map["frame_index"]
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_index / fps

            if frame.shape[:2] != (
                keyboard_map["image_height"],
                keyboard_map["image_width"],
            ):
                raise ValueError("Frame dimensions do not match keyboard map")

            display = frame.copy()

            for key in keys:
                x, y, w, h = key["bbox"]

                roi = extract_roi(frame, key)

                if roi.size == 0:
                    continue

                color = (
                    (0, 255, 0)
                    if key["type"] == "white"
                    else (0, 165, 255)
                )

                cv2.rectangle(
                    display,
                    (x, y),
                    (x + w - 1, y + h - 1),
                    color,
                    1,
                )

            cv2.putText(
                display,
                f"Time: {timestamp:.2f}s",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            display = cv2.resize(display, (1280, 720))
            cv2.imshow("PianoVision - ROI Inspection", display)

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


def detect_pressed_keys(recording_id, start_seconds=30, duration=30):
    keyboard_map = load_keyboard_map(recording_id)
    keys = keyboard_map["keys"]

    background_path = (
        ROOT_DIR / "outputs" / "note_detection"
        / f"{recording_id}_background.png"
    )

    background = cv2.imread(str(background_path))

    if background is None:
        raise RuntimeError("Background image not found")

    keyboard_x, keyboard_y, keyboard_w, keyboard_h = (
        keyboard_map["keyboard_bounds"]
    )

    if background.shape[:2] != (keyboard_h, keyboard_w):
        raise ValueError("Invalid background dimensions")

    video_path = VIDEOS_DIR / f"{recording_id}.mp4"
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    start_frame = int(start_seconds * fps)
    end_frame = start_frame + int(duration * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_index = start_frame
    previous_frame = None
    tracker = NoteTracker(fps=fps, press_seconds=0.08,
                          release_seconds=0.08, min_duration=0.10)
    stopped_early = False

    try:
        while frame_index < end_frame:
            success, frame = cap.read()

            if not success:
                break

            display = frame.copy()
            detected_notes = []

            for key in keys:
                x, y, w, h = key["bbox"]

                current_roi = extract_roi(frame, key)

                # Convert original frame coordinates
                # to background image coordinates.
                bx = x - keyboard_x
                by = y - keyboard_y

                background_roi = background[
                    by:by + h,
                    bx:bx + w
                ]

                if (
                    current_roi.size == 0
                    or current_roi.shape != background_roi.shape
                ):
                    continue

                previous_roi = None

                if previous_frame is not None:
                    previous_roi = extract_roi(
                        previous_frame, key
                    )

                features = extract_features(
                    current_roi,
                    background_roi,
                    previous_roi,
                )

                candidate = is_pressed_candidate(
                    features,
                    key["type"],
                )

                pressed = tracker.update(
                    key["pitch"], key["note"], candidate, frame_index
                )

                if pressed:
                    detected_notes.append(key["note"])

                    cv2.rectangle(
                        display,
                        (x, y),
                        (x + w - 1, y + h - 1),
                        (0, 0, 255),
                        2,
                    )

                    cv2.putText(
                        display,
                        key["note"],
                        (x, y + h - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 0, 255),
                        1,
                    )

            timestamp = frame_index / fps

            cv2.putText(
                display,
                f"Time: {timestamp:.2f}s",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                display,
                "Tracked candidates: " + ", ".join(detected_notes),
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            display = cv2.resize(display, (1280, 720))

            cv2.imshow(
                "PianoVision - Tracked Key Candidates",
                display,
            )

            previous_frame = frame
            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                stopped_early = True
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


    events = tracker.finalize(frame_index)
    output_dir = ROOT_DIR / "outputs" / "note_detection"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{recording_id}_note_events.json"
    result = {
        "recording_id": recording_id,
        "fps": fps,
        "start_seconds": start_frame / fps,
        "end_seconds": frame_index / fps,
        "stopped_early": stopped_early,
        "events": events,
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)
    print(f"Detected notes: {len(events)}")
    print(f"Output saved: {output_path}")
    return events


if __name__ == "__main__":
    detect_pressed_keys(
        RECORDING_ID,
        start_seconds=0,
        duration=120,
    )