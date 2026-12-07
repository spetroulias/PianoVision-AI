if __package__:
    from .note_tracker import NoteTracker
else:
    from note_tracker import NoteTracker
import json
from pathlib import Path
import numpy as np

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT_DIR / "Data" / "videos"
GEOMETRY_DIR = ROOT_DIR / "Data" / "geometry_test"

RECORDING_ID = "2024-09-04_17-02-04"


def load_keyboard_map(recording_id):
    map_path = GEOMETRY_DIR / f"{recording_id}_keyboard_map.json"

    with map_path.open("r", encoding="utf-8") as file:
        keyboard_map = json.load(file)

    return keyboard_map


def extract_roi(frame, key):
    x, y, w, h = key["bbox"]
    return frame[y : y + h, x : x + w]


def estimate_background(
    recording_id,
    num_samples=120,
    *,
    keyboard_map=None,
    output_dir=None,
    video_path=None,
):
    if keyboard_map is None:
        keyboard_map = load_keyboard_map(recording_id)
    video_path = video_path or VIDEOS_DIR / f"{recording_id}.mp4"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    x, y, w, h = keyboard_map["keyboard_bounds"]

    start_frame = int(5 * fps) if total_frames > int(5 * fps) else 0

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

            keyboard_roi = frame[y : y + h, x : x + w]

            if keyboard_roi.shape[:2] != (h, w):
                continue

            samples.append(keyboard_roi.copy())

    finally:
        cap.release()

    if not samples:
        raise RuntimeError("No valid background samples collected")

    # Temporal median background estimate: https://learnopencv.com/simple-background-estimation-in-videos-using-opencv-c-python/
    background = np.median(
        np.stack(samples, axis=0),
        axis=0,
    ).astype(np.uint8)

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else ROOT_DIR / "outputs" / "note_detection"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{recording_id}_background.png"

    if not cv2.imwrite(str(output_path), background):
        raise RuntimeError(f"Could not save {output_path}")

    print(f"Background samples: {len(samples)}")
    print(f"Background shape: {background.shape}")
    print(f"Background saved: {output_path}")

    return background


def extract_features(current_roi, background_roi, previous_roi=None):
    current_gray = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)
    background_gray = cv2.cvtColor(background_roi, cv2.COLOR_BGR2GRAY)
    # Absolute pixel difference: https://legacy-docs.opencv.org/4.x/d2/de8/group__core__array.html
    difference = cv2.absdiff(current_gray, background_gray)

    background_score = float(np.mean(difference))

    changed_pixels = difference > 25
    changed_ratio = float(np.mean(changed_pixels))

    motion_score = 0.0

    if previous_roi is not None:
        previous_gray = cv2.cvtColor(previous_roi, cv2.COLOR_BGR2GRAY)
        motion = cv2.absdiff(current_gray, previous_gray)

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
        score_threshold = 27
        ratio_threshold = 0.30
    else:
        score_threshold = 18
        ratio_threshold = 0.225

    return background_score > score_threshold and changed_ratio > ratio_threshold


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

                color = (0, 255, 0) if key["type"] == "white" else (0, 165, 255)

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


def detect_pressed_keys(
    recording_id,
    start_seconds=30,
    duration=30,
    *,
    keyboard_map=None,
    output_dir=None,
    display_video=True,
    video_path=None,
):
    if keyboard_map is None:
        keyboard_map = load_keyboard_map(recording_id)
    keys = keyboard_map["keys"]
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else ROOT_DIR / "outputs" / "note_detection"
    )

    background_path = output_dir / f"{recording_id}_background.png"

    background = cv2.imread(str(background_path))

    if background is None:
        raise RuntimeError("Background image not found")

    keyboard_x, keyboard_y, keyboard_w, keyboard_h = keyboard_map["keyboard_bounds"]

    if background.shape[:2] != (keyboard_h, keyboard_w):
        raise ValueError("Invalid background dimensions")

    video_path = video_path or VIDEOS_DIR / f"{recording_id}.mp4"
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
    tracker = NoteTracker(
        fps=fps, press_seconds=0.04, release_seconds=0.04, min_duration=0.06
    )
    stopped_early = False

    try:
        while frame_index < end_frame:
            frame_started = cv2.getTickCount()
            success, frame = cap.read()

            if not success:
                break

            display = frame.copy()
            detected_notes = []

            for key in keys:
                x, y, w, h = key["bbox"]

                current_roi = extract_roi(frame, key)

                bx = x - keyboard_x
                by = y - keyboard_y

                background_roi = background[by : by + h, bx : bx + w]

                if current_roi.size == 0 or current_roi.shape != background_roi.shape:
                    continue

                previous_roi = None

                if previous_frame is not None:
                    previous_roi = extract_roi(previous_frame, key)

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

            display = cv2.resize(display, (1280, 720))

            if display_video:
                cv2.rectangle(display, (0, 0), (1280, 115), (25, 25, 25), -1)
                cv2.putText(
                    display,
                    "MODULE 2 - PRESSED KEY DETECTION",
                    (20, 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    display,
                    f"Video time: {timestamp:.2f}s | Completed notes: {len(tracker.events)}",
                    (20, 69),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                notes = ", ".join(detected_notes) or "None"
                cv2.putText(
                    display,
                    "Detected keys: " + notes[:100],
                    (20, 101),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (100, 220, 255),
                    2,
                )
                cv2.imshow("PianoVision - Live detection", display)

            previous_frame = frame
            frame_index += 1

            if display_video:
                elapsed_ms = (
                    (cv2.getTickCount() - frame_started) * 1000 / cv2.getTickFrequency()
                )
                delay = max(1, round(1000 / fps - elapsed_ms))
                if cv2.waitKey(delay) & 0xFF == ord("q"):
                    stopped_early = True
                    break

    finally:
        cap.release()
        if display_video:
            cv2.destroyAllWindows()

    events = tracker.finalize(frame_index)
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
