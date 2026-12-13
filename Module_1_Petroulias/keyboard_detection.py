"""Locate an 88-key piano in a video and export its estimated key regions."""

import json
from pathlib import Path

import cv2
import numpy as np
import pretty_midi


ROOT_DIR = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT_DIR / "Data" / "videos"
OUTPUT_DIR = ROOT_DIR / "Data" / "geometry_test"

FRAME_INDICES = [600, 900, 1200, 1500, 1800, 2100]

BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)


def extract_frame(video_path, frame_index=0):
    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            raise ValueError(f"Could not read frame {frame_index}")

        return frame

    finally:
        cap.release()


def locate_keyboard(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Thresholding: https://opencv.org/image-thresholding-using-opencv/
    _, binary = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)

    # Opening and closing: https://legacy-docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (75, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (200, 1))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    # Contour bounding boxes: https://docs.opencv.org/4.x/da/d0c/tutorial_bounding_rects_circles.html
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w > frame.shape[1] / 2 and w / h > 6:
            candidates.append((x, y, w, h))

    if not candidates:
        raise ValueError("Keyboard not detected")

    x, y, w, h = max(candidates, key=lambda box: box[2] * box[3])

    keyboard = frame[y : y + h, x : x + w]

    return keyboard, (x, y, w, h)


def black_key_positions():
    positions = []
    white_count = 0

    for pitch in range(21, 109):
        if pitch % 12 in BLACK_PITCH_CLASSES:
            positions.append(white_count)
        else:
            white_count += 1

    return positions


def detect_black_keys(keyboard):
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    region = gray[int(height * 0.15) : int(height * 0.45), :]
    if region.size == 0 or width < 104:
        raise ValueError("Keyboard crop is too small")

    darkness = (255 - region.mean(axis=0)).astype(np.float32)

    positions = black_key_positions()

    best_score = -1.0
    left = 0
    span = width

    for candidate_width in range(int(width * 0.85), width + 1):
        x = (np.arange(candidate_width) + 0.5) * 52 / candidate_width
        template = np.zeros(candidate_width, dtype=np.float32)

        for position in positions:
            template[np.abs(x - position) < 0.30] = 1

        # Template matching: https://legacy-docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html
        result = cv2.matchTemplate(
            darkness.reshape(1, -1), template.reshape(1, -1), cv2.TM_CCOEFF_NORMED
        )
        _, score, _, location = cv2.minMaxLoc(result)

        if score > best_score:
            best_score = score
            left = location[0]
            span = candidate_width

    if best_score < 0.45:
        raise ValueError(f"Weak keyboard pattern: {best_score:.2f}")

    key_width = span / 52
    black_width = max(1, round(key_width * 0.60))
    black_height = int(height * 0.65)
    black_keys = []
    supported = 0

    smoothed = np.convolve(darkness, np.ones(black_width) / black_width, mode="same")
    radius = max(1, round(key_width * 0.30))
    side = max(1, round(key_width * 0.50))

    for position in positions:
        center = round(left + position * key_width)
        start = max(0, center - radius)
        end = min(width, center + radius + 1)
        peak = start + int(np.argmax(smoothed[start:end]))

        contrast = (
            smoothed[peak]
            - (darkness[max(0, peak - side)] + darkness[min(width - 1, peak + side)])
            / 2
        )

        if contrast >= 25:
            center = peak
            supported += 1

        x = max(0, center - black_width // 2)
        black_keys.append((x, 0, min(black_width, width - x), black_height))

    if supported < 24:
        raise ValueError(f"Only {supported}/36 black key positions supported")

    return black_keys, (left, left + span), best_score, supported


def detect_white_keys(keyboard, key_bounds, black_keys):
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    left, right = key_bounds
    key_width = (right - left) / 52
    white_top = int(height * 0.65)

    if len(black_keys) != 36 or key_width <= 0:
        raise ValueError("Invalid keyboard geometry")

    positions = black_key_positions()

    centers = np.array([x + w / 2 for x, y, w, h in black_keys])
    expected = left + np.array(positions) * key_width
    shifts = centers - expected

    smooth_shifts = []
    for i in range(len(shifts)):
        neighbors = shifts[max(0, i - 2) : i + 3]
        smooth_shifts.append(np.median(neighbors))

    boundaries = left + np.arange(53) * key_width
    # Linear interpolation: https://numpy.org/doc/stable/reference/generated/numpy.interp.html
    boundaries += np.interp(np.arange(53), positions, smooth_shifts)
    boundaries = np.clip(boundaries, 0, width)

    region = gray[int(height * 0.75) : int(height * 0.95), :]
    if region.size == 0:
        raise ValueError("White key detection region is empty")

    projection = np.median(region, axis=0)
    side = max(2, round(key_width * 0.15))
    radius = max(1, round(key_width * 0.28))
    contrast = np.zeros(width)
    contrast[side:-side] = (
        np.minimum(projection[: -2 * side], projection[2 * side :])
        - projection[side:-side]
    )

    refined = boundaries.copy()
    for i in range(1, 52):
        center = round(boundaries[i])
        start = max(side, center - radius)
        end = min(width - side, center + radius + 1)

        if start >= end:
            continue

        x = start + int(np.argmax(contrast[start:end]))

        left_width = x - refined[i - 1]
        right_width = boundaries[i + 1] - x
        valid_left = 0.5 * key_width <= left_width <= 1.5 * key_width
        valid_right = 0.5 * key_width <= right_width <= 1.5 * key_width
        if contrast[x] >= 8 and valid_left and valid_right:
            refined[i] = x

    white_keys = []
    for i in range(52):
        x1 = round(refined[i])
        x2 = round(refined[i + 1])
        if x2 <= x1:
            raise ValueError("Invalid white key boundaries")
        white_keys.append((x1, white_top, x2 - x1, height - white_top))

    return white_keys


def assign_pitches(black_keys, white_keys):
    black_pitches = []
    white_pitches = []
    for pitch in range(21, 109):
        if pitch % 12 in BLACK_PITCH_CLASSES:
            black_pitches.append(pitch)
        else:
            white_pitches.append(pitch)

    if len(black_keys) != 36 or len(white_keys) != 52:
        raise ValueError("Incomplete keyboard layout")

    keys = []

    for boxes, pitches, key_type in [
        (black_keys, black_pitches, "black"),
        (white_keys, white_pitches, "white"),
    ]:
        for box, pitch in zip(boxes, pitches):
            keys.append(
                {
                    "pitch": pitch,
                    "note": pretty_midi.note_number_to_name(pitch),
                    "type": key_type,
                    "bbox": list(box),
                }
            )

    keys.sort(key=lambda key: key["pitch"])
    return keys


def export_keyboard_map(
    video_path, frame, frame_index, bounds, keys, *, output_dir=None
):
    offset_x, offset_y, _, _ = bounds
    height, width = frame.shape[:2]
    mapped_keys = []

    for key in keys:
        x, y, w, h = key["bbox"]
        x += offset_x
        y += offset_y

        mapped_keys.append(
            {
                **key,
                "bbox": [x, y, w, h],
                "polygon": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            }
        )

    keyboard_map = {
        "recording_id": video_path.stem,
        "annotation_type": "automatic",
        "frame_index": frame_index,
        "coordinate_system": "original_frame",
        "image_width": width,
        "image_height": height,
        "keyboard_bounds": list(bounds),
        "keys": mapped_keys,
    }

    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_keyboard_map.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(keyboard_map, file, indent=4)
    return keyboard_map


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_paths = sorted(VIDEOS_DIR.glob("*.mp4"))
    passed = 0

    for video_path in video_paths:
        print(f"\nTesting: {video_path.name}")
        best = None
        best_score = -1.0

        for frame_index in FRAME_INDICES:
            try:
                frame = extract_frame(video_path, frame_index)
                keyboard, bounds = locate_keyboard(frame)

                black_keys, key_bounds, score, supported = detect_black_keys(keyboard)
                white_keys = detect_white_keys(keyboard, key_bounds, black_keys)
                keys = assign_pitches(black_keys, white_keys)

                print(
                    f"Frame {frame_index}: score={score:.2f}, supported={supported}/36"
                )

                if score > best_score:
                    best_score = score
                    best = (frame, keyboard, bounds, frame_index, keys)

            except (ValueError, cv2.error) as error:
                print(f"Frame {frame_index} failed: {error}")

        if best is None:
            print("FAILED")
            continue

        frame, keyboard, bounds, frame_index, keys = best
        overlay = keyboard.copy()

        for key in keys:
            x, y, w, h = key["bbox"]
            color = (0, 255, 0) if key["type"] == "white" else (0, 165, 255)
            cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), color, 1)
            cv2.putText(
                overlay,
                key["note"],
                (x + 2, y + h - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                color,
                1,
            )

        try:
            output_path = OUTPUT_DIR / f"{video_path.stem}_overlay.png"
            if not cv2.imwrite(str(output_path), overlay):
                raise IOError(f"Could not save {output_path}")

            export_keyboard_map(video_path, frame, frame_index, bounds, keys)
        except (OSError, cv2.error) as error:
            print(f"FAILED: {error}")
            continue

        print(f"PASSED: frame {frame_index}, {len(keys)} estimated keys")
        passed += 1

    total = len(video_paths)
    print("\n--- TEST RESULTS ---")
    print(f"Total videos: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    if total:
        print(f"Pass rate: {passed / total * 100:.2f}%")


if __name__ == "__main__":
    main()
