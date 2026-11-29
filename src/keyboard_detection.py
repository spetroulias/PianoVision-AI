"""Locate an 88-key piano in a video and export its estimated key regions."""

import json
from pathlib import Path

import cv2
import numpy as np
import pretty_midi


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
VIDEOS_DIR = ROOT_DIR / "data" / "videos"
OUTPUT_DIR = ROOT_DIR / "outputs" / "geometry_test"

# Sample frames away from the beginning of the recording.
FRAME_INDICES = [600, 900, 1200, 1500, 1800, 2100]

# MIDI pitch classes of C#, D#, F#, G# and A#.
BLACK_PITCH_CLASSES = (1, 3, 6, 8, 10)


def extract_frame(video_path, frame_index=0):
    """Extract a specific frame from a video."""
    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Move to the requested frame before reading it.
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            raise ValueError(f"Could not read frame {frame_index}")

        return frame

    finally:
        cap.release()


def locate_keyboard(frame):
    """Automatically detect and crop the piano keyboard."""
    # White keys are brighter than most of the piano body.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)

    # Closing connects neighboring white keys into a horizontal region.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (75, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Opening removes narrow protrusions, such as parts of the hands.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (200, 1))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Keep wide, short regions; this also helps reject sheet music.
    boxes = [cv2.boundingRect(c) for c in contours]
    candidates = [
        (x, y, w, h) for x, y, w, h in boxes
        if w > frame.shape[1] / 2 and w / h > 6
    ]

    if not candidates:
        raise ValueError("Keyboard not detected")

    # Return the largest candidate and its position in the original frame.
    x, y, w, h = max(candidates, key=lambda box: box[2] * box[3])

    keyboard = frame[y:y + h, x:x + w]

    return keyboard, (x, y, w, h)


def black_key_positions():
    """Return nominal black key positions in units of white-key width."""
    positions = []
    white_count = 0

    # A standard piano has MIDI pitches 21 (A0) to 108 (C8).
    # A black key lies near the boundary after the preceding white key.
    for pitch in range(21, 109):
        if pitch % 12 in BLACK_PITCH_CLASSES:
            positions.append(white_count)
        else:
            white_count += 1

    return positions


def detect_black_keys(keyboard):
    """Fit the known black key pattern to the image."""
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    # Average a horizontal strip to obtain one darkness value per column.
    region = gray[int(height * 0.15):int(height * 0.45), :]
    if region.size == 0 or width < 104:
        raise ValueError("Keyboard crop is too small")

    darkness = (255 - region.mean(axis=0)).astype(np.float32)

    positions = black_key_positions()

    best_score = -1.0
    left = 0
    span = width

    # The crop may contain some extra piano body on either side.
    # Try different keyboard widths and horizontal positions.
    for candidate_width in range(int(width * 0.85), width + 1):
        x = (np.arange(candidate_width) + 0.5) * 52 / candidate_width
        template = np.zeros(candidate_width, dtype=np.float32)

        for position in positions:
            template[np.abs(x - position) < 0.30] = 1

        result = cv2.matchTemplate(
            darkness.reshape(1, -1),
            template.reshape(1, -1),
            cv2.TM_CCOEFF_NORMED
        )
        _, score, _, location = cv2.minMaxLoc(result)

        if score > best_score:
            best_score = score
            left = location[0]
            span = candidate_width

    # Reject regions that do not resemble the expected piano pattern.
    if best_score < 0.45:
        raise ValueError(f"Weak keyboard pattern: {best_score:.2f}")

    key_width = span / 52
    # Approximate black key dimensions; these are not exact contours.
    black_width = max(1, round(key_width * 0.60))
    black_height = int(height * 0.65)
    black_keys = []
    supported = 0

    # Smooth the projection to find nearby dark regions of key width.
    smoothed = np.convolve(
        darkness, np.ones(black_width) / black_width, mode="same"
    )
    radius = max(1, round(key_width * 0.30))
    side = max(1, round(key_width * 0.50))

    for position in positions:
        center = round(left + position * key_width)
        start = max(0, center - radius)
        end = min(width, center + radius + 1)
        peak = start + int(np.argmax(smoothed[start:end]))

        # Refine a key only when its neighborhood provides dark-key evidence.
        contrast = smoothed[peak] - (
            darkness[max(0, peak - side)]
            + darkness[min(width - 1, peak + side)]
        ) / 2

        if contrast >= 25:
            center = peak
            supported += 1

        x = max(0, center - black_width // 2)
        black_keys.append((x, 0, min(black_width, width - x), black_height))

    # Do not accept a layout supported by too few visible dark regions.
    if supported < 24:
        raise ValueError(f"Only {supported}/36 black key positions supported")

    return black_keys, (left, left + span), best_score, supported


def detect_white_keys(keyboard, key_bounds, black_keys):
    """Estimate white key regions using nearby black keys and separators."""
    gray = cv2.cvtColor(keyboard, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    left, right = key_bounds
    key_width = (right - left) / 52
    # Use only the front section of white keys, below the black keys.
    white_top = int(height * 0.65)

    if len(black_keys) != 36 or key_width <= 0:
        raise ValueError("Invalid keyboard geometry")

    # Use black keys as landmarks for the white-key boundaries.
    positions = black_key_positions()

    centers = np.array([x + w / 2 for x, y, w, h in black_keys])
    expected = left + np.array(positions) * key_width
    shifts = centers - expected

    # Smooth nearby offsets: black keys are not always perfectly centered
    # over the white-key separators, and some may be partially hidden.
    smooth_shifts = [
        np.median(shifts[max(0, i - 2):i + 3])
        for i in range(len(shifts))
    ]

    # Interpolate the local corrections for all 53 white-key boundaries.
    boundaries = left + np.arange(53) * key_width
    boundaries += np.interp(np.arange(53), positions, smooth_shifts)
    boundaries = np.clip(boundaries, 0, width)

    # A real separator is a narrow dark line with brighter pixels on both
    # sides. This is more selective than simply finding the darkest pixel.
    region = gray[int(height * 0.75):int(height * 0.95), :]
    if region.size == 0:
        raise ValueError("White key detection region is empty")

    projection = np.median(region, axis=0)
    side = max(2, round(key_width * 0.15))
    radius = max(1, round(key_width * 0.28))
    contrast = np.zeros(width)
    contrast[side:-side] = (
        np.minimum(projection[:-2 * side], projection[2 * side:])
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

        # Reject weak lines and boundaries that create unusually sized keys.
        if (
            contrast[x] >= 8
            and 0.5 * key_width <= x - refined[i - 1] <= 1.5 * key_width
            and 0.5 * key_width <= boundaries[i + 1] - x <= 1.5 * key_width
        ):
            refined[i] = x

    # Keep the geometric estimate if no reliable separator was visible.
    white_keys = []
    for i in range(52):
        x1 = round(refined[i])
        x2 = round(refined[i + 1])
        if x2 <= x1:
            raise ValueError("Invalid white key boundaries")
        white_keys.append((x1, white_top, x2 - x1, height - white_top))

    return white_keys


def assign_pitches(black_keys, white_keys):
    """Assign MIDI pitches from A0 (21) to C8 (108)."""
    black_pitches = [p for p in range(21, 109) if p % 12 in BLACK_PITCH_CLASSES]
    white_pitches = [p for p in range(21, 109) if p % 12 not in BLACK_PITCH_CLASSES]

    if len(black_keys) != 36 or len(white_keys) != 52:
        raise ValueError("Incomplete keyboard layout")

    # Both box lists are ordered from left (low pitch) to right.
    keys = []

    for boxes, pitches, key_type in [
        (black_keys, black_pitches, "black"),
        (white_keys, white_pitches, "white")
    ]:
        for box, pitch in zip(boxes, pitches):
            keys.append({
                "pitch": pitch,
                "note": pretty_midi.note_number_to_name(pitch),
                "type": key_type,
                "bbox": list(box)
            })

    keys.sort(key=lambda key: key["pitch"])
    return keys


def export_keyboard_map(video_path, frame, frame_index, bounds, keys):
    """Export key regions using original video coordinates."""
    offset_x, offset_y, _, _ = bounds
    height, width = frame.shape[:2]
    mapped_keys = []

    # Convert ROI coordinates without changing the original key list.
    for key in keys:
        x, y, w, h = key["bbox"]
        x += offset_x
        y += offset_y

        mapped_keys.append({
            **key,
            "bbox": [x, y, w, h],
            "polygon": [
                [x, y], [x + w, y],
                [x + w, y + h], [x, y + h]
            ]
        })

    keyboard_map = {
        "recording_id": video_path.stem,
        "annotation_type": "automatic",
        "frame_index": frame_index,
        "coordinate_system": "original_frame",
        "image_width": width,
        "image_height": height,
        "keyboard_bounds": list(bounds),
        "keys": mapped_keys
    }

    output_path = OUTPUT_DIR / f"{video_path.stem}_keyboard_map.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(keyboard_map, file, indent=4)


def main():
    """Process every dataset video and report the technical pass rate."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_paths = sorted(VIDEOS_DIR.glob("*.mp4"))
    passed = 0

    for video_path in video_paths:
        print(f"\nTesting: {video_path.name}")
        best = None
        best_score = -1.0

        # Keep the frame with the strongest valid pattern match.
        for frame_index in FRAME_INDICES:
            try:
                frame = extract_frame(video_path, frame_index)
                keyboard, bounds = locate_keyboard(frame)

                black_keys, key_bounds, score, supported = detect_black_keys(
                    keyboard
                )
                white_keys = detect_white_keys(keyboard, key_bounds, black_keys)
                keys = assign_pitches(black_keys, white_keys)

                print(
                    f"Frame {frame_index}: score={score:.2f}, "
                    f"supported={supported}/36"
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

        # Save an annotated image to check the estimated key positions.
        for key in keys:
            x, y, w, h = key["bbox"]
            color = (0, 255, 0) if key["type"] == "white" else (0, 165, 255)
            cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), color, 1)
            cv2.putText(
                overlay, key["note"], (x + 2, y + h - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1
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

    # A pass means successful map generation, not verified key accuracy.
    total = len(video_paths)
    print("\n--- TEST RESULTS ---")
    print(f"Total videos: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    if total:
        print(f"Pass rate: {passed / total * 100:.2f}%")


if __name__ == "__main__":
    main()
