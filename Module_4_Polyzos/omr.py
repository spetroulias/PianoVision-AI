"""Classical staff and full-page sheet music recognition."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from Module_4_Polyzos.note_events import NoteEvent, write_note_events
from dataclasses import dataclass, asdict
from .pdf_render import render_pdf
import sys


TREBLE_STEPS = (64, 65, 67, 69, 71, 72, 74, 76, 77)


def _staff_lines(ink):
    width = ink.shape[1]
    # Extract horizontal lines: https://docs.opencv.org/3.3.0/d1/dee/tutorial_moprh_lines_detection.html
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((1, max(10, width // 3)), np.uint8)
    )
    rows = np.flatnonzero(np.count_nonzero(horizontal, axis=1) > width * 0.45)
    bands = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    bands = [band for band in bands if len(band)]
    if len(bands) != 5:
        raise ValueError(f"Expected exactly five staff lines, found {len(bands)}")
    centers = np.array([np.mean(band) for band in bands])
    spacing = float(np.median(np.diff(centers)))
    if spacing < 8 or np.max(np.abs(np.diff(centers) - spacing)) > spacing * 0.2:
        raise ValueError("Staff spacing is too small or uneven")
    return bands, centers, spacing


def read_staff(image, bpm=120):
    if not np.isfinite(bpm) or bpm <= 0:
        raise ValueError("BPM must be finite and positive")
    if image is None or image.ndim not in (2, 3):
        raise ValueError("Expected a readable grayscale or BGR staff image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Otsu thresholding: https://opencv.org/image-thresholding-using-opencv/
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    bands, centers, space = _staff_lines(ink)
    without_lines = ink.copy()
    for band in bands:
        without_lines[band, :] = 0
    band_height = max(map(len, bands))
    # Morphological repair and extraction: https://legacy-docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
    repaired = cv2.morphologyEx(
        without_lines, cv2.MORPH_CLOSE, np.ones((band_height + 2, 1), np.uint8)
    )
    stems = cv2.morphologyEx(
        repaired, cv2.MORPH_OPEN, np.ones((max(3, round(space * 1.65)), 1), np.uint8)
    )
    heads = cv2.morphologyEx(
        repaired, cv2.MORPH_OPEN, np.ones((1, max(3, round(space * 0.45))), np.uint8)
    )
    heads = cv2.morphologyEx(
        heads,
        cv2.MORPH_CLOSE,
        np.ones((max(3, round(space * 0.60)), max(3, round(space * 0.30))), np.uint8),
    )
    contours, _ = cv2.findContours(heads, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.55 * space <= w <= 1.8 * space and 0.45 * space <= h <= 1.5 * space):
            continue
        cx, cy = x + (w - 1) / 2, y + (h - 1) / 2
        step_float = (centers[-1] - cy) / (space / 2)
        step = round(step_float)
        if not 0 <= step < len(TREBLE_STEPS) or abs(step_float - step) > 0.40:
            continue
        ax, bx = (
            max(0, round(cx - w * 0.22)),
            min(ink.shape[1], round(cx + w * 0.22) + 1),
        )
        ay, by = (
            max(0, round(cy - h * 0.22)),
            min(ink.shape[0], round(cy + h * 0.22) + 1),
        )
        region = without_lines[ay:by, ax:bx]
        valid = np.ones(region.shape[0], dtype=bool)
        for band in bands:
            valid &= ~np.isin(np.arange(ay, by), band)
        if not np.any(valid) or not region.size:
            continue
        fill = np.count_nonzero(region[valid]) / region[valid].size
        filled = fill >= 0.50
        l, r = (
            max(0, x - round(space * 0.25)),
            min(ink.shape[1], x + w + round(space * 0.25)),
        )
        top, bottom = (
            max(0, y - round(space * 3.5)),
            min(ink.shape[0], y + h + round(space * 3.5)),
        )
        has_stem = np.any(
            np.count_nonzero(stems[top:bottom, l:r], axis=0) >= space * 1.65
        )
        if filled and not has_stem:
            raise ValueError(
                "Filled notehead without detectable stem; unsupported notation or poor segmentation"
            )
        if filled:
            beats = 1
        elif has_stem:
            beats = 2
        else:
            beats = 4
        detected.append((cx, TREBLE_STEPS[step], beats))
    if not detected:
        raise ValueError("No supported noteheads detected")
    detected.sort()
    if any(b[0] - a[0] < space * 0.60 for a, b in zip(detected, detected[1:])):
        raise ValueError(
            "Simultaneous or overlapping notes are outside the supported monophonic subset"
        )
    t = 0.0
    events = []
    for _, pitch, beats in detected:
        duration = beats * 60 / bpm
        events.append(NoteEvent(pitch, t, duration))
        t += duration
    return events


def build_sheet_library(manifest_path, output_dir):
    manifest_path, output_dir = Path(manifest_path), Path(output_dir)
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalog = []
    for entry in entries:
        rid = entry["recording_id"]
        if Path(rid).name != rid or not rid:
            raise ValueError("Invalid recording ID")
        events = []
        offset = 0.0
        for image_path in entry["staff_images"]:
            path = manifest_path.parent / image_path
            staff = read_staff(cv2.imread(str(path)), entry["bpm"])
            events.extend(
                NoteEvent(e.pitch, e.onset_sec + offset, e.duration_sec) for e in staff
            )
            offset = events[-1].onset_sec + events[-1].duration_sec
        if not events:
            raise ValueError(f"No events for {rid}")
        file = f"{rid}.csv"
        write_note_events(output_dir / file, events)
        catalog.append(
            {
                "recording_id": rid,
                "title": entry["title"],
                "composer": entry["composer"],
                "file": file,
                "note_count": len(events),
                "bpm": entry["bpm"],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return catalog


@dataclass(frozen=True)
class Staff:
    lines: tuple
    spacing: float
    left: int
    right: int
    bands: tuple


@dataclass(frozen=True)
class Head:
    x: float
    y: float
    step: int
    pitch: int
    kind: str
    score: float
    staff: int
    duration_quarters_estimate: float | None = None
    stem_direction: str | None = None
    beam_count_estimate: int = 0


def binarize(image):
    if image is None:
        raise ValueError("Invalid image")
    gray = image
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Otsu thresholding: https://opencv.org/image-thresholding-using-opencv/
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def deskew_page(image):
    gray = image
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Canny and Hough line detection: https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800,
        80,
        minLineLength=max(50, round(w * 0.10)),
        maxLineGap=max(8, round(w * 0.018)),
    )
    if lines is None:
        return image, 0.0
    segments = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x2 == x1:
            continue
        angle = float(np.degrees(np.arctan((y2 - y1) / (x2 - x1))))
        if abs(angle) <= 4:
            segments.append((abs(x2 - x1), angle))
    if len(segments) < 5:
        return image, 0.0
    longest = sorted(segments, reverse=True)[: max(5, len(segments) // 5)]
    angle = float(np.median([a for _, a in longest]))
    if abs(angle) < 0.12:
        return image, 0.0
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    white = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image, rotation, (w, h), flags=cv2.INTER_LINEAR, borderValue=white
    ), angle


def detect_staves(ink):
    height, width = ink.shape
    # Staff-line morphology: https://docs.opencv.org/3.3.0/d1/dee/tutorial_moprh_lines_detection.html
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((1, max(15, round(width * 0.12))), np.uint8)
    )
    row_sum = np.count_nonzero(horizontal, axis=1)
    rows = np.flatnonzero(row_sum >= max(20, width * 0.14))
    bands = [b for b in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(b)]
    centers = np.array([b.mean() for b in bands])
    result = []
    i = 0
    while i + 4 < len(bands):
        group = centers[i : i + 5]
        gaps = np.diff(group)
        spacing = float(np.median(gaps))
        valid_spacing = 6 <= spacing <= width * 0.035
        even_spacing = np.max(np.abs(gaps - spacing)) <= max(2, spacing * 0.22)
        if not (valid_spacing and even_spacing):
            i += 1
            continue
        selected = bands[i : i + 5]
        if any(len(b) > spacing * 0.48 for b in selected):
            i += 1
            continue
        coverage = np.sum(
            [np.any(horizontal[b, :] > 0, axis=0) for b in selected], axis=0
        )
        cols = np.flatnonzero(coverage >= 3)
        if len(cols) < width * 0.13:
            i += 1
            continue
        result.append(
            Staff(
                tuple(float(x) for x in group),
                spacing,
                int(cols[0]),
                int(cols[-1]),
                tuple(tuple(int(y) for y in b) for b in selected),
            )
        )
        i += 5
    return result


def pitch_from_step(step, clef, signature=None):
    bottom = {"treble": 4 * 7 + 2, "bass": 2 * 7 + 4}[clef]
    octave, letter = divmod(bottom + step, 7)
    natural = (octave + 1) * 12 + (0, 2, 4, 5, 7, 9, 11)[letter]
    return natural + (signature or {}).get("CDEFGAB"[letter], 0)


def _templates(space):
    width = max(11, round(space * 2.15) | 1)
    height = max(9, round(space * 1.65) | 1)
    center = (width // 2, height // 2)
    for kind in ("filled", "hollow"):
        for w, h in ((1.15, 0.85), (1.35, 0.90), (1.05, 0.72), (1.50, 1.02)):
            template = np.zeros((height, width), np.uint8)
            axes = (max(2, round(space * w / 2)), max(2, round(space * h / 2)))
            cv2.ellipse(template, center, axes, -20, 0, 360, 255, -1)
            if kind == "hollow":
                cv2.ellipse(
                    template,
                    center,
                    (max(1, round(axes[0] * 0.63)), max(1, round(axes[1] * 0.47))),
                    -20,
                    0,
                    360,
                    0,
                    -1,
                )
            yield kind, template


def _stem_info(stem_mask, repaired, cx, cy, spacing):
    height, width = stem_mask.shape
    left = max(0, round(cx - spacing * 0.85))
    right = min(width, round(cx + spacing * 0.85) + 1)
    top = max(0, round(cy - spacing * 4.5))
    bottom = min(height, round(cy + spacing * 4.5) + 1)
    best = None
    for x in range(left, right):
        rows = np.flatnonzero(stem_mask[top:bottom, x]) + top
        for band in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            if (
                len(band) < spacing * 1.6
                or band[0] > cy + spacing * 0.6
                or band[-1] < cy - spacing * 0.6
            ):
                continue
            above = cy - band[0]
            below = band[-1] - cy
            if max(above, below) < spacing * 1.2:
                continue
            candidate = (
                len(band),
                x,
                int(band[0]),
                int(band[-1]),
                "up" if above >= below else "down",
            )
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        return None, 0
    _, x, a, b, direction = best
    tip = a if direction == "up" else b
    ylo = max(0, tip - round(spacing * 0.9))
    yhi = min(height, tip + round(spacing * 1.1) + 1)
    beams = 0
    for side in (-1, 1):
        x1 = min(width, max(0, round(x + side * spacing * 0.35)))
        x2 = min(width, max(0, round(x + side * spacing * 1.35) + 1))
        lo, hi = sorted((x1, x2))
        if hi - lo < max(2, spacing * 0.5):
            continue
        mask = np.count_nonzero(repaired[ylo:yhi, lo:hi], axis=1) >= (hi - lo) * 0.62
        hits = np.flatnonzero(mask)
        bands = [
            z
            for z in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
            if len(z) >= max(2, round(spacing * 0.12))
        ]
        beams = max(beams, min(2, len(bands)))
    return direction, beams


def detect_heads(
    ink,
    staff,
    index,
    clef,
    signature=None,
    header_spaces=7.0,
    max_ledger_steps=5,
    threshold=0.66,
    lower=None,
    upper=None,
):
    spacing = staff.spacing
    y0 = max(0, round(staff.lines[0] - (max_ledger_steps + 1) * spacing / 2))
    y1 = min(
        ink.shape[0], round(staff.lines[-1] + (max_ledger_steps + 1) * spacing / 2) + 1
    )
    if lower is not None:
        y0 = max(y0, int(lower))
    if upper is not None:
        y1 = min(y1, int(upper))
    x0 = max(0, round(staff.left + header_spaces * spacing - spacing))
    x1 = min(ink.shape[1], staff.right + round(spacing))
    roi = ink[y0:y1, x0:x1].copy()
    for band in staff.bands:
        for row in band:
            if y0 <= row < y1:
                roi[row - y0, :] = 0
    thickness = max(len(b) for b in staff.bands)
    # Morphological opening and closing: https://legacy-docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
    repaired = cv2.morphologyEx(
        roi, cv2.MORPH_CLOSE, np.ones((max(3, (thickness + 2) | 1), 1), np.uint8)
    )
    body = cv2.morphologyEx(
        repaired, cv2.MORPH_OPEN, np.ones((1, max(2, round(spacing * 0.27))), np.uint8)
    )
    stems = cv2.morphologyEx(
        repaired, cv2.MORPH_OPEN, np.ones((max(3, round(spacing * 1.6)), 1), np.uint8)
    )
    adaptive_threshold = max(
        0.54, threshold - max(0.0, thickness / spacing - 0.16) * 0.30
    )
    candidates = []
    for kind, template in _templates(spacing):
        th, tw = template.shape
        if body.shape[0] < th or body.shape[1] < tw:
            continue
        # Normalized template matching: https://legacy-docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html
        response = cv2.matchTemplate(
            repaired if kind == "hollow" else body, template, cv2.TM_CCOEFF_NORMED
        )
        neighborhood = max(3, round(spacing * 0.45) | 1)
        maxima = cv2.dilate(response, np.ones((neighborhood, neighborhood), np.uint8))
        minimum = (
            adaptive_threshold
            if kind == "filled"
            else max(0.52, adaptive_threshold - 0.07)
        )
        yy, xx = np.where((response >= minimum) & (response >= maxima - 1e-6))
        for y, x in zip(yy, xx):
            cx = float(x + x0 + tw // 2)
            cy = float(y + y0 + th // 2)
            if (
                cx < staff.left + header_spaces * spacing
                or cx > staff.right + spacing * 0.3
            ):
                continue
            step_float = (staff.lines[-1] - cy) / (spacing / 2)
            step = round(step_float)
            if (
                not -max_ledger_steps <= step <= 8 + max_ledger_steps
                or abs(step_float - step) > 0.38
            ):
                continue
            pitch = pitch_from_step(step, clef, signature)
            if not 21 <= pitch <= 108:
                continue
            if step <= -2 or step >= 10:
                ledger_step = step
                if step % 2:
                    if step < 0:
                        ledger_step = step + 1
                    else:
                        ledger_step = step - 1
                ly = round(staff.lines[-1] - ledger_step * spacing / 2)
                l = max(0, round(cx - spacing * 0.95))
                r = min(ink.shape[1], round(cx + spacing * 0.95) + 1)
                patch = ink[max(0, ly - 2) : ly + 3, l:r]
                if (
                    not patch.size
                    or np.max(np.count_nonzero(patch, axis=1)) < spacing * 0.90
                ):
                    continue
            candidates.append(
                Head(cx, cy, step, pitch, kind, float(response[y, x]), index)
            )
    selected = []
    for candidate in sorted(candidates, key=lambda h: -h.score):
        if any(
            abs(h.x - candidate.x) < spacing * 0.70
            and abs(h.y - candidate.y) < spacing * 0.42
            for h in selected
        ):
            continue
        selected.append(candidate)
    final = []
    for head in selected:
        cx, cy = head.x - x0, head.y - y0
        direction, beams = _stem_info(stems, repaired, cx, cy, spacing)
        if head.kind == "filled":
            if direction is None and head.score < 0.73:
                continue
            duration = None if direction is None else 1 / (2**beams)
        else:
            duration = 2.0 if direction else 4.0
        final.append(
            Head(
                head.x,
                head.y,
                head.step,
                head.pitch,
                head.kind,
                head.score,
                head.staff,
                duration,
                direction,
                beams,
            )
        )
    return sorted(final, key=lambda h: (h.x, h.y))


def analyze_page(
    image, clefs=("treble", "bass"), signature=None, header_spaces=7.0, threshold=0.66
):
    ink = binarize(image)
    staves = detect_staves(ink)
    heads = []
    for i, staff in enumerate(staves):
        lower = None
        upper = None
        if i > 0:
            lower = (staves[i - 1].lines[-1] + staff.lines[0]) / 2
        if i < len(staves) - 1:
            upper = (staff.lines[-1] + staves[i + 1].lines[0]) / 2
        heads.extend(
            detect_heads(
                ink,
                staff,
                i,
                clefs[i % len(clefs)],
                signature,
                header_spaces,
                threshold=threshold,
                lower=lower,
                upper=upper,
            )
        )
    return staves, heads


def ordered_groups(staves, heads, staves_per_system=2):
    groups = []
    for start in range(0, len(staves), staves_per_system):
        subset = sorted(
            (h for h in heads if start <= h.staff < start + staves_per_system),
            key=lambda h: h.x,
        )
        scale = float(
            np.median([s.spacing for s in staves[start : start + staves_per_system]])
        )
        current = []
        for head in subset:
            if current and head.x - current[0].x > scale * 0.55:
                groups.append(current)
                current = []
            current.append(head)
        if current:
            groups.append(current)
    return groups


def make_overlay(image, staves, heads, show_pitch=True):
    overlay = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    )
    for staff in staves:
        for y in staff.lines:
            cv2.line(
                overlay, (staff.left, round(y)), (staff.right, round(y)), (0, 180, 0), 1
            )
    for h in heads:
        s = staves[h.staff].spacing
        color = (0, 0, 255) if h.kind == "filled" else (255, 0, 180)
        cv2.rectangle(
            overlay,
            (round(h.x - s * 0.7), round(h.y - s * 0.55)),
            (round(h.x + s * 0.7), round(h.y + s * 0.55)),
            color,
            2,
        )
        if show_pitch:
            cv2.putText(
                overlay,
                str(h.pitch),
                (round(h.x - s * 0.5), round(h.y - s * 0.65)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.35, s / 38),
                color,
                1,
                cv2.LINE_AA,
            )
    return overlay


def analyze_pdf(
    pdf,
    output,
    first=1,
    last=1,
    dpi=240,
    clefs=("treble", "bass"),
    signature=None,
    header_spaces=7.0,
    threshold=0.66,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pages = render_pdf(pdf, output / "pages", first, last, dpi)
    report = []
    visual_groups = []
    for page in pages:
        image, angle = deskew_page(cv2.imread(str(page)))
        staves, heads = analyze_page(image, clefs, signature, header_spaces, threshold)
        warning = None
        if not staves:
            warning = "No staff lines detected"
        elif len(staves) % len(clefs):
            warning = "Incomplete paired system; pitch order excluded"
        groups = ordered_groups(staves, heads, len(clefs)) if warning is None else []
        visual_groups.extend(
            {
                "pitches": sorted({h.pitch for h in group}),
                "page": int(page.stem.split("_")[-1]),
                "x": float(np.mean([h.x for h in group])),
                "duration_quarters_estimates": [
                    h.duration_quarters_estimate for h in group
                ],
            }
            for group in groups
        )
        cv2.imwrite(
            str(output / f"{page.stem}_overlay.png"), make_overlay(image, staves, heads)
        )
        report.append(
            {
                "page": int(page.stem.split("_")[-1]),
                "deskew_degrees": angle,
                "staves": [asdict(s) for s in staves],
                "heads": [asdict(h) for h in heads],
                "visual_groups": len(groups),
                "warning": warning,
            }
        )
    result = {
        "pdf": Path(pdf).name,
        "timing_mode": "ordinal_not_seconds",
        "clefs": clefs,
        "key_signature": signature or {},
        "pages": report,
        "groups": visual_groups,
        "note_count": sum(len(g["pitches"]) for g in visual_groups),
        "onset_groups": len(visual_groups),
    }
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def staff_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Restricted classical OMR: single treble staff, natural monophonic notes."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("Data/library/sheet_music"))
    args = parser.parse_args(argv)
    print(
        f"Built {len(build_sheet_library(args.manifest, args.output))} score references"
    )


def page_main(argv=None):
    p = argparse.ArgumentParser(
        description="Classical raster OMR: detect staves and notehead positions on full pages."
    )
    p.add_argument("pdf", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=1)
    p.add_argument("--dpi", type=int, default=240)
    p.add_argument(
        "--clefs", nargs="+", choices=("treble", "bass"), default=["treble", "bass"]
    )
    p.add_argument("--signature", default="{}", help='JSON, e.g. {"B":-1,"E":-1}')
    p.add_argument("--header-spaces", type=float, default=7.0)
    p.add_argument("--threshold", type=float, default=0.66)
    args = p.parse_args(argv)
    result = analyze_pdf(
        args.pdf,
        args.output,
        args.first,
        args.last,
        args.dpi,
        tuple(args.clefs),
        json.loads(args.signature),
        args.header_spaces,
        args.threshold,
    )
    print(
        json.dumps(
            {
                "note_count": result["note_count"],
                "onset_groups": result["onset_groups"],
                "staves_per_page": [len(p["staves"]) for p in result["pages"]],
            },
            indent=2,
        )
    )


def main():
    commands = {"staff": staff_main, "page": page_main}
    if len(sys.argv) > 1 and sys.argv[1] in commands:
        commands[sys.argv[1]](sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(commands))
    parser.parse_args()


if __name__ == "__main__":
    main()
