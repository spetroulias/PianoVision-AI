"""Evaluate a fixed excerpt protocol for every dataset recording."""

import argparse
import json
from pathlib import Path

from run_pipeline import ROOT, run_video, save_json, summarize_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=15)
    parser.add_argument("--duration", type=float, default=15)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refresh-geometry", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((ROOT / "Data/library/midi/catalog.json").read_text())
    rows = []
    for entry in catalog:
        rid = entry["recording_id"]
        try:
            result = run_video(
                rid,
                args.output / rid,
                start=args.start,
                duration=args.duration,
                samples=args.samples,
                workers=args.workers,
                refresh_geometry=args.refresh_geometry,
                evaluate=True,
            )
            row = {k: v for k, v in result.items() if k != "rankings"}
        except Exception as exc:
            row = {
                "recording_id": rid,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        summary = summarize_batch(rows)
        summary["protocol"] = {
            "start": args.start,
            "duration": args.duration,
            "samples": args.samples,
            "refresh_geometry": args.refresh_geometry,
        }
        save_json(args.output / "summary.json", summary)
        print(
            f"[{len(rows)}/{len(catalog)}] {entry['title']}: {row['status']} "
            f"{row.get('evaluation', {}).get('true_ranks', {})}",
            flush=True,
        )


if __name__ == "__main__":
    main()
