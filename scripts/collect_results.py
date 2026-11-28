#!/usr/bin/env python3
"""Merge only program-generated FDCP summaries and training curves for the web API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = {"baseline": 0, "calibrate": 1, "adaptive": 2, "calibrate_align": 3}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dirs", nargs="*", type=Path)
    parser.add_argument("--curve-models", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "raw")
    args = parser.parse_args()

    result_dirs = args.result_dirs
    if result_dirs is None:
        result_dirs = [
            path
            for path in sorted((ROOT / "results" / "raw").glob("formal-e30-seed*"))
            if (path / "summary.json").is_file()
        ]
    if not result_dirs:
        raise SystemExit("No formal summary.json directories found; run eval first.")

    rows = []
    for directory in result_dirs:
        summary_path = directory / "summary.json"
        payload = read_json(summary_path)
        if payload.get("mock") is not False:
            raise ValueError(f"Refusing mock summary: {summary_path}")
        for row in payload.get("results", []):
            if row.get("episodes") != 200:
                raise ValueError(f"Formal result must contain 200 episodes: {summary_path}")
            rows.append(row)
    rows.sort(key=lambda row: (row["seed"], METHOD_ORDER.get(row["method"], 99)))

    curve_models = args.curve_models
    if curve_models is None:
        curve_models = sorted((ROOT / "checkpoints").glob("*curves*"))
    curves = []
    for model_dir in curve_models:
        curve_path = model_dir / "training-curve.json"
        if curve_path.is_file():
            curves.extend(read_json(curve_path).get("curves", []))
    curves.sort(key=lambda row: (row["method"], row["epoch"]))

    write_json(args.output_dir / "summary.json", {"mock": False, "results": rows})
    write_json(args.output_dir / "curves.json", {"curves": curves})
    print(f"Merged {len(rows)} formal summaries and {len(curves)} real curve points into {args.output_dir}")


if __name__ == "__main__":
    main()
