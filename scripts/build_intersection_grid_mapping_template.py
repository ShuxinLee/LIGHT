"""Build an intersection-to-grid mapping template.

The generated file is a template unless the user explicitly provides a
technical-validation grid. It never invents empirical grid assignments.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "outputs" / "behavior_signal_summary"
INTERSECTION_REPORT = SUMMARY_DIR / "signal_intersections_report.csv"
GRID_CANDIDATES_REPORT = SUMMARY_DIR / "behavior_grid_candidates.csv"
OUTPUT_TEMPLATE = ROOT / "data" / "behavior" / "intersection_grid_mapping_template.csv"


def read_intersections(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_grid_candidates(style_file: Optional[Path]) -> int:
    if style_file is None or not style_file.exists():
        return 0
    frame = pd.read_csv(style_file)
    columns = {str(column).strip().lower(): str(column) for column in frame.columns}
    if "grid_x" not in columns or "grid_y" not in columns:
        return 0
    candidates = frame[[columns["grid_x"], columns["grid_y"]]].drop_duplicates().sort_values(
        [columns["grid_x"], columns["grid_y"]]
    )
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(GRID_CANDIDATES_REPORT, index=False, encoding="utf-8-sig")
    return len(candidates)


def build_template(
    intersections: List[Dict[str, str]],
    output_path: Path,
    style_file: Optional[Path],
    technical_grid_x: Optional[str],
    technical_grid_y: Optional[str],
    technical_template: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidate_count = write_grid_candidates(style_file)
    use_technical = technical_grid_x is not None and technical_grid_y is not None

    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = ["intersection_id", "grid_x", "grid_y", "mapping_method", "note"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in intersections:
            if technical_template:
                grid_x = ""
                grid_y = ""
                method = "technical_validation_pending_grid"
                note = "TECHNICAL_VALIDATION_ONLY_NOT_FOR_FORMAL_EMPIRICAL_RESULT; USER_MUST_FILL_GRID_X_GRID_Y"
            elif use_technical:
                grid_x = technical_grid_x
                grid_y = technical_grid_y
                method = "technical_validation_single_grid"
                note = "TECHNICAL_VALIDATION_ONLY_NOT_FOR_FORMAL_EMPIRICAL_RESULT"
            else:
                grid_x = ""
                grid_y = ""
                method = "manual_required"
                if style_file is None:
                    note = "STYLE_FILE_NOT_PROVIDED_NOT_READY"
                elif candidate_count:
                    note = f"MANUAL_MAPPING_REQUIRED; candidate grids written to {GRID_CANDIDATES_REPORT}"
                else:
                    note = "STYLE_FILE_HAS_NO_GRID_X_GRID_Y_NOT_READY"
            writer.writerow(
                {
                    "intersection_id": row.get("intersection_id", ""),
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "mapping_method": method,
                    "note": note,
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intersections", default=str(INTERSECTION_REPORT))
    parser.add_argument("--style_file", default="", help="grid_time_style_distribution_wide.csv")
    parser.add_argument("--output", default=str(OUTPUT_TEMPLATE))
    parser.add_argument("--technical_validation_grid_x", default=None)
    parser.add_argument("--technical_validation_grid_y", default=None)
    parser.add_argument(
        "--technical_template",
        action="store_true",
        help="Write a blank technical-validation template with the required warning note",
    )
    args = parser.parse_args()

    intersection_path = Path(args.intersections)
    if not intersection_path.exists():
        print(f"[FAIL] Missing signal intersection report: {intersection_path}")
        return 1

    style_file = Path(args.style_file) if args.style_file else None
    if style_file is not None and not style_file.exists():
        print(f"[WARN] style_file does not exist; template will remain NOT READY: {style_file}")
        style_file = None

    intersections = read_intersections(intersection_path)
    build_template(
        intersections=intersections,
        output_path=Path(args.output),
        style_file=style_file,
        technical_grid_x=args.technical_validation_grid_x,
        technical_grid_y=args.technical_validation_grid_y,
        technical_template=args.technical_template,
    )
    print(f"[PASS] template={Path(args.output)}")
    print(f"[PASS] intersections={len(intersections)}")
    if args.technical_template or (
        args.technical_validation_grid_x is not None and args.technical_validation_grid_y is not None
    ):
        print("[WARN] technical validation mapping is NOT a formal empirical mapping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
