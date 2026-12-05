from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_INPUT = Path(
    "data/behavior/changsha/grid_time_style_distribution_changsha4x4_formal_main_subset.csv"
)
DEFAULT_OUTPUT_DIR = Path("data/behavior/changsha/coverage_masks")
DEFAULT_REPORT_DIR = Path("outputs/behavior_signal_summary/partc_evidence_7g")


def _format_level(level: int) -> str:
    return f"coverage_{level}"


def _sample_retained(df: pd.DataFrame, ratio: float, seed: int) -> pd.Index:
    if ratio >= 1.0:
        return df.index
    retained_count = max(1, int(round(len(df) * ratio)))
    return df.sample(n=retained_count, random_state=seed).index.sort_values()


def build_masks(
    input_csv: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    levels: Iterable[int] = (25, 50, 75, 100),
    seed: int = 42,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    required = {
        "grid_x",
        "grid_y",
        "time_bin",
        "total_trip_count",
        "calm_count",
        "neutral_count",
        "aggressive_count",
        "calm_share",
        "neutral_share",
        "aggressive_share",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"behavior subset is missing required columns: {missing}")

    rows = []
    for level in levels:
        level_name = _format_level(level)
        ratio = level / 100.0
        retained_idx = _sample_retained(df, ratio, seed)
        retained_df = df.loc[retained_idx].copy()
        mask_df = df[["grid_x", "grid_y", "time_bin"]].copy()
        mask_df["retained"] = mask_df.index.isin(retained_idx)
        mask_df["coverage_level"] = level_name
        mask_df["mask_seed"] = seed if level < 100 else "all"

        if level == 100:
            mask_path = output_dir / "coverage_100.csv"
            subset_path = output_dir / (
                "grid_time_style_distribution_changsha4x4_formal_main_subset_coverage_100.csv"
            )
        else:
            mask_path = output_dir / f"{level_name}_seed{seed}.csv"
            subset_path = output_dir / (
                "grid_time_style_distribution_changsha4x4_formal_main_subset_"
                f"{level_name}_seed{seed}.csv"
            )

        mask_df.to_csv(mask_path, index=False)
        retained_df.to_csv(subset_path, index=False)

        share_sum = (
            retained_df[["calm_share", "neutral_share", "aggressive_share"]].sum(axis=1)
            if not retained_df.empty
            else pd.Series(dtype=float)
        )
        max_share_error = float((share_sum - 1.0).abs().max()) if not share_sum.empty else 0.0
        rows.append(
            {
                "coverage_level": level_name,
                "mask_seed": seed if level < 100 else "all",
                "input_rows": len(df),
                "retained_rows": len(retained_df),
                "fallback_rows": len(df) - len(retained_df),
                "retained_ratio": len(retained_df) / len(df) if len(df) else 0.0,
                "fallback_ratio": 1.0 - (len(retained_df) / len(df) if len(df) else 0.0),
                "unique_grids_retained": retained_df[["grid_x", "grid_y"]].drop_duplicates().shape[0],
                "unique_time_bins_retained": retained_df["time_bin"].nunique(),
                "max_share_sum_error": max_share_error,
                "mask_file": str(mask_path),
                "masked_behavior_file": str(subset_path),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "coverage_mask_summary.csv", index=False)

    report_lines = [
        "# 7G Coverage Mask Report",
        "",
        f"Input behavior subset: `{input_csv}`",
        f"Total available behavior records: {len(df)}",
        "",
        "The masks retain real observed behavior records only. Masked records are not imputed; "
        "the runtime behavior provider should fall back to its configured default behavior distribution.",
        "",
        "| coverage | retained rows | fallback rows | retained ratio | masked behavior file |",
        "|---|---:|---:|---:|---|",
    ]
    for row in rows:
        report_lines.append(
            f"| {row['coverage_level']} | {row['retained_rows']} | {row['fallback_rows']} | "
            f"{row['retained_ratio']:.4f} | `{row['masked_behavior_file']}` |"
        )
    report_lines.extend(
        [
            "",
            "Quality checks:",
            "- Behavior share columns are preserved from the source data.",
            "- New behavior records are not synthesized.",
            "- Traffic demand, route files, reward definition, and action space are not changed by these masks.",
        ]
    )
    (output_dir / "coverage_mask_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    (report_dir / "coverage_mask_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build behavior coverage masks for 7G sensitivity tests.")
    parser.add_argument("--input_csv", default=str(DEFAULT_INPUT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--report_dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_masks(
        input_csv=Path(args.input_csv),
        output_dir=Path(args.output_dir),
        report_dir=Path(args.report_dir),
        seed=args.seed,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
