"""Build a small dense behavior graph for Changsha4x4 intersections."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.behavior_graph import build_behavior_graph, graph_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mapping_file",
        default="data/behavior/changsha/intersection_grid_mapping.csv",
    )
    parser.add_argument(
        "--edge_file",
        default="data/behavior/changsha/changsha4x4_intersection_graph_edges.csv",
    )
    parser.add_argument(
        "--adjacency_file",
        default="data/behavior/changsha/changsha4x4_intersection_adjacency.npy",
    )
    parser.add_argument(
        "--report_file",
        default="outputs/behavior_signal_summary/bcg_ppo_upgrade/behavior_graph_check.md",
    )
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    edges, adjacency = build_behavior_graph(
        mapping_file=args.mapping_file,
        edge_file=args.edge_file,
        adjacency_file=args.adjacency_file,
        k=args.k,
    )
    summary = graph_summary(edges, adjacency)
    report = Path(args.report_file)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join(
            [
                "# Changsha4x4 Behavior Graph Check",
                "",
                f"- mapping_file: `{args.mapping_file}`",
                f"- edge_file: `{args.edge_file}`",
                f"- adjacency_file: `{args.adjacency_file}`",
                f"- k_nearest: {args.k}",
                f"- num_nodes: {summary['num_nodes']}",
                f"- num_edges: {summary['num_edges']}",
                f"- self_loops: {summary['self_loops']}",
                f"- density: {summary['density']:.4f}",
                f"- symmetric: {summary['symmetric']}",
                "",
                "This graph is used only for behavior-aware signal-control representation learning.",
                "It does not encode route guidance, rerouting, OD redistribution, or dynamic assignment.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.edge_file}")
    print(f"wrote {args.adjacency_file}")
    print(f"wrote {args.report_file}")


if __name__ == "__main__":
    main()
