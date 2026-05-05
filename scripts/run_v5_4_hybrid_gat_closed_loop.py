#!/usr/bin/env python3
"""Audit-only closed-loop entrypoint for the isolated V5.4 hybrid GAT probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.v5_4_hybrid_closed_loop import run_v5_4_hybrid_closed_loop_probe  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v5_4_hybrid_gat_closed_loop")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2"),
    )
    parser.add_argument(
        "--graph-input",
        type=Path,
        default=Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt"),
    )
    parser.add_argument(
        "--rows-input",
        type=Path,
        default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v5_4_graph_native_probe/closed_loop_hybrid_gat_v2_concat"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_v5_4_hybrid_closed_loop_probe(
        model_dir=args.model_dir,
        graph_input=args.graph_input,
        rows_input=args.rows_input,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
