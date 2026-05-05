#!/usr/bin/env python3
"""Build runtime-safe local-global graph-control dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.runtime_safe_local_global_dataset import (  # noqa: E402
    DEFAULT_CONTROLLER_NAME,
    build_and_write_runtime_safe_local_global_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_runtime_safe_local_global_control_dataset")
    parser.add_argument("--runtime-safe-graphs", type=Path, default=Path("data/runtime_safe_graphs_topology.jsonl"))
    parser.add_argument("--aligned-rows", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--closed-loop-traces", type=Path, default=Path("results/v5_1_topology_closed_loop/per_episode_traces.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/runtime_safe_graphs_local_global_control.jsonl"))
    parser.add_argument("--schema-output", type=Path, default=Path("data/runtime_safe_graphs_local_global_control_schema.json"))
    parser.add_argument("--audit-dir", type=Path, default=Path("results/runtime_safe_local_global_control_dataset_audit"))
    parser.add_argument("--closed-loop-controller-name", default=DEFAULT_CONTROLLER_NAME)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_and_write_runtime_safe_local_global_dataset(
        runtime_safe_graph_path=args.runtime_safe_graphs,
        aligned_rows_path=args.aligned_rows,
        closed_loop_traces_path=args.closed_loop_traces,
        output_path=args.output,
        schema_output_path=args.schema_output,
        audit_dir=args.audit_dir,
        closed_loop_controller_name=args.closed_loop_controller_name,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
