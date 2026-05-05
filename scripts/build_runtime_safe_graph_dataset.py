#!/usr/bin/env python3
"""Build the canonical runtime-safe topology graph dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.runtime_safe_graph_dataset import build_runtime_safe_graph_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_runtime_safe_graph_dataset")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/runtime_safe_graphs_topology.jsonl"))
    parser.add_argument("--schema-output", type=Path, default=Path("data/runtime_safe_graphs_topology_schema.json"))
    parser.add_argument("--audit-dir", type=Path, default=Path("results/runtime_safe_graph_dataset_audit"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_runtime_safe_graph_dataset(
        input_path=args.input,
        output_path=args.output,
        schema_path=args.schema_output,
        audit_dir=args.audit_dir,
        apply_runtime_equivalent_pressure=True,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
