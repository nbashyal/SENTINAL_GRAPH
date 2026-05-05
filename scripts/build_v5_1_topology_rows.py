#!/usr/bin/env python3
"""Build V5.1 runtime-aligned topology training rows from V2 rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.export import read_jsonl, write_jsonl  # noqa: E402
from sentinel_graph.v5_topology import build_topology_rows, summarize_topology_targets  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_v5_1_topology_rows")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v2.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = read_jsonl(args.input)
    topology_rows = build_topology_rows(rows, apply_runtime_equivalent_pressure=True)
    write_jsonl(args.output, topology_rows)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "output_rows": len(topology_rows),
                "input_path": str(args.input),
                "output_path": str(args.output),
                "target_summary": summarize_topology_targets(topology_rows),
                "runtime_aligned": True,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
