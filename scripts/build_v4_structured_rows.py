#!/usr/bin/env python3
"""Build structured V4 training rows from V2 rows plus V3 traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.export import read_jsonl, write_jsonl  # noqa: E402
from sentinel_graph.v4_structured import build_rule_oracle_trace_index, build_structured_rows  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_v4_structured_rows")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/training_rows_real_v2.jsonl"),
    )
    parser.add_argument(
        "--v3-traces",
        type=Path,
        default=Path("results/v3_full_benchmark/per_episode_traces.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/training_rows_real_v4_structured.jsonl"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    rows = read_jsonl(args.input)
    trace_index = build_rule_oracle_trace_index(args.v3_traces) if args.v3_traces.exists() else None
    structured_rows = build_structured_rows(rows, rule_oracle_trace_index=trace_index)
    write_jsonl(args.output, structured_rows)

    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "output_rows": len(structured_rows),
                "input_path": str(args.input),
                "v3_trace_path": str(args.v3_traces),
                "output_path": str(args.output),
                "matched_rule_oracle_traces": len(trace_index or {}),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
