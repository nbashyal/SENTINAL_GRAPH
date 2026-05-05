#!/usr/bin/env python3
"""Run refinement diagnostics over saved SENTINEL-GRAPH V3 traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.v3_diagnostics import run_v3_refinement_diagnostics  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v3_refinement_diagnostics")
    parser.add_argument(
        "--trace-path",
        type=Path,
        default=Path("results/v3_full_benchmark/per_episode_traces.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/v3_refinement_diagnostics"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_v3_refinement_diagnostics(
        trace_path=args.trace_path,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
