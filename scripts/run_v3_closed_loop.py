#!/usr/bin/env python3
"""Run SENTINEL-GRAPH V3 closed-loop controller evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.closed_loop import (  # noqa: E402
    DEFAULT_CONTROLLER_ORDER,
    DEFAULT_FAILURE_MODES,
    run_closed_loop_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v3_closed_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("results/v3_full_benchmark"))
    parser.add_argument("--controllers", nargs="+", default=None)
    parser.add_argument("--failure-modes", nargs="+", default=DEFAULT_FAILURE_MODES)
    parser.add_argument("--max-episodes-per-dataset", type=int, default=None)
    parser.add_argument("--episodes-per-dataset-per-failure-mode", type=int, default=25)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-experimental-hybrid", action="store_true", default=True)
    parser.add_argument("--exclude-experimental-hybrid", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    controllers = args.controllers if args.controllers is not None else list(DEFAULT_CONTROLLER_ORDER)
    summary = run_closed_loop_evaluation(
        output_dir=args.output_dir,
        controllers=controllers,
        failure_modes=args.failure_modes,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        episodes_per_dataset_per_failure_mode=args.episodes_per_dataset_per_failure_mode,
        seed=args.seed,
        max_rounds=args.max_rounds,
        include_experimental_hybrid=(args.include_experimental_hybrid and not args.exclude_experimental_hybrid),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
