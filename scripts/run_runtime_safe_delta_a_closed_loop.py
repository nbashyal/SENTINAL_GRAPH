#!/usr/bin/env python3
"""Run isolated conservative closed-loop edge-delta benchmark on runtime-safe graph states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.closed_loop import DEFAULT_FAILURE_MODES  # noqa: E402
from sentinel_graph.runtime_safe_delta_closed_loop import run_runtime_safe_delta_closed_loop  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_runtime_safe_delta_a_closed_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_delta_a_closed_loop_edge_conservative"))
    parser.add_argument("--failure-modes", nargs="*", default=list(DEFAULT_FAILURE_MODES))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--delta-model-dir",
        type=Path,
        default=Path("results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_runtime_safe_delta_closed_loop(
        output_dir=args.output_dir,
        failure_modes=args.failure_modes,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
        delta_model_dir=args.delta_model_dir,
        include_learned_mlp=True,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
