#!/usr/bin/env python3
"""Run V4 structured closed-loop comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.v4_closed_loop import run_v4_structured_closed_loop  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v4_structured_closed_loop")
    parser.add_argument("--baseline-trace-path", type=Path, default=Path("archive/results/v3_full_benchmark/per_episode_traces.jsonl"))
    parser.add_argument("--structured-model-dir", type=Path, default=Path("archive/results/v4_structured_offline/structured_mlp"))
    parser.add_argument("--structured-reward-model-dir", type=Path, default=Path("archive/results/v4_structured_offline/structured_reward_weighted_mlp"))
    parser.add_argument("--output-dir", type=Path, default=Path("archive/results/v4_structured_closed_loop"))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    reward_dir = args.structured_reward_model_dir if args.structured_reward_model_dir.exists() else None
    summary = run_v4_structured_closed_loop(
        baseline_trace_path=args.baseline_trace_path,
        structured_model_dir=args.structured_model_dir,
        structured_reward_model_dir=reward_dir,
        output_dir=args.output_dir,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
