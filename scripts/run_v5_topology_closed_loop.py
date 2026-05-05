#!/usr/bin/env python3
"""Run the V5 topology-focused closed-loop benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.v5_classical_topology_controller import ClassicalTopologyConfig  # noqa: E402
from sentinel_graph.v5_topology_closed_loop import run_v5_topology_closed_loop  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v5_topology_closed_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("results/v5_1_topology_closed_loop"))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--failure-modes", nargs="*", default=None)
    parser.add_argument("--include-v5-baseline-mlp", action="store_true")
    parser.add_argument("--include-v5-1-models", action="store_true")
    parser.add_argument("--include-classical-controller", action="store_true")
    parser.add_argument("--harmful-weight-threshold", type=float, default=0.22)
    parser.add_argument("--productive-underweight-threshold", type=float, default=0.20)
    parser.add_argument("--dominant-agent-threshold", type=float, default=0.27)
    parser.add_argument("--entropy-low-threshold", type=float, default=0.94)
    parser.add_argument("--fragmentation-threshold", type=float, default=1.5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_v5_topology_closed_loop(
        output_dir=args.output_dir,
        failure_modes=list(args.failure_modes) if args.failure_modes else None,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
        include_v5_baseline_mlp=args.include_v5_baseline_mlp,
        include_v5_1_models=args.include_v5_1_models,
        include_classical_controller=args.include_classical_controller,
        classical_config=ClassicalTopologyConfig(
            harmful_weight_threshold=args.harmful_weight_threshold,
            productive_underweight_threshold=args.productive_underweight_threshold,
            dominant_agent_threshold=args.dominant_agent_threshold,
            entropy_low_threshold=args.entropy_low_threshold,
            fragmentation_component_threshold=args.fragmentation_threshold,
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
