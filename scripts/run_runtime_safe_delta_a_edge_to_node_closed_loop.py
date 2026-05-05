#!/usr/bin/env python3
"""Run isolated edge-to-node aggregated closed-loop delta benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.closed_loop import DEFAULT_FAILURE_MODES  # noqa: E402
from sentinel_graph.runtime_safe_delta_closed_loop import (  # noqa: E402
    EdgeToNodeAggregatedConfig,
    run_runtime_safe_edge_to_node_closed_loop,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_runtime_safe_delta_a_edge_to_node_closed_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_delta_a_closed_loop_edge_to_node_aggregated"))
    parser.add_argument("--failure-modes", nargs="*", default=list(DEFAULT_FAILURE_MODES))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--delta-model-dir",
        type=Path,
        default=Path("results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce"),
    )
    parser.add_argument("--edge-confidence-threshold", type=float, default=0.50)
    parser.add_argument("--decrease-fraction-threshold", type=float, default=0.40)
    parser.add_argument("--increase-fraction-threshold", type=float, default=0.40)
    parser.add_argument("--aggregate-score-threshold", type=float, default=0.50)
    parser.add_argument("--conflict-margin", type=float, default=0.10)
    parser.add_argument("--eta-node", type=float, default=0.05)
    parser.add_argument("--max-nodes-changed-per-step", type=int, default=2)
    parser.add_argument("--max-total-abs-node-delta-per-step", type=float, default=0.10)
    parser.add_argument("--include-previous-edge-controller", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = EdgeToNodeAggregatedConfig(
        edge_confidence_threshold=args.edge_confidence_threshold,
        decrease_fraction_threshold=args.decrease_fraction_threshold,
        increase_fraction_threshold=args.increase_fraction_threshold,
        aggregate_score_threshold=args.aggregate_score_threshold,
        conflict_margin=args.conflict_margin,
        eta_node=args.eta_node,
        max_nodes_changed_per_step=args.max_nodes_changed_per_step,
        max_total_abs_node_delta_per_step=args.max_total_abs_node_delta_per_step,
    )
    summary = run_runtime_safe_edge_to_node_closed_loop(
        output_dir=args.output_dir,
        failure_modes=args.failure_modes,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
        delta_model_dir=args.delta_model_dir,
        include_learned_mlp=True,
        include_previous_edge_controller=args.include_previous_edge_controller,
        node_config=config,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
