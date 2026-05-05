#!/usr/bin/env python3
"""Run isolated hierarchical local-global closed-loop benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.closed_loop import DEFAULT_FAILURE_MODES  # noqa: E402
from sentinel_graph.runtime_safe_local_global_closed_loop import (  # noqa: E402
    HierarchicalLocalGlobalConfig,
    run_runtime_safe_local_global_closed_loop,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_runtime_safe_local_global_closed_loop")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_local_global_closed_loop_hierarchical"))
    parser.add_argument("--failure-modes", nargs="*", default=list(DEFAULT_FAILURE_MODES))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-global-model-dir", type=Path, default=Path("results/runtime_safe_local_global_control_training"))
    parser.add_argument("--delta-model-dir", type=Path, default=Path("results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce"))
    parser.add_argument("--graph-action-threshold", type=float, default=0.55)
    parser.add_argument("--liveness-risk-threshold", type=float, default=0.60)
    parser.add_argument("--low-success-threshold", type=float, default=0.45)
    parser.add_argument("--node-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--edge-support-threshold", type=float, default=0.35)
    parser.add_argument("--eta-node", type=float, default=0.05)
    parser.add_argument("--eta-quarantine", type=float, default=0.10)
    parser.add_argument("--max-nodes-changed-per-step", type=int, default=2)
    parser.add_argument("--max-total-abs-node-delta-per-step", type=float, default=0.10)
    parser.add_argument("--skip-edge-to-node-baseline", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_runtime_safe_local_global_closed_loop(
        output_dir=args.output_dir,
        failure_modes=args.failure_modes,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
        local_global_model_dir=args.local_global_model_dir,
        delta_model_dir=args.delta_model_dir,
        include_previous_edge_to_node=not args.skip_edge_to_node_baseline,
        config=HierarchicalLocalGlobalConfig(
            graph_action_threshold=args.graph_action_threshold,
            liveness_risk_threshold=args.liveness_risk_threshold,
            low_success_threshold=args.low_success_threshold,
            node_confidence_threshold=args.node_confidence_threshold,
            edge_support_threshold=args.edge_support_threshold,
            eta_node=args.eta_node,
            eta_quarantine=args.eta_quarantine,
            max_nodes_changed_per_step=args.max_nodes_changed_per_step,
            max_total_abs_node_delta_per_step=args.max_total_abs_node_delta_per_step,
        ),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
