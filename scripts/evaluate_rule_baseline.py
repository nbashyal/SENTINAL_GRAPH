#!/usr/bin/env python3
"""Run metadata-driven baseline evaluation for SENTINEL-GRAPH V1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.evaluation import (
    BASELINES,
    evaluate_runs,
    format_summary_table,
    generate_evaluation_runs,
    write_evaluation_results,
)
from sentinel_graph.simulator import FAILURE_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evaluate_rule_baseline")
    parser.add_argument("--datasets", nargs="+", default=["scifact", "pubmedqa"], choices=["scifact", "pubmedqa"])
    parser.add_argument("--failure-modes", nargs="+", default=list(FAILURE_MODES), choices=FAILURE_MODES)
    parser.add_argument("--episodes-per-setting", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES), choices=BASELINES)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--pretty", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    runs = generate_evaluation_runs(
        datasets=args.datasets,
        failure_modes=args.failure_modes,
        episodes_per_setting=args.episodes_per_setting,
        seed=args.seed,
    )
    summaries = [evaluate_runs(runs, baseline) for baseline in args.baselines]
    payload = {
        "config": {
            "datasets": args.datasets,
            "failure_modes": args.failure_modes,
            "episodes_per_setting": args.episodes_per_setting,
            "seed": args.seed,
            "baselines": args.baselines,
        },
        "summaries": [
            {
                key: value
                for key, value in summary.items()
                if key != "episode_results"
            }
            for summary in summaries
        ],
        "episode_results_by_baseline": {
            summary["baseline"]: summary["episode_results"] for summary in summaries
        },
    }

    if args.pretty:
        print(format_summary_table(payload))
    else:
        print(json.dumps(payload["summaries"], sort_keys=True))

    if args.output_json:
        write_evaluation_results(args.output_json, payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
