"""CLI entrypoints for fixture inspection and simulation smoke runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .datasets import fixture_path, load_fixture_records
from .export import export_simulation_artifacts
from .simulator import FAILURE_MODES, simulate_episode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentinel-graph")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fixtures_parser = subparsers.add_parser("fixtures", help="Inspect local fixture metadata.")
    fixtures_parser.add_argument("--dataset", choices=["scifact", "pubmedqa"], required=True)

    simulate_parser = subparsers.add_parser("simulate", help="Run a deterministic scaffold simulation.")
    simulate_parser.add_argument("--dataset", choices=["scifact", "pubmedqa"], default="scifact")
    simulate_parser.add_argument("--seed", type=int, default=0)
    simulate_parser.add_argument("--failure-mode", choices=FAILURE_MODES, default="clean")
    simulate_parser.add_argument("--output-dir", type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "fixtures":
        records = load_fixture_records(args.dataset)
        payload = {
            "dataset": args.dataset,
            "path": str(fixture_path(args.dataset)),
            "records": len(records),
        }
        print(json.dumps(payload, sort_keys=True))
        return 0

    if args.command == "simulate":
        episode, training_rows = simulate_episode(
            dataset_name=args.dataset,
            seed=args.seed,
            failure_mode=args.failure_mode,
        )
        payload = {
            "episode_id": episode.episode_id,
            "failure_mode": args.failure_mode,
            "training_rows": len(training_rows),
            "outcome_summary": training_rows[0].metadata["outcome_summary"],
        }
        if args.output_dir:
            export_simulation_artifacts(
                args.output_dir,
                episodes=[episode],
                training_rows=training_rows,
            )
            payload["output_dir"] = str(args.output_dir)
        print(json.dumps(payload, sort_keys=True))
        return 0

    parser.error("Unknown command")
    return 2
