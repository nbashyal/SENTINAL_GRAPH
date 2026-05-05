#!/usr/bin/env python3
"""Create reproducible episode-aware split manifests for V2 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.modeling.splits import (
    load_rows,
    make_heldout_dataset_split,
    make_heldout_failure_mode_split,
    make_iid_episode_split,
    write_split_manifest,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="make_v2_split_manifests")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-type", required=True, choices=["iid", "heldout_dataset", "heldout_failure_mode"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--train-dataset")
    parser.add_argument("--test-dataset")
    parser.add_argument("--train-failure-modes", nargs="+")
    parser.add_argument("--test-failure-modes", nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    rows = load_rows(args.input)

    if args.split_type == "iid":
        manifest = make_iid_episode_split(
            rows,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
    elif args.split_type == "heldout_dataset":
        if not args.train_dataset or not args.test_dataset:
            raise ValueError("heldout_dataset split requires --train-dataset and --test-dataset")
        manifest = make_heldout_dataset_split(
            rows,
            train_dataset=args.train_dataset,
            test_dataset=args.test_dataset,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        if not args.train_failure_modes or not args.test_failure_modes:
            raise ValueError(
                "heldout_failure_mode split requires --train-failure-modes and --test-failure-modes"
            )
        manifest = make_heldout_failure_mode_split(
            rows,
            train_failure_modes=args.train_failure_modes,
            test_failure_modes=args.test_failure_modes,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = write_split_manifest(args.output_dir / "split_manifest.json", manifest)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(manifest["summary"], indent=2, sort_keys=True), encoding="utf-8")
    payload = {
        "input": str(args.input),
        "manifest_path": str(manifest_path),
        "output_dir": str(args.output_dir),
        "seed": manifest["seed"],
        "split_type": manifest["split_type"],
        "summary": manifest["summary"],
        "summary_path": str(summary_path),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
