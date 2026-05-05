#!/usr/bin/env python3
"""Run the V2.1 benchmark suite and aggregate results under results/v2_1/."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SPLITS = {
    "iid": REPO_ROOT / "data" / "splits" / "v2_iid" / "split_manifest.json",
    "scifact_to_pubmedqa": REPO_ROOT / "data" / "splits" / "v2_scifact_to_pubmedqa" / "split_manifest.json",
    "pubmedqa_to_scifact": REPO_ROOT / "data" / "splits" / "v2_pubmedqa_to_scifact" / "split_manifest.json",
    "heldout_failure_mode": REPO_ROOT / "data" / "splits" / "v2_failure_holdout" / "split_manifest.json",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v2_1_evals")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data" / "training_rows_real_v2.jsonl")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results" / "v2_1")
    parser.add_argument("--splits", nargs="+", choices=sorted(DEFAULT_SPLITS), default=sorted(DEFAULT_SPLITS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--sequence-lengths", nargs="+", default=["2", "4", "8", "full"])
    return parser


def _run_command(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def _read_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_summary_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    per_head_rows: list[dict[str, object]] = []
    run_manifest: list[dict[str, object]] = []

    for split_name in args.splits:
        split_manifest = DEFAULT_SPLITS[split_name]
        split_dir = args.results_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        mlp_dir = split_dir / "feature_mlp"
        mlp_command = [
            sys.executable,
            "scripts/train_feature_mlp.py",
            "--input",
            str(args.input),
            "--split-manifest",
            str(split_manifest),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--output-dir",
            str(mlp_dir),
        ]
        if args.class_weighted_loss:
            mlp_command.append("--class-weighted-loss")
        _run_command(mlp_command)
        run_manifest.append({"split": split_name, "model": "feature_mlp", "output_dir": str(mlp_dir)})
        mlp_metrics = _read_metrics(mlp_dir / "metrics.json")
        summary_rows.append(
            {
                "split": split_name,
                "model": "feature_mlp",
                "sequence_length": "1",
                "mean_accuracy": mlp_metrics["test"]["mean_accuracy"],
                "mean_macro_f1": mlp_metrics["test"]["mean_macro_f1"],
                "mean_weighted_f1": mlp_metrics["test"]["mean_weighted_f1"],
            }
        )
        for head_name, head_metrics in mlp_metrics["test"]["per_head"].items():
            per_head_rows.append(
                {
                    "split": split_name,
                    "model": "feature_mlp",
                    "sequence_length": "1",
                    "head": head_name,
                    "accuracy": head_metrics["accuracy"],
                    "macro_f1": head_metrics["macro_f1"],
                    "weighted_f1": head_metrics["weighted_f1"],
                }
            )

        for sequence_length in args.sequence_lengths:
            max_sequence_length = None if sequence_length == "full" else int(sequence_length)
            for model_name, script_name in (
                ("sequence_gru", "scripts/train_sequence_gru.py"),
                ("hybrid_mlp_gru", "scripts/train_hybrid_mlp_gru.py"),
            ):
                output_dir = split_dir / model_name / f"len_{sequence_length}"
                command = [
                    sys.executable,
                    script_name,
                    "--input",
                    str(args.input),
                    "--split-manifest",
                    str(split_manifest),
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    str(args.batch_size),
                    "--seed",
                    str(args.seed),
                    "--output-dir",
                    str(output_dir),
                ]
                if args.class_weighted_loss:
                    command.append("--class-weighted-loss")
                if max_sequence_length is not None:
                    command.extend(["--max-sequence-length", str(max_sequence_length)])
                _run_command(command)
                run_manifest.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "sequence_length": sequence_length,
                        "output_dir": str(output_dir),
                    }
                )
                metrics = _read_metrics(output_dir / "metrics.json")
                summary_rows.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "sequence_length": sequence_length,
                        "mean_accuracy": metrics["test"]["mean_accuracy"],
                        "mean_macro_f1": metrics["test"]["mean_macro_f1"],
                        "mean_weighted_f1": metrics["test"]["mean_weighted_f1"],
                    }
                )
                for head_name, head_metrics in metrics["test"]["per_head"].items():
                    per_head_rows.append(
                        {
                            "split": split_name,
                            "model": model_name,
                            "sequence_length": sequence_length,
                            "head": head_name,
                            "accuracy": head_metrics["accuracy"],
                            "macro_f1": head_metrics["macro_f1"],
                            "weighted_f1": head_metrics["weighted_f1"],
                        }
                    )

    _write_summary_csv(
        args.results_dir / "summary.csv",
        summary_rows,
        ["split", "model", "sequence_length", "mean_accuracy", "mean_macro_f1", "mean_weighted_f1"],
    )
    _write_summary_csv(
        args.results_dir / "per_head_summary.csv",
        per_head_rows,
        ["split", "model", "sequence_length", "head", "accuracy", "macro_f1", "weighted_f1"],
    )
    (args.results_dir / "suite_manifest.json").write_text(
        json.dumps(
            {
                "input": str(args.input),
                "results_dir": str(args.results_dir),
                "splits": args.splits,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "class_weighted_loss": args.class_weighted_loss,
                "sequence_lengths": args.sequence_lengths,
                "runs": run_manifest,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "results_dir": str(args.results_dir),
                "summary_csv": str(args.results_dir / "summary.csv"),
                "per_head_summary_csv": str(args.results_dir / "per_head_summary.csv"),
                "run_count": len(run_manifest),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
