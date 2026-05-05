#!/usr/bin/env python3
"""Run the V5.3 group-regularized topology MLP experiment."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.v5_topology_closed_loop import run_v5_topology_closed_loop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v5_3_group_regularized_mlp")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/v5_3_group_regularized_mlp"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--skip-offline", action="store_true")
    parser.add_argument("--skip-closed-loop", action="store_true")
    return parser


def _run_subprocess(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=str(REPO_ROOT))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _train_variant(
    *,
    args: argparse.Namespace,
    variant_name: str,
    output_dir: Path,
    feature_mask: str,
    group_dropout: bool,
    group_dropout_config: dict[str, float] | None = None,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_v5_topology_mlp.py"),
        "--input",
        str(args.input),
        "--split-manifest",
        str(args.split_manifest),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(args.seed),
        "--dropout",
        str(args.dropout),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--early-stopping-patience",
        str(args.early_stopping_patience),
        "--class-weighted-loss",
        "--feature-mask",
        feature_mask,
        "--variant-name",
        variant_name,
        "--output-dir",
        str(output_dir),
    ]
    if group_dropout:
        command.append("--group-dropout")
        if group_dropout_config is not None:
            command.extend(["--group-dropout-config", json.dumps(group_dropout_config, sort_keys=True)])
    _run_subprocess(command)
    return _load_json(output_dir / "metrics.json")


def run_offline(args: argparse.Namespace) -> list[dict[str, Any]]:
    offline_root = args.results_dir / "offline"
    offline_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    baseline_metrics_path = Path("results/v5_1_topology_offline/mlp/metrics.json")
    baseline_metrics = _load_json(baseline_metrics_path)
    baseline_feature_keys = json.loads(Path("results/v5_1_topology_offline/mlp/feature_keys.json").read_text(encoding="utf-8"))
    summary_rows.append(
        {
            "variant_name": "v5_1_learned_mlp_topology_controller",
            "source": str(baseline_metrics_path),
            "feature_mask": "full_v5_1_features",
            "feature_count": len(baseline_feature_keys),
            "group_dropout": False,
            "mean_accuracy": baseline_metrics["test"]["mean_accuracy"],
            "mean_macro_f1": baseline_metrics["test"]["mean_macro_f1"],
            "mean_weighted_f1": baseline_metrics["test"]["mean_weighted_f1"],
            "topology_action_macro_f1": baseline_metrics["test"]["per_head"]["topology_action"]["macro_f1"],
            "topology_action_majority_baseline_accuracy": baseline_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
            "topology_action_delta_over_majority_accuracy": round(
                baseline_metrics["test"]["per_head"]["topology_action"]["accuracy"]
                - baseline_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
                3,
            ),
            "action_distribution": json.dumps({}, sort_keys=True),
        }
    )

    ablation_output = offline_root / "ablation_informed_mlp"
    ablation_metrics = _train_variant(
        args=args,
        variant_name="v5_3_ablation_informed_mlp",
        output_dir=ablation_output,
        feature_mask="ablation_informed",
        group_dropout=False,
    )
    summary_rows.append(
        {
            "variant_name": "v5_3_ablation_informed_mlp",
            "source": str(ablation_output / "metrics.json"),
            "feature_mask": "ablation_informed",
            "feature_count": ablation_metrics["feature_mask"]["feature_count"],
            "group_dropout": False,
            "mean_accuracy": ablation_metrics["test"]["mean_accuracy"],
            "mean_macro_f1": ablation_metrics["test"]["mean_macro_f1"],
            "mean_weighted_f1": ablation_metrics["test"]["mean_weighted_f1"],
            "topology_action_macro_f1": ablation_metrics["test"]["per_head"]["topology_action"]["macro_f1"],
            "topology_action_majority_baseline_accuracy": ablation_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
            "topology_action_delta_over_majority_accuracy": round(
                ablation_metrics["test"]["per_head"]["topology_action"]["accuracy"]
                - ablation_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
                3,
            ),
            "action_distribution": json.dumps(
                ablation_metrics["test"]["prediction_distribution"]["topology_action"],
                sort_keys=True,
            ),
        }
    )

    group_dropout_output = offline_root / "group_dropout_mlp"
    group_dropout_config = {
        "edge_relation_features": 0.08,
        "failure_pressure_or_risk_features": 0.15,
        "non_graph_baseline_features": 0.25,
        "influence_weight_features": 0.3,
        "graph_connectivity_features": 0.4,
    }
    group_dropout_metrics = _train_variant(
        args=args,
        variant_name="v5_3_group_dropout_mlp",
        output_dir=group_dropout_output,
        feature_mask="full_v5_1_features",
        group_dropout=True,
        group_dropout_config=group_dropout_config,
    )
    summary_rows.append(
        {
            "variant_name": "v5_3_group_dropout_mlp",
            "source": str(group_dropout_output / "metrics.json"),
            "feature_mask": "full_v5_1_features",
            "feature_count": group_dropout_metrics["feature_mask"]["feature_count"],
            "group_dropout": True,
            "mean_accuracy": group_dropout_metrics["test"]["mean_accuracy"],
            "mean_macro_f1": group_dropout_metrics["test"]["mean_macro_f1"],
            "mean_weighted_f1": group_dropout_metrics["test"]["mean_weighted_f1"],
            "topology_action_macro_f1": group_dropout_metrics["test"]["per_head"]["topology_action"]["macro_f1"],
            "topology_action_majority_baseline_accuracy": group_dropout_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
            "topology_action_delta_over_majority_accuracy": round(
                group_dropout_metrics["test"]["per_head"]["topology_action"]["accuracy"]
                - group_dropout_metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"],
                3,
            ),
            "action_distribution": json.dumps(
                group_dropout_metrics["test"]["prediction_distribution"]["topology_action"],
                sort_keys=True,
            ),
        }
    )

    _write_csv(offline_root / "offline_summary.csv", summary_rows, list(summary_rows[0].keys()))
    return summary_rows


def run_closed_loop(args: argparse.Namespace) -> dict[str, Any]:
    closed_root = args.results_dir / "closed_loop"
    closed_root.mkdir(parents=True, exist_ok=True)
    return run_v5_topology_closed_loop(
        output_dir=closed_root,
        max_episodes_per_dataset=args.max_episodes_per_dataset,
        seed=args.seed,
        controller_order=[
            "no_controller",
            "static_equal_weights",
            "rule_oracle_topology_controller",
            "v5_1_learned_mlp_topology_controller",
            "v5_3_ablation_informed_mlp",
            "v5_3_group_dropout_mlp",
        ],
        custom_controller_model_paths={
            "v5_1_learned_mlp_topology_controller": Path("results/v5_1_topology_offline/mlp"),
            "v5_3_ablation_informed_mlp": args.results_dir / "offline" / "ablation_informed_mlp",
            "v5_3_group_dropout_mlp": args.results_dir / "offline" / "group_dropout_mlp",
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    offline_rows: list[dict[str, Any]] = []
    if not args.skip_offline:
        offline_rows = run_offline(args)
    if not args.skip_closed_loop:
        run_closed_loop(args)
    print(
        json.dumps(
            {
                "results_dir": str(args.results_dir),
                "offline_variants": [row["variant_name"] for row in offline_rows],
                "closed_loop_ran": not args.skip_closed_loop,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
