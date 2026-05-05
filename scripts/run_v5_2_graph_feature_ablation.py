#!/usr/bin/env python3
"""Run the V5.2 graph-feature ablation pass."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
from copy import deepcopy
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from sentinel_graph.modeling.dataset import FeatureRowDataset, load_training_rows_from_manifest
from sentinel_graph.modeling.metrics import evaluate_predictions
from sentinel_graph.modeling.mlp_controller import FeatureMLPController
from sentinel_graph.v5_feature_ablation import FEATURE_GROUPS, FEATURE_MASKS, categorize_feature_names
from sentinel_graph.v5_topology_closed_loop import run_v5_topology_closed_loop


TOPOLOGY_TARGET_KEYS = [
    "topology_action",
    "fragmentation_risk",
    "domination_risk",
    "harmful_influence_risk",
    "productive_agent_underweighted",
]

OFFLINE_MASKS = [
    "full_v5_1_features",
    "graph_topology_only",
    "influence_weights_only",
    "edge_relation_only",
    "non_graph_baseline_only",
    "full_without_influence_weights",
    "full_without_connectivity",
    "full_without_edge_relations",
    "full_without_failure_pressure_or_risk",
]

CLOSED_LOOP_MASKS = [
    "full_v5_1_features",
    "graph_topology_only",
    "influence_weights_only",
    "non_graph_baseline_only",
    "full_without_influence_weights",
    "full_without_connectivity",
    "full_without_edge_relations",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_v5_2_graph_feature_ablation")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/v5_2_graph_feature_ablation"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episodes-per-dataset", type=int, default=25)
    parser.add_argument("--skip-offline", action="store_true")
    parser.add_argument("--skip-closed-loop", action="store_true")
    parser.add_argument("--skip-feature-importance", action="store_true")
    return parser


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_subprocess(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=str(REPO_ROOT))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _mask_dir_name(mask_name: str) -> str:
    return mask_name


def run_offline_ablation(args: argparse.Namespace) -> list[dict[str, Any]]:
    offline_root = args.results_dir / "offline"
    offline_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
    all_feature_names = sorted(train_rows[0]["input"].keys())

    for mask_name in OFFLINE_MASKS:
        mask_dir = offline_root / _mask_dir_name(mask_name)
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
            "--class-weighted-loss",
            "--feature-mask",
            mask_name,
            "--output-dir",
            str(mask_dir),
        ]
        try:
            _run_subprocess(command)
        except subprocess.CalledProcessError:
            skipped.append({"mask_name": mask_name, "reason": "training_failed"})
            continue
        metrics = _load_json(mask_dir / "metrics.json")
        selected_features = json.loads((mask_dir / f"selected_features_{mask_name}.json").read_text(encoding="utf-8"))
        prediction_distribution = metrics["test"].get("prediction_distribution", {}).get("topology_action", {})
        majority = metrics["test"]["per_head"]["topology_action"]["majority_baseline_accuracy"]
        topology_macro = metrics["test"]["per_head"]["topology_action"]["macro_f1"]
        summary_rows.append(
            {
                "mask_name": mask_name,
                "feature_count": len(selected_features),
                "mean_accuracy": metrics["test"]["mean_accuracy"],
                "mean_macro_f1": metrics["test"]["mean_macro_f1"],
                "mean_weighted_f1": metrics["test"]["mean_weighted_f1"],
                "topology_action_macro_f1": topology_macro,
                "topology_action_majority_baseline_accuracy": majority,
                "topology_action_delta_over_majority_accuracy": round(
                    metrics["test"]["per_head"]["topology_action"]["accuracy"] - majority,
                    3,
                ),
                "topology_action_prediction_distribution": json.dumps(prediction_distribution, sort_keys=True),
                "selected_feature_file": str(mask_dir / f"selected_features_{mask_name}.json"),
                "metrics_file": str(mask_dir / "metrics.json"),
                "split_manifest": str(args.split_manifest),
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "test_rows": len(test_rows),
                "train_episodes": metrics["episodes"]["train"],
                "val_episodes": metrics["episodes"]["val"],
                "test_episodes": metrics["episodes"]["test"],
            }
        )

    if summary_rows:
        _write_csv(offline_root / "offline_ablation_summary.csv", summary_rows, list(summary_rows[0].keys()))
    if skipped:
        (offline_root / "skipped_masks.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    (offline_root / "feature_group_audit.json").write_text(
        json.dumps(
            {
                "all_feature_names": all_feature_names,
                "grouped_features": categorize_feature_names(all_feature_names),
                "feature_masks": list(FEATURE_MASKS.keys()),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return summary_rows


def run_closed_loop_ablation(args: argparse.Namespace, offline_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    closed_root = args.results_dir / "closed_loop"
    closed_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    by_failure_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []

    valid_masks = {row["mask_name"] for row in offline_rows}
    for mask_name in CLOSED_LOOP_MASKS:
        if mask_name not in valid_masks:
            continue
        model_dir = args.results_dir / "offline" / _mask_dir_name(mask_name)
        output_dir = closed_root / _mask_dir_name(mask_name)
        controller_name = f"{mask_name}_mlp_controller"
        summary = run_v5_topology_closed_loop(
            output_dir=output_dir,
            max_episodes_per_dataset=args.max_episodes_per_dataset,
            seed=args.seed,
            controller_order=[
                "no_controller",
                "static_equal_weights",
                "rule_oracle_topology_controller",
                controller_name,
            ],
            custom_controller_model_paths={controller_name: model_dir},
        )
        aggregate_metrics = summary["aggregate_metrics"][controller_name]
        summary_rows.append({"mask_name": mask_name, "controller_name": controller_name, **aggregate_metrics})

        per_failure_path = output_dir / "by_failure_mode_metrics.csv"
        with per_failure_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["controller_name"] == controller_name:
                    by_failure_rows.append({"mask_name": mask_name, **row})

        action_path = output_dir / "action_distribution.csv"
        with action_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["controller_name"] == controller_name:
                    action_rows.append({"mask_name": mask_name, **row})

    if summary_rows:
        _write_csv(closed_root / "closed_loop_ablation_summary.csv", summary_rows, list(summary_rows[0].keys()))
    if by_failure_rows:
        _write_csv(closed_root / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    if action_rows:
        _write_csv(closed_root / "action_distribution.csv", action_rows, list(action_rows[0].keys()))
    return summary_rows


def _load_mlp_model(model_dir: Path) -> tuple[FeatureMLPController, list[str], dict[str, dict[str, int]], dict[str, Any]]:
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu")
    feature_keys = json.loads((model_dir / "feature_keys.json").read_text(encoding="utf-8"))
    label_maps = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))
    scaler_stats = json.loads((model_dir / "scaler_stats.json").read_text(encoding="utf-8"))
    model = FeatureMLPController(
        input_dim=checkpoint["input_dim"],
        hidden_dims=list(checkpoint["hidden_dims"]),
        head_dims=dict(checkpoint["head_dims"]),
        dropout=float(checkpoint.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, feature_keys, label_maps, scaler_stats


def _evaluate_mlp(
    model: FeatureMLPController,
    rows: list[dict[str, Any]],
    *,
    feature_keys: list[str],
    label_maps: dict[str, dict[str, int]],
    scaler_stats: dict[str, Any],
) -> dict[str, Any]:
    dataset = FeatureRowDataset(
        rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    prediction_values = {key: [] for key in TOPOLOGY_TARGET_KEYS}
    target_values = {key: [] for key in TOPOLOGY_TARGET_KEYS}
    with torch.no_grad():
        for batch in loader:
            outputs = model(batch["features"])
            for key in TOPOLOGY_TARGET_KEYS:
                prediction_values[key].extend(torch.argmax(outputs[key], dim=-1).cpu().tolist())
                target_values[key].extend(batch["targets"][key].cpu().tolist())
    return evaluate_predictions(
        target_keys=TOPOLOGY_TARGET_KEYS,
        label_maps=label_maps,
        prediction_values=prediction_values,
        target_values=target_values,
    )


def _permute_features(rows: list[dict[str, Any]], feature_names: list[str], *, seed: int) -> list[dict[str, Any]]:
    shuffled_rows = deepcopy(rows)
    rng = random.Random(seed)
    for feature_name in feature_names:
        values = [row["input"][feature_name] for row in shuffled_rows]
        rng.shuffle(values)
        for row, value in zip(shuffled_rows, values):
            row["input"][feature_name] = value
    return shuffled_rows


def compute_feature_importance(args: argparse.Namespace) -> list[dict[str, Any]]:
    full_model_dir = args.results_dir / "offline" / "full_v5_1_features"
    if not full_model_dir.exists():
        return []
    _, val_rows, _, _ = load_training_rows_from_manifest(args.input, args.split_manifest)
    model, feature_keys, label_maps, scaler_stats = _load_mlp_model(full_model_dir)
    baseline = _evaluate_mlp(
        model,
        val_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
    )
    baseline_mean_macro = baseline["mean_macro_f1"]
    baseline_topology_macro = baseline["per_head"]["topology_action"]["macro_f1"]
    importance_rows: list[dict[str, Any]] = []

    for feature_name in feature_keys:
        permuted = _permute_features(val_rows, [feature_name], seed=17)
        metrics = _evaluate_mlp(
            model,
            permuted,
            feature_keys=feature_keys,
            label_maps=label_maps,
            scaler_stats=scaler_stats,
        )
        importance_rows.append(
            {
                "kind": "feature",
                "name": feature_name,
                "baseline_mean_macro_f1": baseline_mean_macro,
                "permuted_mean_macro_f1": metrics["mean_macro_f1"],
                "delta_mean_macro_f1": round(baseline_mean_macro - metrics["mean_macro_f1"], 3),
                "baseline_topology_action_macro_f1": baseline_topology_macro,
                "permuted_topology_action_macro_f1": metrics["per_head"]["topology_action"]["macro_f1"],
                "delta_topology_action_macro_f1": round(
                    baseline_topology_macro - metrics["per_head"]["topology_action"]["macro_f1"],
                    3,
                ),
            }
        )

    categorized = categorize_feature_names(feature_keys)
    for group_name, group_features in categorized.items():
        if group_name == "uncategorized" or not group_features:
            continue
        permuted = _permute_features(val_rows, group_features, seed=29)
        metrics = _evaluate_mlp(
            model,
            permuted,
            feature_keys=feature_keys,
            label_maps=label_maps,
            scaler_stats=scaler_stats,
        )
        importance_rows.append(
            {
                "kind": "feature_group",
                "name": group_name,
                "baseline_mean_macro_f1": baseline_mean_macro,
                "permuted_mean_macro_f1": metrics["mean_macro_f1"],
                "delta_mean_macro_f1": round(baseline_mean_macro - metrics["mean_macro_f1"], 3),
                "baseline_topology_action_macro_f1": baseline_topology_macro,
                "permuted_topology_action_macro_f1": metrics["per_head"]["topology_action"]["macro_f1"],
                "delta_topology_action_macro_f1": round(
                    baseline_topology_macro - metrics["per_head"]["topology_action"]["macro_f1"],
                    3,
                ),
            }
        )

    importance_rows.sort(key=lambda row: (row["kind"], -float(row["delta_mean_macro_f1"]), row["name"]))
    if importance_rows:
        _write_csv(args.results_dir / "feature_importance.csv", importance_rows, list(importance_rows[0].keys()))
    return importance_rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    offline_rows: list[dict[str, Any]] = []
    if not args.skip_offline:
        offline_rows = run_offline_ablation(args)
    elif (args.results_dir / "offline" / "offline_ablation_summary.csv").exists():
        with (args.results_dir / "offline" / "offline_ablation_summary.csv").open("r", encoding="utf-8", newline="") as handle:
            offline_rows = list(csv.DictReader(handle))

    closed_loop_rows: list[dict[str, Any]] = []
    if not args.skip_closed_loop:
        closed_loop_rows = run_closed_loop_ablation(args, offline_rows)
    if not args.skip_feature_importance:
        compute_feature_importance(args)

    print(
        json.dumps(
            {
                "offline_masks_completed": len(offline_rows),
                "closed_loop_masks_completed": len(closed_loop_rows),
                "results_dir": str(args.results_dir),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
