#!/usr/bin/env python3
"""Train a V5 topology-focused multi-head MLP controller."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import random
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from sentinel_graph.modeling.dataset import (
    FeatureRowDataset,
    compute_class_weights,
    compute_feature_scaler,
    compute_majority_baseline_accuracy,
    count_unique_episodes,
    load_training_rows_from_manifest,
    summarize_target_class_distribution,
)
from sentinel_graph.modeling.metrics import evaluate_predictions, write_confusion_artifacts
from sentinel_graph.modeling.mlp_controller import FeatureMLPController
from sentinel_graph.modeling.vectorize import build_label_maps, infer_feature_keys
from sentinel_graph.v5_feature_ablation import FEATURE_MASKS, describe_feature_mask, resolve_feature_mask
from sentinel_graph.v5_group_regularization import (
    apply_group_dropout_tensor,
    build_group_index_map,
    normalize_group_dropout_config,
)


TOPOLOGY_TARGET_KEYS = [
    "topology_action",
    "fragmentation_risk",
    "domination_risk",
    "harmful_influence_risk",
    "productive_agent_underweighted",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_v5_topology_mlp")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--feature-mask", choices=list(FEATURE_MASKS.keys()), default="full_v5_1_features")
    parser.add_argument("--group-dropout", action="store_true")
    parser.add_argument("--group-dropout-config", type=str, default=None)
    parser.add_argument("--variant-name", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/v5_1_topology_offline/mlp"))
    return parser


def _majority(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        key: round(compute_majority_baseline_accuracy(train_rows, eval_rows, target_key=key), 3)
        for key in TOPOLOGY_TARGET_KEYS
    }


def evaluate_model(
    model: FeatureMLPController,
    dataloader: DataLoader,
    *,
    label_maps: dict[str, dict[str, int]],
    majority_baselines: dict[str, float],
) -> dict[str, Any]:
    model.eval()
    prediction_values = {key: [] for key in TOPOLOGY_TARGET_KEYS}
    target_values = {key: [] for key in TOPOLOGY_TARGET_KEYS}
    trajectory_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(batch["features"])
            predicted_indices = {
                key: torch.argmax(outputs[key], dim=-1).cpu().tolist()
                for key in TOPOLOGY_TARGET_KEYS
            }
            batch_size = len(batch["group_id"])
            for key in TOPOLOGY_TARGET_KEYS:
                targets = batch["targets"][key].cpu().tolist()
                prediction_values[key].extend(predicted_indices[key])
                target_values[key].extend(targets)
            for batch_index in range(batch_size):
                trajectory_records.append(
                    {
                        "group_id": batch["group_id"][batch_index],
                        "order_key": (
                            int(batch["turn"][batch_index]),
                            int(batch["checkpoint_priority"][batch_index]),
                            str(batch["checkpoint_reason"][batch_index]),
                            batch_index,
                        ),
                        "target_labels": {
                            key: next(label for label, index in label_maps[key].items() if index == int(batch["targets"][key][batch_index].item()))
                            for key in TOPOLOGY_TARGET_KEYS
                        },
                        "predicted_labels": {
                            key: next(label for label, index in label_maps[key].items() if index == int(predicted_indices[key][batch_index]))
                            for key in TOPOLOGY_TARGET_KEYS
                        },
                    }
                )
    return evaluate_predictions(
        target_keys=TOPOLOGY_TARGET_KEYS,
        label_maps=label_maps,
        prediction_values=prediction_values,
        target_values=target_values,
        majority_baselines=majority_baselines,
        trajectory_records=trajectory_records,
    ) | {
        "prediction_distribution": {
            key: _decode_prediction_distribution(prediction_values[key], label_maps[key])
            for key in TOPOLOGY_TARGET_KEYS
        }
    }


def _decode_prediction_distribution(values: list[int], label_map: dict[str, dict[str, int]] | dict[str, int]) -> dict[str, int]:
    reverse = {index: label for label, index in label_map.items()}
    counts: dict[str, int] = {}
    for value in values:
        label = reverse[int(value)]
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
    all_feature_keys = infer_feature_keys(train_rows + val_rows + test_rows)
    feature_keys = resolve_feature_mask(all_feature_keys, args.feature_mask)
    if not feature_keys:
        raise ValueError(f"Feature mask '{args.feature_mask}' selected zero features")
    mask_description = describe_feature_mask(all_feature_keys, args.feature_mask)
    variant_name = args.variant_name or ("group_dropout_mlp" if args.group_dropout else args.feature_mask)
    group_dropout_config = normalize_group_dropout_config(args.group_dropout_config) if args.group_dropout else None
    group_index_map = build_group_index_map(feature_keys)
    label_maps = build_label_maps(train_rows + val_rows + test_rows, TOPOLOGY_TARGET_KEYS)
    scaler_stats = compute_feature_scaler(train_rows, feature_keys=feature_keys)
    class_weights = compute_class_weights(train_rows, label_maps=label_maps, target_keys=TOPOLOGY_TARGET_KEYS) if args.class_weighted_loss else None

    train_dataset = FeatureRowDataset(
        train_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )
    val_dataset = FeatureRowDataset(
        val_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )
    test_dataset = FeatureRowDataset(
        test_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = FeatureMLPController(
        input_dim=len(feature_keys),
        hidden_dims=list(args.hidden_dims),
        head_dims={key: len(label_maps[key]) for key in TOPOLOGY_TARGET_KEYS},
        dropout=args.dropout,
    )
    loss_fns = {
        key: nn.CrossEntropyLoss(
            weight=(torch.tensor(class_weights[key], dtype=torch.float32) if class_weights is not None else None)
        )
        for key in TOPOLOGY_TARGET_KEYS
    }

    epoch_summaries: list[dict[str, float]] = []
    best_state_dict = deepcopy(model.state_dict())
    best_val_macro_f1 = float("-inf")
    best_epoch = 0
    no_improvement_epochs = 0
    for epoch_index in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            features = batch["features"]
            if args.group_dropout and group_dropout_config is not None:
                features = apply_group_dropout_tensor(
                    features,
                    group_index_map=group_index_map,
                    group_dropout_config=group_dropout_config,
                )
            outputs = model(features)
            losses = [loss_fns[key](outputs[key], batch["targets"][key]) for key in TOPOLOGY_TARGET_KEYS]
            loss = sum(losses) / len(losses)
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        update = parameter.grad
                        if args.weight_decay > 0.0:
                            update = update + (args.weight_decay * parameter)
                        parameter -= args.learning_rate * update
            total_loss += float(loss.item())
            batch_count += 1
        epoch_summary = {"epoch": epoch_index + 1, "train_loss": round(total_loss / max(1, batch_count), 4)}
        val_metrics = evaluate_model(model, val_loader, label_maps=label_maps, majority_baselines=_majority(train_rows, val_rows))
        epoch_summary["val_mean_accuracy"] = val_metrics["mean_accuracy"]
        epoch_summary["val_mean_macro_f1"] = val_metrics["mean_macro_f1"]
        epoch_summaries.append(epoch_summary)
        val_score = float(val_metrics["mean_macro_f1"])
        if val_score > best_val_macro_f1:
            best_val_macro_f1 = val_score
            best_epoch = epoch_index + 1
            best_state_dict = deepcopy(model.state_dict())
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
            if args.early_stopping_patience > 0 and no_improvement_epochs >= args.early_stopping_patience:
                break

    model.load_state_dict(best_state_dict)
    val_metrics = evaluate_model(model, val_loader, label_maps=label_maps, majority_baselines=_majority(train_rows, val_rows))
    test_metrics = evaluate_model(model, test_loader, label_maps=label_maps, majority_baselines=_majority(train_rows, test_rows))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_keys),
            "hidden_dims": list(args.hidden_dims),
            "head_dims": {key: len(label_maps[key]) for key in TOPOLOGY_TARGET_KEYS},
            "dropout": args.dropout,
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "feature_keys.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / f"selected_features_{args.feature_mask}.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / f"selected_features_{variant_name}.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / "label_maps.json").write_text(json.dumps(label_maps, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "scaler_stats.json").write_text(json.dumps(scaler_stats, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "class_weights.json").write_text(json.dumps(class_weights, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "group_dropout_config.json").write_text(json.dumps(group_dropout_config, indent=2, sort_keys=True), encoding="utf-8")
    write_confusion_artifacts(args.output_dir, split_name="validation", metrics=val_metrics)
    write_confusion_artifacts(args.output_dir, split_name="test", metrics=test_metrics)

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "hidden_dims": list(args.hidden_dims),
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "early_stopping_patience": args.early_stopping_patience,
            "class_weighted_loss": args.class_weighted_loss,
            "feature_mask": args.feature_mask,
            "group_dropout": args.group_dropout,
            "group_dropout_config": group_dropout_config,
            "variant_name": variant_name,
        },
        "feature_mask": mask_description,
        "rows": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "episodes": {
            "train": count_unique_episodes(train_rows),
            "val": count_unique_episodes(val_rows),
            "test": count_unique_episodes(test_rows),
        },
        "class_distribution": {
            "train": summarize_target_class_distribution(train_rows, target_keys=TOPOLOGY_TARGET_KEYS),
            "test": summarize_target_class_distribution(test_rows, target_keys=TOPOLOGY_TARGET_KEYS),
        },
        "epoch_summaries": epoch_summaries,
        "best_epoch": best_epoch,
        "validation": val_metrics,
        "test": test_metrics,
        "manifest": manifest,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics = train_model(args)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "variant_name": metrics["config"]["variant_name"],
                "feature_mask": args.feature_mask,
                "mean_accuracy": metrics["test"]["mean_accuracy"],
                "mean_macro_f1": metrics["test"]["mean_macro_f1"],
                "topology_action_macro_f1": metrics["test"]["per_head"]["topology_action"]["macro_f1"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
