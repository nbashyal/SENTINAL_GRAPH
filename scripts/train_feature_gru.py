#!/usr/bin/env python3
"""Train a CPU-friendly Feature-GRU controller baseline."""

from __future__ import annotations

import argparse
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
    load_training_row_dicts,
    load_training_rows_from_manifest,
    split_training_rows,
    summarize_target_class_distribution,
)
from sentinel_graph.modeling.gru_controller import FeatureGRUController
from sentinel_graph.modeling.vectorize import TARGET_KEYS, build_label_maps, infer_feature_keys


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_feature_gru")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--train-input", type=Path)
    parser.add_argument("--val-input", type=Path)
    parser.add_argument("--test-input", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser


def load_splits(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    if args.split_manifest:
        if args.input is None:
            raise ValueError("Provide --input when using --split-manifest")
        train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
        return train_rows, val_rows, test_rows, manifest
    if args.train_input or args.val_input or args.test_input:
        if not (args.train_input and args.val_input and args.test_input):
            raise ValueError("Provide all of --train-input, --val-input, and --test-input together")
        return (
            load_training_row_dicts(args.train_input),
            load_training_row_dicts(args.val_input),
            load_training_row_dicts(args.test_input),
            None,
        )
    if args.input is None:
        raise ValueError("Provide --input or explicit split inputs")
    rows = load_training_row_dicts(args.input)
    train_rows, val_rows, test_rows = split_training_rows(
        rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    return train_rows, val_rows, test_rows, None


def _macro_f1(predictions: list[int], targets: list[int], label_count: int) -> float:
    if not predictions or not targets:
        return 0.0
    f1_scores: list[float] = []
    for label_index in range(label_count):
        true_positive = sum(1 for pred, target in zip(predictions, targets) if pred == label_index and target == label_index)
        false_positive = sum(1 for pred, target in zip(predictions, targets) if pred == label_index and target != label_index)
        false_negative = sum(1 for pred, target in zip(predictions, targets) if pred != label_index and target == label_index)
        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        if precision + recall == 0.0:
            f1_scores.append(0.0)
        else:
            f1_scores.append(2.0 * precision * recall / (precision + recall))
    return sum(f1_scores) / len(f1_scores)


def evaluate_model(
    model: FeatureGRUController,
    dataloader: DataLoader,
    *,
    device: torch.device,
    label_maps: dict[str, dict[str, int]],
    majority_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    model.eval()
    target_values = {key: [] for key in TARGET_KEYS}
    prediction_values = {key: [] for key in TARGET_KEYS}

    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            logits = model(features)
            for key in TARGET_KEYS:
                predictions = torch.argmax(logits[key], dim=1).cpu().tolist()
                targets = batch["targets"][key].cpu().tolist()
                prediction_values[key].extend(predictions)
                target_values[key].extend(targets)

    per_head: dict[str, Any] = {}
    accuracies: list[float] = []
    macro_f1_scores: list[float] = []
    for key in TARGET_KEYS:
        targets = target_values[key]
        predictions = prediction_values[key]
        if not targets:
            accuracy = 0.0
            macro_f1 = 0.0
        else:
            accuracy = sum(int(pred == target) for pred, target in zip(predictions, targets)) / len(targets)
            macro_f1 = _macro_f1(predictions, targets, len(label_maps[key]))
        majority_accuracy = majority_baselines.get(key, 0.0) if majority_baselines is not None else 0.0
        reverse_labels = {index: label for label, index in label_maps[key].items()}
        confusion_counts: dict[str, dict[str, int]] = {}
        for target, prediction in zip(targets, predictions):
            target_label = reverse_labels[target]
            prediction_label = reverse_labels[prediction]
            confusion_counts.setdefault(target_label, {})
            confusion_counts[target_label][prediction_label] = confusion_counts[target_label].get(prediction_label, 0) + 1
        per_head[key] = {
            "accuracy": round(accuracy, 3),
            "macro_f1": round(macro_f1, 3),
            "majority_baseline_accuracy": round(majority_accuracy, 3),
            "beats_majority_baseline": accuracy > majority_accuracy,
            "confusion_counts": {
                target_label: dict(sorted(predicted.items()))
                for target_label, predicted in sorted(confusion_counts.items())
            },
        }
        accuracies.append(accuracy)
        macro_f1_scores.append(macro_f1)

    return {
        "per_head": per_head,
        "mean_accuracy": round(sum(accuracies) / len(accuracies), 3),
        "mean_macro_f1": round(sum(macro_f1_scores) / len(macro_f1_scores), 3),
    }


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_rows, val_rows, test_rows, manifest = load_splits(args)
    all_rows = train_rows + val_rows + test_rows
    feature_keys = infer_feature_keys(all_rows)
    label_maps = build_label_maps(all_rows, TARGET_KEYS)
    scaler_stats = compute_feature_scaler(train_rows, feature_keys=feature_keys)
    class_weights = compute_class_weights(train_rows, label_maps=label_maps) if args.class_weighted_loss else None

    train_dataset = FeatureRowDataset(
        train_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
    )
    val_dataset = FeatureRowDataset(
        val_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
    )
    test_dataset = FeatureRowDataset(
        test_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cpu")
    model = FeatureGRUController(
        input_dim=len(feature_keys),
        hidden_dim=args.hidden_dim,
        head_dims={key: len(label_maps[key]) for key in TARGET_KEYS},
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    loss_fns = {
        key: nn.CrossEntropyLoss(
            weight=(
                torch.tensor(class_weights[key], dtype=torch.float32, device=device)
                if class_weights is not None
                else None
            )
        )
        for key in TARGET_KEYS
    }

    epoch_summaries: list[dict[str, float]] = []
    for epoch_index in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            features = batch["features"].to(device)
            targets = {key: value.to(device) for key, value in batch["targets"].items()}
            model.zero_grad(set_to_none=True)
            logits = model(features)
            losses = [loss_fns[key](logits[key], targets[key]) for key in TARGET_KEYS]
            loss = sum(losses) / len(losses)
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter -= args.learning_rate * parameter.grad
            total_loss += float(loss.item())
            batch_count += 1
        epoch_summaries.append(
            {
                "epoch": epoch_index + 1,
                "train_loss": round(total_loss / max(1, batch_count), 4),
            }
        )

    majority_baselines = {
        key: compute_majority_baseline_accuracy(train_rows, test_rows, target_key=key)
        for key in TARGET_KEYS
    }
    val_metrics = evaluate_model(
        model,
        val_loader,
        device=device,
        label_maps=label_maps,
        majority_baselines={
            key: compute_majority_baseline_accuracy(train_rows, val_rows, target_key=key)
            for key in TARGET_KEYS
        },
    )
    test_metrics = evaluate_model(
        model,
        test_loader,
        device=device,
        label_maps=label_maps,
        majority_baselines=majority_baselines,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_keys),
            "hidden_dim": args.hidden_dim,
            "head_dims": {key: len(label_maps[key]) for key in TARGET_KEYS},
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        checkpoint_path,
    )
    (args.output_dir / "feature_keys.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / "label_maps.json").write_text(json.dumps(label_maps, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "scaler_stats.json").write_text(json.dumps(scaler_stats, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "class_weights.json").write_text(
        json.dumps(class_weights, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "split_manifest": str(args.split_manifest) if args.split_manifest else None,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "class_weighted_loss": args.class_weighted_loss,
        },
        "dataset_sizes": {
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows": len(test_rows),
            "train_episodes": count_unique_episodes(train_rows),
            "val_episodes": count_unique_episodes(val_rows),
            "test_episodes": count_unique_episodes(test_rows),
        },
        "manifest_summary": manifest["summary"] if manifest is not None else None,
        "feature_keys": feature_keys,
        "label_maps": label_maps,
        "scaler_stats": scaler_stats,
        "class_weights": class_weights,
        "class_distribution": {
            "train": summarize_target_class_distribution(train_rows),
            "test": summarize_target_class_distribution(test_rows),
        },
        "epochs": epoch_summaries,
        "validation": val_metrics,
        "test": test_metrics,
        "checkpoint_path": str(checkpoint_path),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    metrics = train_model(args)
    payload = {
        "checkpoint_path": metrics["checkpoint_path"],
        "dataset_sizes": metrics["dataset_sizes"],
        "mean_accuracy": metrics["test"]["mean_accuracy"],
        "mean_macro_f1": metrics["test"]["mean_macro_f1"],
        "per_head": metrics["test"]["per_head"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
