#!/usr/bin/env python3
"""Train a CPU-friendly Feature-MLP controller baseline using split manifests."""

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
    load_training_rows_from_manifest,
    summarize_target_class_distribution,
)
from sentinel_graph.modeling.metrics import evaluate_predictions, write_confusion_artifacts
from sentinel_graph.modeling.mlp_controller import FeatureMLPController
from sentinel_graph.modeling.vectorize import TARGET_KEYS, build_label_maps, infer_feature_keys


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_feature_mlp")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser

def evaluate_model(
    model: FeatureMLPController,
    dataloader: DataLoader,
    *,
    device: torch.device,
    label_maps: dict[str, dict[str, int]],
    majority_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    model.eval()
    target_values = {key: [] for key in TARGET_KEYS}
    prediction_values = {key: [] for key in TARGET_KEYS}
    trajectory_records: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"].to(device)
            logits = model(features)
            prediction_tensors = {
                key: torch.argmax(logits[key], dim=1).cpu().tolist()
                for key in TARGET_KEYS
            }
            for key in TARGET_KEYS:
                targets = batch["targets"][key].cpu().tolist()
                prediction_values[key].extend(prediction_tensors[key])
                target_values[key].extend(targets)
            batch_size = len(batch["group_id"])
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
                            key: str(
                                next(
                                    label
                                    for label, index in label_maps[key].items()
                                    if index == int(batch["targets"][key][batch_index].item())
                                )
                            )
                            for key in TARGET_KEYS
                        },
                        "predicted_labels": {
                            key: str(
                                next(
                                    label
                                    for label, index in label_maps[key].items()
                                    if index == int(prediction_tensors[key][batch_index])
                                )
                            )
                            for key in TARGET_KEYS
                        },
                    }
                )

    return evaluate_predictions(
        target_keys=TARGET_KEYS,
        label_maps=label_maps,
        prediction_values=prediction_values,
        target_values=target_values,
        majority_baselines=majority_baselines,
        trajectory_records=trajectory_records,
    )


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
    all_rows = train_rows + val_rows + test_rows
    feature_keys = infer_feature_keys(all_rows)
    label_maps = build_label_maps(all_rows, TARGET_KEYS)
    scaler_stats = compute_feature_scaler(train_rows, feature_keys=feature_keys)
    class_weights = compute_class_weights(train_rows, label_maps=label_maps) if args.class_weighted_loss else None

    train_dataset = FeatureRowDataset(
        train_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )
    val_dataset = FeatureRowDataset(
        val_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )
    test_dataset = FeatureRowDataset(
        test_rows,
        feature_keys=feature_keys,
        label_maps=label_maps,
        sequence_dim=False,
        scaler_stats=scaler_stats,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cpu")
    model = FeatureMLPController(
        input_dim=len(feature_keys),
        hidden_dims=list(args.hidden_dims),
        head_dims={key: len(label_maps[key]) for key in TARGET_KEYS},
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

    val_majority = {
        key: compute_majority_baseline_accuracy(train_rows, val_rows, target_key=key)
        for key in TARGET_KEYS
    }
    test_majority = {
        key: compute_majority_baseline_accuracy(train_rows, test_rows, target_key=key)
        for key in TARGET_KEYS
    }
    val_metrics = evaluate_model(model, val_loader, device=device, label_maps=label_maps, majority_baselines=val_majority)
    test_metrics = evaluate_model(model, test_loader, device=device, label_maps=label_maps, majority_baselines=test_majority)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_keys),
            "hidden_dims": list(args.hidden_dims),
            "head_dims": {key: len(label_maps[key]) for key in TARGET_KEYS},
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
    validation_confusions = write_confusion_artifacts(args.output_dir, split_name="validation", metrics=val_metrics)
    test_confusions = write_confusion_artifacts(args.output_dir, split_name="test", metrics=test_metrics)

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "hidden_dims": list(args.hidden_dims),
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "split_manifest": str(args.split_manifest),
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
        "manifest_summary": manifest["summary"],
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
        "confusion_artifacts": {
            "validation": validation_confusions,
            "test": test_confusions,
        },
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
        "mean_weighted_f1": metrics["test"]["mean_weighted_f1"],
        "per_head": metrics["test"]["per_head"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
