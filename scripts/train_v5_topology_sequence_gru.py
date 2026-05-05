#!/usr/bin/env python3
"""Train a V5 topology-focused sequence GRU controller."""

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

from sentinel_graph.modeling.dataset import compute_class_weights, compute_feature_scaler, summarize_target_class_distribution
from sentinel_graph.modeling.metrics import evaluate_predictions, write_confusion_artifacts
from sentinel_graph.modeling.sequence_dataset import (
    EpisodeSequenceDataset,
    collate_episode_sequences,
    load_episode_splits_from_manifest,
    summarize_sequence_lengths,
)
from sentinel_graph.modeling.sequence_gru_controller import SequenceGRUController
from sentinel_graph.modeling.vectorize import build_label_maps, infer_feature_keys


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
    parser = argparse.ArgumentParser(prog="train_v5_topology_sequence_gru")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/v5_1_topology_offline/sequence_gru"))
    return parser


def _majority_baselines(
    train_episodes: list[dict[str, Any]],
    eval_episodes: list[dict[str, Any]],
) -> dict[str, float]:
    baselines: dict[str, float] = {}
    flattened_train = [row for episode in train_episodes for row in episode["rows"]]
    flattened_eval = [row for episode in eval_episodes for row in episode["rows"]]
    for key in TOPOLOGY_TARGET_KEYS:
        counts: dict[str, int] = {}
        for row in flattened_train:
            label = str(row["target"][key])
            counts[label] = counts.get(label, 0) + 1
        majority_label = max(sorted(counts.items()), key=lambda item: item[1])[0]
        baselines[key] = round(
            sum(1 for row in flattened_eval if str(row["target"][key]) == majority_label) / max(1, len(flattened_eval)),
            3,
        )
    return baselines


def evaluate_model(
    model: SequenceGRUController,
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
            mask = batch["mask"]
            for batch_index, trajectory_id in enumerate(batch["trajectory_ids"]):
                rows = batch["rows"][batch_index]
                for step_index in range(int(batch["lengths"][batch_index])):
                    if mask[batch_index, step_index].item() <= 0.0:
                        continue
                    target_labels: dict[str, str] = {}
                    predicted_labels: dict[str, str] = {}
                    for key in TOPOLOGY_TARGET_KEYS:
                        prediction_index = int(torch.argmax(outputs[key][batch_index, step_index], dim=-1).item())
                        target_index = int(batch["targets"][key][batch_index, step_index].item())
                        prediction_values[key].append(prediction_index)
                        target_values[key].append(target_index)
                        target_labels[key] = next(label for label, index in label_maps[key].items() if index == target_index)
                        predicted_labels[key] = next(label for label, index in label_maps[key].items() if index == prediction_index)
                    trajectory_records.append(
                        {
                            "group_id": trajectory_id,
                            "order_key": (
                                int(rows[step_index].get("metadata", {}).get("turn", 0)),
                                int(rows[step_index].get("metadata", {}).get("checkpoint_priority", 999)),
                                str(rows[step_index].get("metadata", {}).get("checkpoint_reason", "")),
                                step_index,
                            ),
                            "target_labels": target_labels,
                            "predicted_labels": predicted_labels,
                        }
                    )
    return evaluate_predictions(
        target_keys=TOPOLOGY_TARGET_KEYS,
        label_maps=label_maps,
        prediction_values=prediction_values,
        target_values=target_values,
        majority_baselines=majority_baselines,
        trajectory_records=trajectory_records,
    )


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_episodes, val_episodes, test_episodes, manifest = load_episode_splits_from_manifest(args.input, args.split_manifest)
    flattened_rows = [row for episode in (train_episodes + val_episodes + test_episodes) for row in episode["rows"]]
    feature_keys = infer_feature_keys(flattened_rows)
    label_maps = build_label_maps(flattened_rows, TOPOLOGY_TARGET_KEYS)
    scaler_stats = compute_feature_scaler([row for episode in train_episodes for row in episode["rows"]], feature_keys=feature_keys)
    class_weights = compute_class_weights(
        [row for episode in train_episodes for row in episode["rows"]],
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
    ) if args.class_weighted_loss else None

    train_dataset = EpisodeSequenceDataset(
        train_episodes,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        scaler_stats=scaler_stats,
        max_sequence_length=args.history_length,
    )
    val_dataset = EpisodeSequenceDataset(
        val_episodes,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        scaler_stats=scaler_stats,
        max_sequence_length=args.history_length,
    )
    test_dataset = EpisodeSequenceDataset(
        test_episodes,
        feature_keys=feature_keys,
        label_maps=label_maps,
        target_keys=TOPOLOGY_TARGET_KEYS,
        scaler_stats=scaler_stats,
        max_sequence_length=args.history_length,
    )

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator, collate_fn=collate_episode_sequences)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_episode_sequences)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_episode_sequences)

    model = SequenceGRUController(
        input_dim=len(feature_keys),
        hidden_dim=args.hidden_dim,
        head_dims={key: len(label_maps[key]) for key in TOPOLOGY_TARGET_KEYS},
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    loss_fns = {
        key: nn.CrossEntropyLoss(
            reduction="none",
            weight=(torch.tensor(class_weights[key], dtype=torch.float32) if class_weights is not None else None),
        )
        for key in TOPOLOGY_TARGET_KEYS
    }

    epoch_summaries: list[dict[str, float]] = []
    for epoch_index in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            outputs = model(batch["features"])
            mask = batch["mask"]
            losses = []
            for key in TOPOLOGY_TARGET_KEYS:
                logits = outputs[key]
                targets = batch["targets"][key]
                per_step = loss_fns[key](logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                weighted = per_step * mask.reshape(-1)
                losses.append(weighted.sum() / mask.sum().clamp_min(1.0))
            loss = sum(losses) / len(losses)
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter -= args.learning_rate * parameter.grad
            total_loss += float(loss.item())
            batch_count += 1
        epoch_summaries.append({"epoch": epoch_index + 1, "train_loss": round(total_loss / max(1, batch_count), 4)})

    val_metrics = evaluate_model(model, val_loader, label_maps=label_maps, majority_baselines=_majority_baselines(train_episodes, val_episodes))
    test_metrics = evaluate_model(model, test_loader, label_maps=label_maps, majority_baselines=_majority_baselines(train_episodes, test_episodes))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_keys),
            "hidden_dim": args.hidden_dim,
            "head_dims": {key: len(label_maps[key]) for key in TOPOLOGY_TARGET_KEYS},
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "feature_keys.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / "label_maps.json").write_text(json.dumps(label_maps, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "scaler_stats.json").write_text(json.dumps(scaler_stats, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "class_weights.json").write_text(json.dumps(class_weights, indent=2, sort_keys=True), encoding="utf-8")
    write_confusion_artifacts(args.output_dir, split_name="validation", metrics=val_metrics)
    write_confusion_artifacts(args.output_dir, split_name="test", metrics=test_metrics)

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "class_weighted_loss": args.class_weighted_loss,
            "history_length": args.history_length,
        },
        "episodes": {
            "train": len(train_episodes),
            "val": len(val_episodes),
            "test": len(test_episodes),
        },
        "sequence_lengths": {
            "train": summarize_sequence_lengths(train_episodes),
            "val": summarize_sequence_lengths(val_episodes),
            "test": summarize_sequence_lengths(test_episodes),
        },
        "class_distribution": {
            "train": summarize_target_class_distribution([row for episode in train_episodes for row in episode["rows"]], target_keys=TOPOLOGY_TARGET_KEYS),
            "test": summarize_target_class_distribution([row for episode in test_episodes for row in episode["rows"]], target_keys=TOPOLOGY_TARGET_KEYS),
        },
        "epoch_summaries": epoch_summaries,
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
