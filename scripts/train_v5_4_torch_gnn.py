#!/usr/bin/env python3
"""Train the isolated pure-PyTorch V5.4 topology GNN offline probe."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader

from sentinel_graph.v5_4_torch_gnn import (
    GRAPH_ACTIONS,
    GRAPH_ACTION_LABEL_MAP,
    RawGraphDataset,
    TopologyTorchGNN,
    collate_raw_graphs,
    load_raw_graph_dataset,
)
from sentinel_graph.modeling.metrics import classification_report


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_v5_4_torch_gnn")
    parser.add_argument("--input", type=Path, default=Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/v5_4_graph_native_probe/offline_training"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _majority_baseline(train_records: list[dict[str, Any]], eval_records: list[dict[str, Any]]) -> float:
    if not train_records or not eval_records:
        return 0.0
    label = Counter(str(record["topology_action_label"]) for record in train_records).most_common(1)[0][0]
    return round(sum(1 for record in eval_records if str(record["topology_action_label"]) == label) / len(eval_records), 3)


def _evaluate_model(
    model: TopologyTorchGNN,
    dataloader: DataLoader,
    *,
    train_records: list[dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch.node_features, batch.edge_index, batch.edge_features, batch.batch_index)
            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            targets.extend(batch.labels.cpu().tolist())
    report = classification_report(predictions, targets, label_map=GRAPH_ACTION_LABEL_MAP)
    majority = _majority_baseline(train_records, list(dataloader.dataset.records))
    report["majority_baseline_accuracy"] = majority
    report["beats_majority_baseline"] = report["accuracy"] > majority
    report["delta_over_majority_accuracy"] = round(report["accuracy"] - majority, 3)
    counts = Counter(GRAPH_ACTIONS[index] for index in predictions)
    report["action_distribution"] = dict(sorted(counts.items()))
    per_class_metrics = {}
    reverse = {index: label for label, index in GRAPH_ACTION_LABEL_MAP.items()}
    confusion = report["confusion_counts"]
    for label in GRAPH_ACTIONS:
        tp = confusion.get(label, {}).get(label, 0)
        fp = sum(confusion.get(other, {}).get(label, 0) for other in GRAPH_ACTIONS if other != label)
        fn = sum(count for pred, count in confusion.get(label, {}).items() if pred != label)
        precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
        recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
        f1 = report["per_class_f1"].get(label, 0.0)
        per_class_metrics[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }
    report["per_class_metrics"] = per_class_metrics
    return report


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    payload = load_raw_graph_dataset(args.input)
    train_records = payload["train"]
    val_records = payload["val"]
    test_records = payload["test"]
    node_feature_names = payload["node_feature_names"]
    edge_feature_names = payload["edge_feature_names"]

    train_dataset = RawGraphDataset(train_records)
    val_dataset = RawGraphDataset(val_records)
    test_dataset = RawGraphDataset(test_records)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_raw_graphs, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_raw_graphs)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_raw_graphs)

    model = TopologyTorchGNN(
        node_dim=len(node_feature_names),
        edge_dim=len(edge_feature_names),
        hidden_dim=args.hidden_dim,
        num_actions=len(GRAPH_ACTIONS),
        dropout=args.dropout,
    )

    class_weights = None
    if args.class_weighted_loss:
        counts = Counter(str(record["topology_action_label"]) for record in train_records)
        total = sum(counts.values())
        class_weights = []
        for label in GRAPH_ACTIONS:
            count = counts.get(label, 0)
            class_weights.append(0.0 if count == 0 else total / float(len(GRAPH_ACTIONS) * count))
    loss_fn = nn.CrossEntropyLoss(weight=(torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None))
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_macro_f1 = float("-inf")
    epoch_summaries: list[dict[str, float]] = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            logits = model(batch.node_features, batch.edge_index, batch.edge_features, batch.batch_index)
            loss = loss_fn(logits, batch.labels)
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
        val_metrics = _evaluate_model(model, val_loader, train_records=train_records)
        epoch_summaries.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(total_loss / max(1, batch_count), 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        if float(val_metrics["macro_f1"]) > best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_metrics = _evaluate_model(model, val_loader, train_records=train_records)
    test_metrics = _evaluate_model(model, test_loader, train_records=train_records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "node_dim": len(node_feature_names),
            "edge_dim": len(edge_feature_names),
            "hidden_dim": args.hidden_dim,
            "num_actions": len(GRAPH_ACTIONS),
            "dropout": args.dropout,
            "node_feature_names": node_feature_names,
            "edge_feature_names": edge_feature_names,
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "class_weighted_loss": args.class_weighted_loss,
                "node_feature_names": node_feature_names,
                "edge_feature_names": edge_feature_names,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "train_test_split_metadata.json").write_text(
        json.dumps(
            {
                "train_graphs": len(train_records),
                "val_graphs": len(val_records),
                "test_graphs": len(test_records),
                "dataset_version": payload.get("version", "unknown"),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_csv(
        args.output_dir / "action_distribution.csv",
        [{"split": "test", "action": action, "count": count} for action, count in test_metrics["action_distribution"].items()],
        ["split", "action", "count"],
    )
    confusion_rows = []
    for target_label in GRAPH_ACTIONS:
        row = {"target_label": target_label}
        predicted = test_metrics["confusion_counts"].get(target_label, {})
        for predicted_label in GRAPH_ACTIONS:
            row[predicted_label] = predicted.get(predicted_label, 0)
        confusion_rows.append(row)
    _write_csv(args.output_dir / "confusion_matrix.csv", confusion_rows, list(confusion_rows[0].keys()))

    summary_rows = [
        {
            "model_name": "pure_torch_message_passing_gnn",
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "majority_baseline_accuracy": test_metrics["majority_baseline_accuracy"],
            "delta_over_majority_accuracy": test_metrics["delta_over_majority_accuracy"],
        }
    ]
    _write_csv(args.output_dir / "offline_graph_model_summary.csv", summary_rows, list(summary_rows[0].keys()))

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "class_weighted_loss": args.class_weighted_loss,
            "seed": args.seed,
        },
        "validation": val_metrics,
        "test": test_metrics,
        "epoch_summaries": epoch_summaries,
        "comparison_reference": {
            "v5_1_topology_mlp_offline_mean_accuracy": 0.636,
            "v5_1_topology_mlp_offline_mean_macro_f1": 0.533,
            "v5_1_topology_mlp_offline_mean_weighted_f1": 0.606,
        },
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
                "accuracy": metrics["test"]["accuracy"],
                "macro_f1": metrics["test"]["macro_f1"],
                "weighted_f1": metrics["test"]["weighted_f1"],
                "majority_baseline_accuracy": metrics["test"]["majority_baseline_accuracy"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
