#!/usr/bin/env python3
"""Train the isolated pure-PyTorch hybrid GAT plus engineered-features probe."""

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
from torch.utils.data import DataLoader, WeightedRandomSampler

from sentinel_graph.modeling.dataset import compute_feature_scaler
from sentinel_graph.modeling.metrics import classification_report
from sentinel_graph.v5_4_custom_gat import FocalLoss, GRAPH_ACTIONS
from sentinel_graph.v5_4_hybrid_gat import (
    HybridGATGraphClassifier,
    HybridGraphDataset,
    build_joined_splits,
    collate_hybrid_graphs,
    filter_engineered_feature_keys,
    load_aligned_topology_rows,
    load_raw_graph_dataset,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_v5_4_hybrid_gat")
    parser.add_argument("--graph-input", type=Path, default=Path("data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt"))
    parser.add_argument("--rows-input", type=Path, default=Path("data/training_rows_real_v5_1_topology_aligned.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/v5_4_graph_native_probe/offline_hybrid_gat_training"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--engineered-hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fusion", choices=["concat", "gated"], default="concat")
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--save-learning-curve", action="store_true")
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
    counts = Counter(str(record["graph_record"]["topology_action_label"]) for record in train_records)
    label = counts.most_common(1)[0][0]
    return round(sum(1 for record in eval_records if str(record["graph_record"]["topology_action_label"]) == label) / len(eval_records), 3)


def _class_weights(train_records: list[dict[str, Any]]) -> list[float]:
    counts = Counter(str(record["graph_record"]["topology_action_label"]) for record in train_records)
    total = sum(counts.values())
    weights: list[float] = []
    for label in GRAPH_ACTIONS:
        count = counts.get(label, 0)
        weights.append(0.0 if count == 0 else total / float(len(GRAPH_ACTIONS) * count))
    return weights


def _build_train_loader(
    train_dataset: HybridGraphDataset,
    *,
    batch_size: int,
    seed: int,
    balanced_sampler: bool,
) -> tuple[DataLoader, dict[str, Any] | None]:
    if not balanced_sampler:
        generator = torch.Generator().manual_seed(seed)
        return (
            DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_hybrid_graphs, generator=generator),
            None,
        )

    label_counts = Counter(str(record["graph_record"]["topology_action_label"]) for record in train_dataset.records)
    sample_weights = [1.0 / label_counts[str(record["graph_record"]["topology_action_label"])] for record in train_dataset.records]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_dataset.records),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return (
        DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_hybrid_graphs),
        {"enabled": True, "label_counts": dict(sorted(label_counts.items()))},
    )


def _loss_function(args: argparse.Namespace, class_weights: list[float] | None):
    class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
    if args.focal_loss:
        return FocalLoss(gamma=args.focal_gamma, class_weights=class_weight_tensor)
    return torch.nn.CrossEntropyLoss(weight=class_weight_tensor)


def _evaluate_model(
    model: HybridGATGraphClassifier,
    dataloader: DataLoader,
    *,
    train_records: list[dict[str, Any]],
) -> dict[str, Any]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    graph_gate_values: list[float] = []
    engineered_gate_values: list[float] = []
    with torch.no_grad():
        for batch in dataloader:
            logits, diagnostics = model(
                batch.node_features,
                batch.edge_index,
                batch.edge_features,
                batch.batch_index,
                batch.engineered_features,
                return_diagnostics=True,
            )
            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            targets.extend(batch.labels.cpu().tolist())
            if diagnostics["graph_gate"] is not None:
                graph_gate_values.extend(diagnostics["graph_gate"].squeeze(-1).cpu().tolist())
                engineered_gate_values.extend(diagnostics["engineered_gate"].squeeze(-1).cpu().tolist())
    label_map = {label: index for index, label in enumerate(GRAPH_ACTIONS)}
    report = classification_report(predictions, targets, label_map=label_map)
    majority = _majority_baseline(train_records, list(dataloader.dataset.records))
    report["majority_baseline_accuracy"] = majority
    report["beats_majority_baseline"] = report["accuracy"] > majority
    report["delta_over_majority_accuracy"] = round(report["accuracy"] - majority, 3)
    counts = Counter(GRAPH_ACTIONS[index] for index in predictions)
    report["action_distribution"] = dict(sorted(counts.items()))
    per_class_metrics = {}
    confusion = report["confusion_counts"]
    for label in GRAPH_ACTIONS:
        tp = confusion.get(label, {}).get(label, 0)
        fp = sum(confusion.get(other, {}).get(label, 0) for other in GRAPH_ACTIONS if other != label)
        fn = sum(count for pred, count in confusion.get(label, {}).items() if pred != label)
        precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
        recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
        per_class_metrics[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": report["per_class_f1"].get(label, 0.0),
        }
    report["per_class_metrics"] = per_class_metrics
    report["fusion_diagnostics"] = {
        "average_graph_gate": round(sum(graph_gate_values) / max(1, len(graph_gate_values)), 4) if graph_gate_values else None,
        "average_engineered_gate": round(sum(engineered_gate_values) / max(1, len(engineered_gate_values)), 4) if engineered_gate_values else None,
    }
    return report


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    graph_payload = load_raw_graph_dataset(args.graph_input)
    rows = load_aligned_topology_rows(args.rows_input)
    join_audit, joined_splits = build_joined_splits(graph_payload, rows)
    feature_keys = filter_engineered_feature_keys([item["row"] for item in joined_splits["train"] + joined_splits["val"] + joined_splits["test"]])
    scaler_stats = compute_feature_scaler([item["row"] for item in joined_splits["train"]], feature_keys=feature_keys)

    train_dataset = HybridGraphDataset(joined_splits["train"], engineered_feature_keys=feature_keys, scaler_stats=scaler_stats)
    val_dataset = HybridGraphDataset(joined_splits["val"], engineered_feature_keys=feature_keys, scaler_stats=scaler_stats)
    test_dataset = HybridGraphDataset(joined_splits["test"], engineered_feature_keys=feature_keys, scaler_stats=scaler_stats)

    train_loader, sampler_config = _build_train_loader(
        train_dataset,
        batch_size=args.batch_size,
        seed=args.seed,
        balanced_sampler=args.balanced_sampler,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_hybrid_graphs)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_hybrid_graphs)

    node_dim = len(graph_payload["node_feature_names"])
    edge_dim = len(graph_payload["edge_feature_names"])
    model = HybridGATGraphClassifier(
        node_dim=node_dim,
        edge_dim=edge_dim,
        engineered_dim=len(feature_keys),
        hidden_dim=args.hidden_dim,
        engineered_hidden_dim=args.engineered_hidden_dim,
        num_heads=args.num_heads,
        num_actions=len(GRAPH_ACTIONS),
        dropout=args.dropout,
        fusion=args.fusion,
    )
    class_weights = _class_weights(joined_splits["train"]) if args.class_weighted_loss else None
    loss_fn = _loss_function(args, class_weights)
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_macro_f1 = float("-inf")
    epoch_summaries: list[dict[str, float]] = []
    best_epoch = 0
    no_improvement_epochs = 0

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            logits = model(
                batch.node_features,
                batch.edge_index,
                batch.edge_features,
                batch.batch_index,
                batch.engineered_features,
            )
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
        val_metrics = _evaluate_model(model, val_loader, train_records=joined_splits["train"])
        epoch_summaries.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(total_loss / max(1, batch_count), 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
            }
        )
        if float(val_metrics["macro_f1"]) > best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
            if (
                args.early_stopping_patience > 0
                and (epoch + 1) >= max(1, args.min_epochs)
                and no_improvement_epochs >= args.early_stopping_patience
            ):
                break

    model.load_state_dict(best_state)
    train_metrics = _evaluate_model(
        model,
        DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_hybrid_graphs),
        train_records=joined_splits["train"],
    )
    val_metrics = _evaluate_model(model, val_loader, train_records=joined_splits["train"])
    test_metrics = _evaluate_model(model, test_loader, train_records=joined_splits["train"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "feature_join_audit.json").write_text(json.dumps(join_audit, indent=2, sort_keys=True), encoding="utf-8")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "node_dim": node_dim,
            "edge_dim": edge_dim,
            "engineered_dim": len(feature_keys),
            "hidden_dim": args.hidden_dim,
            "num_heads": args.num_heads,
            "num_actions": len(GRAPH_ACTIONS),
            "dropout": args.dropout,
            "fusion": args.fusion,
            "engineered_feature_keys": feature_keys,
            "node_feature_names": graph_payload["node_feature_names"],
            "edge_feature_names": graph_payload["edge_feature_names"],
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "model_config.json").write_text(
        json.dumps(
            {
                "hidden_dim": args.hidden_dim,
                "engineered_hidden_dim": args.engineered_hidden_dim,
                "num_heads": args.num_heads,
                "dropout": args.dropout,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "class_weighted_loss": args.class_weighted_loss,
                "focal_loss": args.focal_loss,
                "focal_gamma": args.focal_gamma,
                "balanced_sampler": args.balanced_sampler,
                "fusion": args.fusion,
                "early_stopping_patience": args.early_stopping_patience,
                "min_epochs": args.min_epochs,
                "best_epoch": best_epoch,
                "class_weights": class_weights,
                "sampler_config": sampler_config,
                "engineered_feature_keys": feature_keys,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "train_test_split_metadata.json").write_text(
        json.dumps(
            {
                "train_graphs": len(joined_splits["train"]),
                "val_graphs": len(joined_splits["val"]),
                "test_graphs": len(joined_splits["test"]),
                "graph_dataset_version": graph_payload.get("version", "unknown"),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "fusion_diagnostics.json").write_text(
        json.dumps(
            {
                "train": train_metrics["fusion_diagnostics"],
                "validation": val_metrics["fusion_diagnostics"],
                "test": test_metrics["fusion_diagnostics"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if args.save_learning_curve:
        _write_csv(args.output_dir / "learning_curve.csv", epoch_summaries, list(epoch_summaries[0].keys()))

    action_rows = []
    for split_name, records, metrics in [
        ("train", joined_splits["train"], train_metrics),
        ("val", joined_splits["val"], val_metrics),
        ("test", joined_splits["test"], test_metrics),
    ]:
        true_counts = Counter(str(record["graph_record"]["topology_action_label"]) for record in records)
        for action in GRAPH_ACTIONS:
            action_rows.append({"split": split_name, "distribution_type": "true", "action": action, "count": int(true_counts.get(action, 0))})
            action_rows.append({"split": split_name, "distribution_type": "predicted", "action": action, "count": int(metrics["action_distribution"].get(action, 0))})
    _write_csv(args.output_dir / "action_distribution.csv", action_rows, list(action_rows[0].keys()))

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
            "model_name": f"hybrid_gat_{args.fusion}",
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "validation_weighted_f1": val_metrics["weighted_f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_weighted_f1": test_metrics["weighted_f1"],
            "majority_baseline_accuracy": test_metrics["majority_baseline_accuracy"],
            "delta_over_majority_accuracy": test_metrics["delta_over_majority_accuracy"],
            "mean_gnn_test_accuracy": 0.497,
            "mean_gnn_test_macro_f1": 0.355,
            "mean_gnn_test_weighted_f1": 0.468,
            "custom_gat_test_accuracy": 0.532,
            "custom_gat_test_macro_f1": 0.444,
            "custom_gat_test_weighted_f1": 0.539,
            "mlp_offline_accuracy": 0.636,
            "mlp_offline_macro_f1": 0.533,
            "mlp_offline_weighted_f1": 0.606,
        }
    ]
    _write_csv(args.output_dir / "offline_hybrid_gat_summary.csv", summary_rows, list(summary_rows[0].keys()))

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "num_heads": args.num_heads,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "class_weighted_loss": args.class_weighted_loss,
            "focal_loss": args.focal_loss,
            "focal_gamma": args.focal_gamma,
            "balanced_sampler": args.balanced_sampler,
            "seed": args.seed,
            "fusion": args.fusion,
            "engineered_hidden_dim": args.engineered_hidden_dim,
            "early_stopping_patience": args.early_stopping_patience,
            "min_epochs": args.min_epochs,
            "best_epoch": best_epoch,
            "class_weights": class_weights,
            "sampler_config": sampler_config,
            "engineered_feature_keys": feature_keys,
        },
        "join_audit": join_audit,
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "epoch_summaries": epoch_summaries,
        "validation_plateaued": (
            best_epoch < len(epoch_summaries)
            and no_improvement_epochs >= args.early_stopping_patience
            and args.early_stopping_patience > 0
        ),
        "comparison_reference": {
            "mean_gnn_test_accuracy": 0.497,
            "mean_gnn_test_macro_f1": 0.355,
            "mean_gnn_test_weighted_f1": 0.468,
            "custom_gat_test_accuracy": 0.532,
            "custom_gat_test_macro_f1": 0.444,
            "custom_gat_test_weighted_f1": 0.539,
            "v5_1_topology_mlp_offline_accuracy": 0.636,
            "v5_1_topology_mlp_offline_macro_f1": 0.533,
            "v5_1_topology_mlp_offline_weighted_f1": 0.606,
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
                "train_accuracy": metrics["train"]["accuracy"],
                "validation_accuracy": metrics["validation"]["accuracy"],
                "test_accuracy": metrics["test"]["accuracy"],
                "test_macro_f1": metrics["test"]["macro_f1"],
                "test_weighted_f1": metrics["test"]["weighted_f1"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
