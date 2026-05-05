#!/usr/bin/env python3
"""Train pure-PyTorch offline delta-A models on the runtime-safe graph dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from sentinel_graph.runtime_safe_delta_model import (
    EDGE_DELTA_ACTIONS,
    NODE_DELTA_ACTIONS,
    RuntimeSafeEdgeDeltaGAT,
    RuntimeSafeGraphDataset,
    build_loss,
    build_train_loader,
    class_weights_from_records,
    collate_runtime_safe_graphs,
    evaluate_delta_model,
    leakage_check_records,
    load_runtime_safe_graph_records,
    set_seed,
    split_records_by_trajectory,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_runtime_safe_delta_a")
    parser.add_argument("--input", type=Path, default=Path("data/runtime_safe_graphs_topology.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_delta_a_training"))
    parser.add_argument("--task", choices=["edge", "node", "multitask"], default="multitask")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--lambda-edge", type=float, default=1.0)
    parser.add_argument("--lambda-node", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-learning-curve", action="store_true")
    return parser


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _dataloader(dataset: RuntimeSafeGraphDataset, batch_size: int) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_runtime_safe_graphs)


def _train_epoch(
    model: RuntimeSafeEdgeDeltaGAT,
    dataloader: torch.utils.data.DataLoader,
    *,
    task: str,
    edge_loss_fn: torch.nn.Module | None,
    node_loss_fn: torch.nn.Module | None,
    learning_rate: float,
    weight_decay: float,
    lambda_edge: float,
    lambda_node: float,
) -> float:
    model.train()
    total_loss = 0.0
    batches = 0
    for batch in dataloader:
        outputs = model(batch.node_features, batch.edge_index, batch.edge_features)
        loss = torch.tensor(0.0)
        if task in {"edge", "multitask"} and "edge_logits" in outputs and edge_loss_fn is not None:
            loss = loss + (lambda_edge * edge_loss_fn(outputs["edge_logits"], batch.edge_labels))
        if task in {"node", "multitask"} and "node_logits" in outputs and node_loss_fn is not None:
            loss = loss + (lambda_node * node_loss_fn(outputs["node_logits"], batch.node_labels))
        model.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.grad is not None:
                    update = parameter.grad
                    if weight_decay > 0.0:
                        update = update + (weight_decay * parameter)
                    parameter -= learning_rate * update
        total_loss += float(loss.item())
        batches += 1
    return round(total_loss / max(1, batches), 4)


def _save_confusion_matrix(path: Path, confusion_counts: dict[str, dict[str, int]], labels: list[str]) -> None:
    rows = []
    for target in labels:
        row = {"target_label": target}
        predicted = confusion_counts.get(target, {})
        for predicted_label in labels:
            row[predicted_label] = predicted.get(predicted_label, 0)
        rows.append(row)
    _write_csv(path, rows, ["target_label", *labels])


def train_runtime_safe_delta(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    records = load_runtime_safe_graph_records(args.input)
    leakage = leakage_check_records(records)
    splits, split_metadata = split_records_by_trajectory(records, seed=args.seed)

    train_dataset = RuntimeSafeGraphDataset(splits["train"])
    val_dataset = RuntimeSafeGraphDataset(splits["val"])
    test_dataset = RuntimeSafeGraphDataset(splits["test"])

    train_loader, sampler_config = build_train_loader(
        train_dataset,
        batch_size=args.batch_size,
        seed=args.seed,
        balanced_sampler=args.balanced_sampler,
        task=args.task,
    )
    val_loader = _dataloader(val_dataset, args.batch_size)
    test_loader = _dataloader(test_dataset, args.batch_size)
    train_eval_loader = _dataloader(train_dataset, args.batch_size)

    first = train_dataset.records[0]
    model = RuntimeSafeEdgeDeltaGAT(
        node_dim=len(first["node_feature_names"]),
        edge_dim=len(first["edge_feature_names"]),
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        task=args.task,
    )

    edge_weights = (
        class_weights_from_records(splits["train"], label_key="edge_delta_labels", label_space=EDGE_DELTA_ACTIONS)
        if args.class_weighted_loss and args.task in {"edge", "multitask"}
        else None
    )
    node_weights = (
        class_weights_from_records(splits["train"], label_key="node_delta_labels", label_space=NODE_DELTA_ACTIONS)
        if args.class_weighted_loss and args.task in {"node", "multitask"}
        else None
    )
    edge_loss_fn = build_loss(focal_loss=args.focal_loss, focal_gamma=args.focal_gamma, class_weights=edge_weights) if args.task in {"edge", "multitask"} else None
    node_loss_fn = build_loss(focal_loss=args.focal_loss, focal_gamma=args.focal_gamma, class_weights=node_weights) if args.task in {"node", "multitask"} else None

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_score = float("-inf")
    best_epoch = 0
    learning_curve: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        train_loss = _train_epoch(
            model,
            train_loader,
            task=args.task,
            edge_loss_fn=edge_loss_fn,
            node_loss_fn=node_loss_fn,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            lambda_edge=args.lambda_edge,
            lambda_node=args.lambda_node,
        )
        val_metrics = evaluate_delta_model(model, val_loader, train_records=splits["train"], task=args.task)
        val_score = 0.0
        if args.task == "edge":
            val_score = float(val_metrics["edge"]["macro_f1"])
        elif args.task == "node":
            val_score = float(val_metrics["node"]["macro_f1"])
        else:
            val_score = float(val_metrics["edge"]["macro_f1"] + val_metrics["node"]["macro_f1"]) / 2.0
        if val_score > best_val_score:
            best_val_score = val_score
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_score": round(val_score, 3),
        }
        if args.task in {"edge", "multitask"}:
            row["val_edge_accuracy"] = val_metrics["edge"]["accuracy"]
            row["val_edge_macro_f1"] = val_metrics["edge"]["macro_f1"]
        if args.task in {"node", "multitask"}:
            row["val_node_accuracy"] = val_metrics["node"]["accuracy"]
            row["val_node_macro_f1"] = val_metrics["node"]["macro_f1"]
        learning_curve.append(row)

    model.load_state_dict(best_state)
    train_metrics = evaluate_delta_model(model, train_eval_loader, train_records=splits["train"], task=args.task)
    val_metrics = evaluate_delta_model(model, val_loader, train_records=splits["train"], task=args.task)
    test_metrics = evaluate_delta_model(model, test_loader, train_records=splits["train"], task=args.task)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_config = {
        "task": args.task,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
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
        "lambda_edge": args.lambda_edge,
        "lambda_node": args.lambda_node,
        "seed": args.seed,
        "node_feature_names": first["node_feature_names"],
        "edge_feature_names": first["edge_feature_names"],
        "edge_class_weights": edge_weights,
        "node_class_weights": node_weights,
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(model_config, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "train_test_split_metadata.json").write_text(json.dumps(split_metadata, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "dataset_audit_used.json").write_text(json.dumps({"leakage_check": leakage}, indent=2, sort_keys=True), encoding="utf-8")

    summary_rows = []
    if args.task in {"edge", "multitask"}:
        edge_metrics = {
            "train": train_metrics["edge"],
            "val": val_metrics["edge"],
            "test": test_metrics["edge"],
        }
        (args.output_dir / "edge_delta_metrics.json").write_text(json.dumps(edge_metrics, indent=2, sort_keys=True), encoding="utf-8")
        _save_confusion_matrix(args.output_dir / "edge_confusion_matrix.csv", edge_metrics["test"]["confusion_counts"], EDGE_DELTA_ACTIONS)
        _write_csv(
            args.output_dir / "edge_action_distribution.csv",
            [{"action": key, "count": value} for key, value in edge_metrics["test"]["predicted_action_distribution"].items()],
            ["action", "count"],
        )
        summary_rows.append(
            {
                "task": "edge",
                "train_accuracy": edge_metrics["train"]["accuracy"],
                "train_macro_f1": edge_metrics["train"]["macro_f1"],
                "train_weighted_f1": edge_metrics["train"]["weighted_f1"],
                "val_accuracy": edge_metrics["val"]["accuracy"],
                "val_macro_f1": edge_metrics["val"]["macro_f1"],
                "val_weighted_f1": edge_metrics["val"]["weighted_f1"],
                "test_accuracy": edge_metrics["test"]["accuracy"],
                "test_macro_f1": edge_metrics["test"]["macro_f1"],
                "test_weighted_f1": edge_metrics["test"]["weighted_f1"],
                "majority_baseline_accuracy": edge_metrics["test"]["majority_baseline_accuracy"],
                "non_preserve_recall": edge_metrics["test"]["non_preserve_recall"],
            }
        )

    if args.task in {"node", "multitask"}:
        node_metrics = {
            "train": train_metrics["node"],
            "val": val_metrics["node"],
            "test": test_metrics["node"],
        }
        (args.output_dir / "node_delta_metrics.json").write_text(json.dumps(node_metrics, indent=2, sort_keys=True), encoding="utf-8")
        _save_confusion_matrix(args.output_dir / "node_confusion_matrix.csv", node_metrics["test"]["confusion_counts"], NODE_DELTA_ACTIONS)
        _write_csv(
            args.output_dir / "node_action_distribution.csv",
            [{"action": key, "count": value} for key, value in node_metrics["test"]["predicted_action_distribution"].items()],
            ["action", "count"],
        )
        summary_rows.append(
            {
                "task": "node",
                "train_accuracy": node_metrics["train"]["accuracy"],
                "train_macro_f1": node_metrics["train"]["macro_f1"],
                "train_weighted_f1": node_metrics["train"]["weighted_f1"],
                "val_accuracy": node_metrics["val"]["accuracy"],
                "val_macro_f1": node_metrics["val"]["macro_f1"],
                "val_weighted_f1": node_metrics["val"]["weighted_f1"],
                "test_accuracy": node_metrics["test"]["accuracy"],
                "test_macro_f1": node_metrics["test"]["macro_f1"],
                "test_weighted_f1": node_metrics["test"]["weighted_f1"],
                "majority_baseline_accuracy": node_metrics["test"]["majority_baseline_accuracy"],
                "non_preserve_recall": node_metrics["test"]["non_preserve_recall"],
            }
        )

    _write_csv(
        args.output_dir / "delta_training_summary.csv",
        summary_rows,
        [
            "task",
            "train_accuracy",
            "train_macro_f1",
            "train_weighted_f1",
            "val_accuracy",
            "val_macro_f1",
            "val_weighted_f1",
            "test_accuracy",
            "test_macro_f1",
            "test_weighted_f1",
            "majority_baseline_accuracy",
            "non_preserve_recall",
        ],
    )
    if args.save_learning_curve:
        fieldnames = sorted({key for row in learning_curve for key in row})
        _write_csv(args.output_dir / "learning_curve.csv", learning_curve, fieldnames)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model_config,
            "split_metadata": split_metadata,
        },
        args.output_dir / "model.pt",
    )
    return {
        "output_dir": str(args.output_dir),
        "best_epoch": best_epoch,
        "task": args.task,
        "summary_rows": summary_rows,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = train_runtime_safe_delta(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
