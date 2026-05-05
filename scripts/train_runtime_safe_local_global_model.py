#!/usr/bin/env python3
"""Train isolated offline runtime-safe local-global graph-control model."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.runtime_safe_local_global_model import (  # noqa: E402
    EDGE_LABEL_MAP,
    FEATURE_MODE_RULES,
    GRAPH_LABEL_MAP,
    NODE_LABEL_MAP,
    FocalLoss,
    RuntimeSafeLocalGlobalGAT,
    SimpleAdamW,
    apply_feature_mode,
    attach_signatures,
    build_label_audit,
    build_signature_audit,
    combined_validation_score,
    compute_losses,
    evaluate_model,
    leakage_check_records,
    load_local_global_records,
    make_dataloader,
    set_seed,
    split_records_by_signature,
    split_records_by_trajectory,
    _compute_class_weights,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_runtime_safe_local_global_model")
    parser.add_argument("--input", type=Path, default=Path("data/runtime_safe_graphs_local_global_control.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime_safe_local_global_control_training"))
    parser.add_argument("--task", choices=["edge", "node", "edge_node", "local_global"], default="local_global")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--lambda-edge", type=float, default=1.0)
    parser.add_argument("--lambda-node", type=float, default=0.25)
    parser.add_argument("--lambda-graph", type=float, default=0.5)
    parser.add_argument("--lambda-success", type=float, default=0.25)
    parser.add_argument("--lambda-liveness", type=float, default=0.25)
    parser.add_argument("--lambda-utility", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-learning-curve", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--min-epochs", type=int, default=10)
    parser.add_argument("--split-mode", choices=["trajectory", "signature_disjoint"], default="trajectory")
    parser.add_argument("--feature-mode", choices=sorted(FEATURE_MODE_RULES.keys()), default="full_runtime_safe_features")
    return parser


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_confusion(path: Path, report: dict[str, Any]) -> None:
    rows = []
    labels = sorted({*report.get("per_class", {}).keys(), *report.get("confusion_counts", {}).keys()})
    for truth in labels:
        predicted = report.get("confusion_counts", {}).get(truth, {})
        row = {"truth": truth}
        for label in labels:
            row[label] = predicted.get(label, 0)
        rows.append(row)
    _write_csv(path, rows)


def _make_loss_fn(*, focal_loss: bool, focal_gamma: float, class_weights: torch.Tensor | None) -> torch.nn.Module:
    if focal_loss:
        return FocalLoss(gamma=focal_gamma, class_weights=class_weights)
    return torch.nn.CrossEntropyLoss(weight=class_weights)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_records = load_local_global_records(args.input)
    signature_audit = build_signature_audit(raw_records, old_split_seed=args.seed)
    records_with_signatures = attach_signatures(raw_records)
    records, feature_mode_metadata = apply_feature_mode(records_with_signatures, feature_mode=args.feature_mode)
    leakage = leakage_check_records(records)
    dataset_label_audit = build_label_audit(records)
    if args.split_mode == "signature_disjoint":
        splits, split_metadata = split_records_by_signature(records, seed=args.seed)
    else:
        splits, split_metadata = split_records_by_trajectory(records, seed=args.seed)
    split_label_audits = {split_name: build_label_audit(split_records) for split_name, split_records in splits.items()}
    (output_dir / "dataset_label_audit.json").write_text(
        json.dumps(
            {
                "leakage_check": leakage,
                "label_audit": dataset_label_audit,
                "split_label_audits": split_label_audits,
                "feature_mode_metadata": feature_mode_metadata,
                "signature_audit": signature_audit,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (output_dir / "train_test_split_metadata.json").write_text(
        json.dumps(
            {
                **split_metadata,
                "split_mode": args.split_mode,
                "feature_mode": args.feature_mode,
                "label_distributions": {
                    split_name: {
                        "edge": audit["edge_label_distribution"],
                        "node": audit["node_label_distribution"],
                        "graph": audit["graph_action_distribution"],
                    }
                    for split_name, audit in split_label_audits.items()
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if not leakage["passed"]:
        raise SystemExit("Leakage check failed for local-global dataset")

    train_records = splits["train"]
    val_records = splits["val"]
    test_records = splits["test"]

    edge_counts = Counter(dataset_label_audit["edge_label_distribution"])
    node_counts = Counter(dataset_label_audit["node_label_distribution"])
    graph_counts = Counter(dataset_label_audit["graph_action_distribution"])
    edge_weights = _compute_class_weights(edge_counts, EDGE_LABEL_MAP) if args.class_weighted_loss else None
    node_weights = _compute_class_weights(node_counts, NODE_LABEL_MAP) if args.class_weighted_loss else None
    graph_weights = _compute_class_weights(graph_counts, GRAPH_LABEL_MAP) if args.class_weighted_loss else None

    train_loader = make_dataloader(train_records, batch_size=args.batch_size, shuffle=True)
    val_loader = make_dataloader(val_records, batch_size=args.batch_size, shuffle=False)
    test_loader = make_dataloader(test_records, batch_size=args.batch_size, shuffle=False)

    model = RuntimeSafeLocalGlobalGAT(
        node_dim=len(records[0]["node_feature_names"]),
        edge_dim=len(records[0]["edge_feature_names"]),
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
    )
    device = torch.device("cpu")
    model.to(device)
    optimizer = SimpleAdamW(model.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    edge_loss_fn = _make_loss_fn(focal_loss=args.focal_loss, focal_gamma=args.focal_gamma, class_weights=edge_weights)
    node_loss_fn = _make_loss_fn(focal_loss=args.focal_loss, focal_gamma=args.focal_gamma, class_weights=node_weights)
    graph_loss_fn = _make_loss_fn(focal_loss=args.focal_loss, focal_gamma=args.focal_gamma, class_weights=graph_weights)
    success_loss_fn = torch.nn.CrossEntropyLoss()
    liveness_loss_fn = torch.nn.CrossEntropyLoss()

    learning_curve: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_batches = 0
        for batch in train_loader:
            batch = batch.__class__(
                node_features=batch.node_features.to(device),
                edge_index=batch.edge_index.to(device),
                edge_features=batch.edge_features.to(device),
                node_batch=batch.node_batch.to(device),
                edge_batch=batch.edge_batch.to(device),
                edge_labels=batch.edge_labels.to(device),
                node_labels=batch.node_labels.to(device),
                graph_labels=batch.graph_labels.to(device),
                success_targets=batch.success_targets.to(device),
                success_mask=batch.success_mask.to(device),
                liveness_targets=batch.liveness_targets.to(device),
                liveness_mask=batch.liveness_mask.to(device),
                utility_targets=batch.utility_targets.to(device),
                utility_mask=batch.utility_mask.to(device),
                graph_ids=batch.graph_ids,
                trajectory_ids=batch.trajectory_ids,
            )
            optimizer.zero_grad()
            outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
            total_loss, loss_parts = compute_losses(
                outputs,
                batch,
                task=args.task,
                edge_loss_fn=edge_loss_fn,
                node_loss_fn=node_loss_fn,
                graph_loss_fn=graph_loss_fn,
                success_loss_fn=success_loss_fn,
                liveness_loss_fn=liveness_loss_fn,
                lambda_edge=args.lambda_edge,
                lambda_node=args.lambda_node,
                lambda_graph=args.lambda_graph,
                lambda_success=args.lambda_success,
                lambda_liveness=args.lambda_liveness,
                lambda_utility=args.lambda_utility,
            )
            total_loss.backward()
            optimizer.step()
            train_loss_total += float(total_loss.detach().cpu().item())
            train_batches += 1

        val_metrics = evaluate_model(model, val_loader, task=args.task, device=device)
        val_score = combined_validation_score(val_metrics, task=args.task)
        learning_curve.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss_total / max(1, train_batches), 6),
                "val_score": val_score,
                "val_edge_macro_f1": val_metrics.get("edge", {}).get("macro_f1"),
                "val_node_macro_f1": val_metrics.get("node", {}).get("macro_f1"),
                "val_graph_macro_f1": val_metrics.get("graph", {}).get("macro_f1"),
                "val_success_f1": val_metrics.get("success", {}).get("f1"),
                "val_liveness_f1": val_metrics.get("liveness", {}).get("f1"),
            }
        )
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "val_score": val_score,
            }
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch >= args.min_epochs and patience_counter >= args.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state["model"])

    train_metrics = evaluate_model(model, train_loader, task=args.task, device=device)
    val_metrics = evaluate_model(model, val_loader, task=args.task, device=device)
    test_metrics = evaluate_model(model, test_loader, task=args.task, device=device)

    model_config = {
        "task": args.task,
        "input_path": str(args.input),
        "split_mode": args.split_mode,
        "feature_mode": args.feature_mode,
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "class_weighted_loss": args.class_weighted_loss,
        "focal_loss": args.focal_loss,
        "focal_gamma": args.focal_gamma,
        "lambda_edge": args.lambda_edge,
        "lambda_node": args.lambda_node,
        "lambda_graph": args.lambda_graph,
        "lambda_success": args.lambda_success,
        "lambda_liveness": args.lambda_liveness,
        "lambda_utility": args.lambda_utility,
        "seed": args.seed,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "node_feature_names": records[0]["node_feature_names"],
        "edge_feature_names": records[0]["edge_feature_names"],
        "removed_node_features": feature_mode_metadata["removed_node_features"],
        "removed_edge_features": feature_mode_metadata["removed_edge_features"],
    }
    torch.save({"state_dict": model.state_dict(), "model_config": model_config}, output_dir / "model.pt")
    (output_dir / "model_config.json").write_text(json.dumps(model_config, indent=2, sort_keys=True), encoding="utf-8")

    summary = {
        "task": args.task,
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
        "baselines_for_context": {
            "edge_only_weighted_ce": {"accuracy": 0.757, "macro_f1": 0.587, "weighted_f1": 0.789},
            "node_only_weighted_ce": {"accuracy": 0.647, "macro_f1": 0.475, "weighted_f1": 0.722},
            "engineered_feature_mlp_offline_graph_action": {"accuracy": 0.636, "macro_f1": 0.533, "weighted_f1": 0.606},
            "engineered_feature_mlp_closed_loop_headline": {"final_answer_accuracy": 0.597},
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    if "edge" in test_metrics:
        (output_dir / "edge_metrics.json").write_text(json.dumps(test_metrics["edge"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "edge_confusion_matrix.csv", test_metrics["edge"])
        _write_csv(
            output_dir / "edge_action_distribution.csv",
            [
                {"distribution_type": "true", "label": label, "count": count}
                for label, count in test_metrics["edge"]["true_action_distribution"].items()
            ]
            + [
                {"distribution_type": "predicted", "label": label, "count": count}
                for label, count in test_metrics["edge"]["predicted_action_distribution"].items()
            ],
        )
    if "node" in test_metrics:
        (output_dir / "node_metrics.json").write_text(json.dumps(test_metrics["node"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "node_confusion_matrix.csv", test_metrics["node"])
        _write_csv(
            output_dir / "node_action_distribution.csv",
            [
                {"distribution_type": "true", "label": label, "count": count}
                for label, count in test_metrics["node"]["true_action_distribution"].items()
            ]
            + [
                {"distribution_type": "predicted", "label": label, "count": count}
                for label, count in test_metrics["node"]["predicted_action_distribution"].items()
            ],
        )
    if "graph" in test_metrics:
        (output_dir / "graph_action_metrics.json").write_text(json.dumps(test_metrics["graph"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "graph_action_confusion_matrix.csv", test_metrics["graph"])
        _write_csv(
            output_dir / "graph_action_distribution.csv",
            [
                {"distribution_type": "true", "label": label, "count": count}
                for label, count in test_metrics["graph"]["true_action_distribution"].items()
            ]
            + [
                {"distribution_type": "predicted", "label": label, "count": count}
                for label, count in test_metrics["graph"]["predicted_action_distribution"].items()
            ],
        )
    outcome_metrics = {}
    if "success" in test_metrics:
        outcome_metrics["final_answer_correct"] = test_metrics["success"]
    if "liveness" in test_metrics:
        outcome_metrics["liveness_failure"] = test_metrics["liveness"]
    if "utility" in test_metrics:
        outcome_metrics["control_utility"] = test_metrics["utility"]
    if outcome_metrics:
        (output_dir / "outcome_metrics.json").write_text(json.dumps(outcome_metrics, indent=2, sort_keys=True), encoding="utf-8")

    summary_rows = []
    for split_name, metrics in [("train", train_metrics), ("val", val_metrics), ("test", test_metrics)]:
        for head_name, values in metrics.items():
            row = {"split": split_name, "head": head_name}
            for key in ["accuracy", "macro_f1", "weighted_f1", "preserve_recall", "non_preserve_recall", "non_preserve_precision", "decrease_recall", "increase_recall", "dampen_recall", "amplify_recall", "quarantine_recall", "f1", "precision", "recall", "mae", "rmse"]:
                if key in values:
                    row[key] = values[key]
            summary_rows.append(row)
    _write_csv(output_dir / "local_global_training_summary.csv", summary_rows)
    if args.save_learning_curve or True:
        _write_csv(output_dir / "learning_curve.csv", learning_curve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
