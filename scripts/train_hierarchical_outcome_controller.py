#!/usr/bin/env python3
"""Train the isolated hierarchical outcome-aware graph controller offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.hierarchical_outcome_controller import (  # noqa: E402
    DEFAULT_OFFLINE_OUTPUT_DIR,
    EDGE_ACTIONS,
    GATE_ACTIONS,
    GRAPH_ACTIONS,
    NODE_ACTIONS,
    FocalLoss,
    HierarchicalOutcomeAwareGAT,
    SimpleAdamW,
    apply_feature_mode,
    attach_signatures,
    build_label_audit,
    collate_hierarchical_graphs,
    combined_validation_score,
    compute_losses,
    evaluate_model,
    leakage_check_records,
    load_local_global_records,
    make_dataloader,
    set_seed,
    split_records_by_signature,
    split_records_by_trajectory,
)


def _compute_class_weights(counts, labels):
    total = sum(counts.values())
    class_count = max(1, len(labels))
    values = []
    for label in labels:
        support = counts.get(label, 0)
        values.append(0.0 if support == 0 else total / (class_count * support))
    return torch.tensor(values, dtype=torch.float32)


def _write_confusion(path: Path, metrics: dict) -> None:
    rows = []
    labels = sorted(metrics["confusion_counts"])
    for true_label in labels:
        row = {"true_label": true_label}
        for predicted_label in labels:
            row[predicted_label] = metrics["confusion_counts"].get(true_label, {}).get(predicted_label, 0)
        rows.append(row)
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_distribution(path: Path, distribution: dict[str, int]) -> None:
    import csv

    rows = [{"label": label, "count": count} for label, count in sorted(distribution.items())]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "count"])
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_hierarchical_outcome_controller")
    parser.add_argument("--input", type=Path, default=Path("data/runtime_safe_graphs_local_global_control.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OFFLINE_OUTPUT_DIR)
    parser.add_argument("--task", choices=["edge", "node", "edge_node", "local_global"], default="local_global")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--lambda-gate", type=float, default=1.0)
    parser.add_argument("--lambda-graph", type=float, default=0.75)
    parser.add_argument("--lambda-node", type=float, default=0.5)
    parser.add_argument("--lambda-edge", type=float, default=0.5)
    parser.add_argument("--lambda-success", type=float, default=0.25)
    parser.add_argument("--lambda-liveness", type=float, default=0.25)
    parser.add_argument("--lambda-utility", type=float, default=0.1)
    parser.add_argument("--split-mode", choices=["trajectory", "signature_disjoint"], default="trajectory")
    parser.add_argument("--feature-mode", default="full_runtime_safe_features")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-learning-curve", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cpu")

    records = load_local_global_records(args.input)
    records = attach_signatures(records)
    records, feature_mode_metadata = apply_feature_mode(records, feature_mode=args.feature_mode)
    leakage = leakage_check_records(records)
    dataset_label_audit = build_label_audit(records)

    if args.split_mode == "signature_disjoint":
        splits, split_metadata = split_records_by_signature(records, seed=args.seed)
    else:
        splits, split_metadata = split_records_by_trajectory(records, seed=args.seed)

    train_records = splits["train"]
    val_records = splits["val"]
    test_records = splits["test"]
    train_loader = make_dataloader(train_records, batch_size=args.batch_size, shuffle=True)
    val_loader = make_dataloader(val_records, batch_size=args.batch_size, shuffle=False)
    test_loader = make_dataloader(test_records, batch_size=args.batch_size, shuffle=False)

    model = HierarchicalOutcomeAwareGAT(
        node_dim=len(train_records[0]["node_feature_names"]),
        edge_dim=len(train_records[0]["edge_feature_names"]),
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)

    gate_counts = {}
    from collections import Counter

    gate_counts = Counter("intervene" if (str(r["graph_level_topology_action_label"]) != "preserve" or any(str(x) != "preserve" for x in r["local_labels"]["node_delta_labels"]) or any(str(x) != "preserve" for x in r["local_labels"]["edge_delta_labels"])) else "preserve" for r in train_records)
    edge_counts = Counter(dataset_label_audit["edge_label_distribution"])
    node_counts = Counter(dataset_label_audit["node_label_distribution"])
    graph_counts = Counter(dataset_label_audit["graph_action_distribution"])

    gate_weights = _compute_class_weights(gate_counts, GATE_ACTIONS) if args.class_weighted_loss else None
    edge_weights = _compute_class_weights(edge_counts, EDGE_ACTIONS) if args.class_weighted_loss else None
    node_weights = _compute_class_weights(node_counts, NODE_ACTIONS) if args.class_weighted_loss else None
    graph_weights = _compute_class_weights(graph_counts, GRAPH_ACTIONS) if args.class_weighted_loss else None

    if args.focal_loss:
        gate_loss_fn = FocalLoss(gamma=args.focal_gamma, class_weights=gate_weights)
        edge_loss_fn = FocalLoss(gamma=args.focal_gamma, class_weights=edge_weights)
        node_loss_fn = FocalLoss(gamma=args.focal_gamma, class_weights=node_weights)
        graph_loss_fn = FocalLoss(gamma=args.focal_gamma, class_weights=graph_weights)
    else:
        gate_loss_fn = nn.CrossEntropyLoss(weight=gate_weights)
        edge_loss_fn = nn.CrossEntropyLoss(weight=edge_weights)
        node_loss_fn = nn.CrossEntropyLoss(weight=node_weights)
        graph_loss_fn = nn.CrossEntropyLoss(weight=graph_weights)
    success_loss_fn = nn.CrossEntropyLoss()
    liveness_loss_fn = nn.CrossEntropyLoss()

    optimizer = SimpleAdamW(model.parameters(), lr=1e-3, weight_decay=args.weight_decay)
    best_val_score = float("-inf")
    best_epoch = 0
    best_state = None
    learning_curve: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            batch = batch.__class__(
                node_features=batch.node_features.to(device),
                edge_index=batch.edge_index.to(device),
                edge_features=batch.edge_features.to(device),
                node_batch=batch.node_batch.to(device),
                edge_batch=batch.edge_batch.to(device),
                gate_labels=batch.gate_labels.to(device),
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
            total_loss, _ = compute_losses(
                outputs,
                batch,
                task=args.task,
                gate_loss_fn=gate_loss_fn,
                edge_loss_fn=edge_loss_fn,
                node_loss_fn=node_loss_fn,
                graph_loss_fn=graph_loss_fn,
                success_loss_fn=success_loss_fn,
                liveness_loss_fn=liveness_loss_fn,
                lambda_gate=args.lambda_gate,
                lambda_graph=args.lambda_graph,
                lambda_node=args.lambda_node,
                lambda_edge=args.lambda_edge,
                lambda_success=args.lambda_success,
                lambda_liveness=args.lambda_liveness,
                lambda_utility=args.lambda_utility,
            )
            total_loss.backward()
            optimizer.step()
            epoch_loss += float(total_loss.detach().cpu().item())
            batch_count += 1
        val_metrics = evaluate_model(model, val_loader, task=args.task, device=device)
        val_score = combined_validation_score(val_metrics, task=args.task)
        learning_curve.append({"epoch": epoch, "train_loss": round(epoch_loss / max(1, batch_count), 6), "val_score": val_score})
        if val_score >= best_val_score:
            best_val_score = val_score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state)

    train_metrics = evaluate_model(model, train_loader, task=args.task, device=device)
    val_metrics = evaluate_model(model, val_loader, task=args.task, device=device)
    test_metrics = evaluate_model(model, test_loader, task=args.task, device=device)

    model_config = {
        "task": args.task,
        "input_path": str(args.input),
        "split_mode": args.split_mode,
        "feature_mode": args.feature_mode,
        "node_feature_names": train_records[0]["node_feature_names"],
        "edge_feature_names": train_records[0]["edge_feature_names"],
        "hidden_dim": args.hidden_dim,
        "num_heads": args.num_heads,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "class_weighted_loss": args.class_weighted_loss,
        "focal_loss": args.focal_loss,
        "focal_gamma": args.focal_gamma,
        "lambda_gate": args.lambda_gate,
        "lambda_graph": args.lambda_graph,
        "lambda_node": args.lambda_node,
        "lambda_edge": args.lambda_edge,
        "lambda_success": args.lambda_success,
        "lambda_liveness": args.lambda_liveness,
        "lambda_utility": args.lambda_utility,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "best_val_score": best_val_score,
        "seed": args.seed,
    }
    torch.save({"state_dict": model.state_dict(), "model_config": model_config}, output_dir / "model.pt")
    (output_dir / "model_config.json").write_text(json.dumps(model_config, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "train_test_split_metadata.json").write_text(json.dumps(split_metadata, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "dataset_label_audit.json").write_text(json.dumps({"label_audit": dataset_label_audit, "leakage_check": leakage, "feature_mode": feature_mode_metadata}, indent=2, sort_keys=True), encoding="utf-8")

    summary = {
        "task": args.task,
        "best_epoch": best_epoch,
        "best_val_score": best_val_score,
        "train": train_metrics,
        "val": val_metrics,
        "test": test_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    if "gate" in test_metrics:
        (output_dir / "gate_metrics.json").write_text(json.dumps(test_metrics["gate"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "gate_confusion_matrix.csv", test_metrics["gate"])
        _write_distribution(output_dir / "gate_distribution.csv", test_metrics["gate"]["predicted_action_distribution"])
    if "graph" in test_metrics:
        (output_dir / "graph_action_metrics.json").write_text(json.dumps(test_metrics["graph"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "graph_action_confusion_matrix.csv", test_metrics["graph"])
        _write_distribution(output_dir / "graph_action_distribution.csv", test_metrics["graph"]["predicted_action_distribution"])
    if "node" in test_metrics:
        (output_dir / "node_action_metrics.json").write_text(json.dumps(test_metrics["node"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "node_action_confusion_matrix.csv", test_metrics["node"])
        _write_distribution(output_dir / "node_action_distribution.csv", test_metrics["node"]["predicted_action_distribution"])
    if "edge" in test_metrics:
        (output_dir / "edge_support_metrics.json").write_text(json.dumps(test_metrics["edge"], indent=2, sort_keys=True), encoding="utf-8")
        _write_confusion(output_dir / "edge_support_confusion_matrix.csv", test_metrics["edge"])
        _write_distribution(output_dir / "edge_support_distribution.csv", test_metrics["edge"]["predicted_action_distribution"])
    outcome_metrics = {}
    if "success" in test_metrics:
        outcome_metrics["final_answer_correct"] = test_metrics["success"]
    if "liveness" in test_metrics:
        outcome_metrics["liveness_failure"] = test_metrics["liveness"]
    if "utility" in test_metrics:
        outcome_metrics["control_utility"] = test_metrics["utility"]
    if outcome_metrics:
        (output_dir / "outcome_metrics.json").write_text(json.dumps(outcome_metrics, indent=2, sort_keys=True), encoding="utf-8")

    import csv

    rows = [
        {
            "split": split_name,
            "gate_accuracy": metrics.get("gate", {}).get("accuracy"),
            "gate_f1": metrics.get("gate", {}).get("f1"),
            "graph_accuracy": metrics.get("graph", {}).get("accuracy"),
            "graph_macro_f1": metrics.get("graph", {}).get("macro_f1"),
            "node_accuracy": metrics.get("node", {}).get("accuracy"),
            "node_macro_f1": metrics.get("node", {}).get("macro_f1"),
            "edge_accuracy": metrics.get("edge", {}).get("accuracy"),
            "edge_macro_f1": metrics.get("edge", {}).get("macro_f1"),
            "success_accuracy": metrics.get("success", {}).get("accuracy"),
            "liveness_accuracy": metrics.get("liveness", {}).get("accuracy"),
        }
        for split_name, metrics in [("train", train_metrics), ("val", val_metrics), ("test", test_metrics)]
    ]
    with (output_dir / "offline_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "learning_curve.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_score"])
        writer.writeheader()
        writer.writerows(learning_curve)

    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "best_epoch": best_epoch, "best_val_score": best_val_score, "test": test_metrics}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
