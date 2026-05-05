#!/usr/bin/env python3
"""Run calibrated offline delta-A sweeps for runtime-safe graph dataset."""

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

from scripts.train_runtime_safe_delta_a import train_runtime_safe_delta  # noqa: E402
from sentinel_graph.runtime_safe_delta_model import (  # noqa: E402
    EDGE_DELTA_ACTIONS,
    NODE_DELTA_ACTIONS,
    load_runtime_safe_graph_records,
    split_records_by_trajectory,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_runtime_safe_delta_a_calibration_sweep")
    parser.add_argument("--input", type=Path, default=Path("data/runtime_safe_graphs_topology.jsonl"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/runtime_safe_delta_a_training/calibrated_runs"),
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _label_distribution(records: list[dict[str, Any]], *, label_key: str, label_space: list[str]) -> dict[str, Any]:
    counts = {label: 0 for label in label_space}
    total = 0
    for record in records:
        for label in record["labels"][label_key]:
            counts[label] += 1
            total += 1
    return {
        "counts": counts,
        "percentages": {label: round(counts[label] / total, 6) if total else 0.0 for label in label_space},
        "total": total,
        "majority_class": max(counts, key=counts.get) if total else None,
        "majority_accuracy": round(max(counts.values()) / total, 6) if total else 0.0,
    }


def _majority_baseline_metrics(distribution: dict[str, Any], label_space: list[str]) -> dict[str, float]:
    majority = distribution["majority_class"]
    if majority is None:
        return {"accuracy": 0.0, "macro_f1": 0.0, "non_preserve_recall": 0.0}
    total = distribution["total"]
    supports = distribution["counts"]
    per_class_f1 = []
    for label in label_space:
        if label == majority:
            precision = supports[label] / total if total else 0.0
            recall = 1.0
            f1 = 0.0 if precision + recall == 0.0 else 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        per_class_f1.append(f1)
    return {
        "accuracy": round(distribution["majority_accuracy"], 3),
        "macro_f1": round(sum(per_class_f1) / len(per_class_f1), 3) if per_class_f1 else 0.0,
        "non_preserve_recall": 0.0,
    }


def _per_class_metrics(confusion_counts: dict[str, dict[str, int]], labels: list[str]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = confusion_counts.get(label, {}).get(label, 0)
        fp = sum(confusion_counts.get(other, {}).get(label, 0) for other in labels if other != label)
        fn = sum(count for pred, count in confusion_counts.get(label, {}).items() if pred != label)
        support = sum(confusion_counts.get(label, {}).values())
        precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
        recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        result[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
    return result


def _predicted_distribution(metrics_split: dict[str, Any], label_space: list[str]) -> dict[str, Any]:
    counts = {label: int(metrics_split["predicted_action_distribution"].get(label, 0)) for label in label_space}
    total = sum(counts.values())
    return {
        "counts": counts,
        "percentages": {label: round(counts[label] / total, 6) if total else 0.0 for label in label_space},
        "total": total,
    }


def _non_preserve_precision_recall(confusion_counts: dict[str, dict[str, int]], labels: list[str], preserve_label: str) -> tuple[float, float]:
    tp = 0
    fp = 0
    fn = 0
    for target in labels:
        for predicted, count in confusion_counts.get(target, {}).items():
            target_non = target != preserve_label
            pred_non = predicted != preserve_label
            if target_non and pred_non:
                tp += count
            elif not target_non and pred_non:
                fp += count
            elif target_non and not pred_non:
                fn += count
    precision = 0.0 if tp + fp == 0 else tp / float(tp + fp)
    recall = 0.0 if tp + fn == 0 else tp / float(tp + fn)
    return round(precision, 6), round(recall, 6)


def _run_config(args: argparse.Namespace, *, run_name: str, task: str, class_weighted_loss: bool, focal_loss: bool) -> Path:
    run_dir = args.output_dir / run_name
    run_args = argparse.Namespace(
        input=args.input,
        output_dir=run_dir,
        task=task,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        class_weighted_loss=class_weighted_loss,
        focal_loss=focal_loss,
        focal_gamma=args.focal_gamma,
        balanced_sampler=False,
        lambda_edge=1.0,
        lambda_node=1.0,
        seed=args.seed,
        save_learning_curve=True,
    )
    train_runtime_safe_delta(run_args)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_runtime_safe_graph_records(args.input)
    splits, split_metadata = split_records_by_trajectory(records, seed=args.seed)
    edge_true = {split: _label_distribution(items, label_key="edge_delta_labels", label_space=EDGE_DELTA_ACTIONS) for split, items in splits.items()}
    node_true = {split: _label_distribution(items, label_key="node_delta_labels", label_space=NODE_DELTA_ACTIONS) for split, items in splits.items()}

    run_specs = [
        ("edge_only_ce", "edge", False, False),
        ("edge_only_weighted_ce", "edge", True, False),
        ("edge_only_focal", "edge", False, True),
        ("edge_only_weighted_focal", "edge", True, True),
        ("node_only_ce", "node", False, False),
        ("node_only_weighted_ce", "node", True, False),
        ("node_only_focal", "node", False, True),
        ("node_only_weighted_focal", "node", True, True),
    ]

    summary_rows: list[dict[str, Any]] = []
    calibration_summary: dict[str, Any] = {"runs": {}, "selection_notes": {}}

    for run_name, task, use_weights, use_focal in run_specs:
        run_dir = _run_config(
            args,
            run_name=run_name,
            task=task,
            class_weighted_loss=use_weights,
            focal_loss=use_focal,
        )
        metrics_path = run_dir / ("edge_delta_metrics.json" if task == "edge" else "node_delta_metrics.json")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        label_space = EDGE_DELTA_ACTIONS if task == "edge" else NODE_DELTA_ACTIONS
        preserve_label = "preserve"
        true_distribution = edge_true if task == "edge" else node_true
        pred_distribution = {split: _predicted_distribution(metrics[split], label_space) for split in ["train", "val", "test"]}
        per_class = {split: _per_class_metrics(metrics[split]["confusion_counts"], label_space) for split in ["train", "val", "test"]}
        test_true_preserve = true_distribution["test"]["percentages"][preserve_label]
        test_pred_preserve = pred_distribution["test"]["percentages"][preserve_label]
        calibration_gap = round(abs(test_pred_preserve - test_true_preserve), 6)
        non_preserve_precision, non_preserve_recall = _non_preserve_precision_recall(metrics["test"]["confusion_counts"], label_space, preserve_label)
        majority = _majority_baseline_metrics(true_distribution["test"], label_space)

        run_payload = {
            "task": task,
            "class_weighted_loss": use_weights,
            "focal_loss": use_focal,
            "focal_gamma": args.focal_gamma if use_focal else None,
            "balanced_sampler": False,
            "true_distribution": true_distribution,
            "predicted_distribution": pred_distribution,
            "per_class_metrics": per_class,
            "metrics": metrics,
            "majority_baseline": majority,
            "calibration": {
                "true_preserve_rate_test": test_true_preserve,
                "predicted_preserve_rate_test": test_pred_preserve,
                "calibration_gap_test": calibration_gap,
                "non_preserve_precision_test": non_preserve_precision,
                "non_preserve_recall_test": non_preserve_recall,
            },
        }
        (run_dir / "calibration_metrics.json").write_text(json.dumps(run_payload, indent=2, sort_keys=True), encoding="utf-8")
        calibration_summary["runs"][run_name] = {
            "task": task,
            "test_accuracy": metrics["test"]["accuracy"],
            "test_macro_f1": metrics["test"]["macro_f1"],
            "test_weighted_f1": metrics["test"]["weighted_f1"],
            "preserve_recall_test": per_class["test"][preserve_label]["recall"],
            "calibration_gap_test": calibration_gap,
            "non_preserve_precision_test": non_preserve_precision,
            "non_preserve_recall_test": non_preserve_recall,
        }

        row = {
            "run_name": run_name,
            "task": task,
            "class_weighted_loss": use_weights,
            "focal_loss": use_focal,
            "focal_gamma": args.focal_gamma if use_focal else "",
            "balanced_sampler": False,
            "test_accuracy": metrics["test"]["accuracy"],
            "test_macro_f1": metrics["test"]["macro_f1"],
            "test_weighted_f1": metrics["test"]["weighted_f1"],
            "majority_baseline_accuracy": metrics["test"]["majority_baseline_accuracy"],
            "majority_baseline_macro_f1": majority["macro_f1"],
            "true_preserve_rate": test_true_preserve,
            "predicted_preserve_rate": test_pred_preserve,
            "calibration_gap": calibration_gap,
            "preserve_recall": per_class["test"][preserve_label]["recall"],
            "non_preserve_precision": non_preserve_precision,
            "non_preserve_recall": non_preserve_recall,
        }
        if task == "edge":
            row["decrease_recall"] = per_class["test"]["decrease"]["recall"]
            row["increase_recall"] = per_class["test"]["increase"]["recall"]
        else:
            row["dampen_recall"] = per_class["test"]["dampen"]["recall"]
            row["amplify_recall"] = per_class["test"]["amplify"]["recall"]
            row["quarantine_recall"] = per_class["test"]["quarantine"]["recall"]
        summary_rows.append(row)

    edge_candidates = [row for row in summary_rows if row["task"] == "edge"]
    node_candidates = [row for row in summary_rows if row["task"] == "node"]

    def select_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
        eligible = [
            row
            for row in rows
            if row["preserve_recall"] >= 0.5
            and row["non_preserve_recall"] > 0.0
            and row["test_macro_f1"] > row["majority_baseline_macro_f1"]
        ]
        candidate_rows = eligible or rows
        return sorted(
            candidate_rows,
            key=lambda row: (
                0 if row in eligible else 1,
                row["calibration_gap"],
                -row["preserve_recall"],
                -row["non_preserve_recall"],
                -row["test_macro_f1"],
            ),
        )[0]

    best_edge = select_best(edge_candidates)
    best_node = select_best(node_candidates)
    calibration_summary["selection_notes"] = {
        "best_edge_model": best_edge["run_name"],
        "best_node_model": best_node["run_name"],
        "selection_rule": (
            "Prefer runs with preserve_recall >= 0.5, non_preserve_recall > 0, and test_macro_f1 above majority "
            "baseline macro-F1; then minimize calibration gap and maximize preserve recall, non-preserve recall, and macro-F1"
        ),
        "two_stage_recommended": best_edge["preserve_recall"] < 0.5 or best_node["preserve_recall"] < 0.5,
        "split_metadata": split_metadata,
    }

    fieldnames = sorted({key for row in summary_rows for key in row})
    _write_csv(args.output_dir / "calibrated_delta_summary.csv", summary_rows, fieldnames)
    (args.output_dir / "calibration_diagnostic.json").write_text(json.dumps(calibration_summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "best_edge_model": best_edge["run_name"],
                "best_node_model": best_node["run_name"],
                "two_stage_recommended": calibration_summary["selection_notes"]["two_stage_recommended"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
