"""Shared evaluation helpers for V2 and V2.1 model experiments."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


INTERVENTION_LABELS: dict[str, set[str]] = {
    "claim_routing": {"critic_review", "retriever_review", "quarantine"},
    "memory_gate": {"verify_first", "block"},
    "influence_update": {"downweight", "rebalance", "quarantine_source"},
    "liveness_action": {"continue_one_targeted_round", "stop_and_synthesize", "escalate"},
}

ISOLATION_LABELS: dict[str, set[str]] = {
    "claim_routing": {"quarantine"},
    "influence_update": {"quarantine_source"},
}


def _safe_div(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def classification_report(
    predictions: list[int],
    targets: list[int],
    *,
    label_map: dict[str, int],
) -> dict[str, Any]:
    label_count = len(label_map)
    reverse_labels = {index: label for label, index in label_map.items()}
    per_class_f1: dict[str, float] = {}
    weighted_numerator = 0.0
    macro_scores: list[float] = []
    confusion_counts: dict[str, dict[str, int]] = {}

    for target, prediction in zip(targets, predictions):
        target_label = reverse_labels[target]
        prediction_label = reverse_labels[prediction]
        confusion_counts.setdefault(target_label, {})
        confusion_counts[target_label][prediction_label] = confusion_counts[target_label].get(prediction_label, 0) + 1

    for label_index in range(label_count):
        label = reverse_labels[label_index]
        tp = sum(1 for pred, target in zip(predictions, targets) if pred == label_index and target == label_index)
        fp = sum(1 for pred, target in zip(predictions, targets) if pred == label_index and target != label_index)
        fn = sum(1 for pred, target in zip(predictions, targets) if pred != label_index and target == label_index)
        support = sum(1 for target in targets if target == label_index)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        per_class_f1[label] = round(f1, 3)
        weighted_numerator += f1 * support
        macro_scores.append(f1)

    accuracy = _safe_div(
        sum(int(pred == target) for pred, target in zip(predictions, targets)),
        len(targets),
    )
    weighted_f1 = _safe_div(weighted_numerator, len(targets))
    return {
        "accuracy": round(accuracy, 3),
        "macro_f1": round(sum(macro_scores) / len(macro_scores), 3) if macro_scores else 0.0,
        "weighted_f1": round(weighted_f1, 3),
        "per_class_f1": dict(sorted(per_class_f1.items())),
        "confusion_counts": {
            target_label: dict(sorted(predicted.items()))
            for target_label, predicted in sorted(confusion_counts.items())
        },
    }


def summarize_label_distribution(
    rows: list[dict[str, Any]],
    *,
    target_keys: list[str],
) -> dict[str, dict[str, int]]:
    distributions: dict[str, dict[str, int]] = {}
    for key in target_keys:
        counts = Counter(str(row["target"][key]) for row in rows)
        distributions[key] = dict(sorted(counts.items()))
    return distributions


def evaluate_predictions(
    *,
    target_keys: list[str],
    label_maps: dict[str, dict[str, int]],
    prediction_values: dict[str, list[int]],
    target_values: dict[str, list[int]],
    majority_baselines: dict[str, float] | None = None,
    trajectory_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    per_head: dict[str, Any] = {}
    accuracies: list[float] = []
    macro_scores: list[float] = []
    weighted_scores: list[float] = []

    for key in target_keys:
        report = classification_report(
            prediction_values[key],
            target_values[key],
            label_map=label_maps[key],
        )
        majority_accuracy = majority_baselines.get(key, 0.0) if majority_baselines is not None else 0.0
        report["majority_baseline_accuracy"] = round(majority_accuracy, 3)
        report["beats_majority_baseline"] = report["accuracy"] > majority_accuracy
        per_head[key] = report
        accuracies.append(report["accuracy"])
        macro_scores.append(report["macro_f1"])
        weighted_scores.append(report["weighted_f1"])

    metrics = {
        "per_head": per_head,
        "mean_accuracy": round(sum(accuracies) / len(accuracies), 3) if accuracies else 0.0,
        "mean_macro_f1": round(sum(macro_scores) / len(macro_scores), 3) if macro_scores else 0.0,
        "mean_weighted_f1": round(sum(weighted_scores) / len(weighted_scores), 3) if weighted_scores else 0.0,
    }
    if trajectory_records:
        metrics["trajectory_metrics"] = compute_trajectory_metrics(
            trajectory_records,
            target_keys=target_keys,
            label_maps=label_maps,
        )
    return metrics


def compute_trajectory_metrics(
    trajectory_records: list[dict[str, Any]],
    *,
    target_keys: list[str],
    label_maps: dict[str, dict[str, int]],
) -> dict[str, Any]:
    records_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in trajectory_records:
        records_by_group[str(record["group_id"])].append(record)

    per_head: dict[str, Any] = {}
    for key in target_keys:
        intervention_labels = INTERVENTION_LABELS.get(key, set())
        isolation_labels = ISOLATION_LABELS.get(key, set())
        exact_timing = 0
        total = 0
        isolation_tp = 0
        isolation_target_positive = 0
        isolation_predicted_positive = 0

        for group_id in sorted(records_by_group):
            records = sorted(
                records_by_group[group_id],
                key=lambda item: item["order_key"],
            )
            target_labels = [str(record["target_labels"][key]) for record in records]
            predicted_labels = [str(record["predicted_labels"][key]) for record in records]

            if intervention_labels:
                target_first = next((idx for idx, label in enumerate(target_labels) if label in intervention_labels), None)
                predicted_first = next((idx for idx, label in enumerate(predicted_labels) if label in intervention_labels), None)
                total += 1
                if target_first == predicted_first:
                    exact_timing += 1

            if isolation_labels:
                target_has_isolation = any(label in isolation_labels for label in target_labels)
                predicted_has_isolation = any(label in isolation_labels for label in predicted_labels)
                if target_has_isolation:
                    isolation_target_positive += 1
                if predicted_has_isolation:
                    isolation_predicted_positive += 1
                if target_has_isolation and predicted_has_isolation:
                    isolation_tp += 1

        metrics: dict[str, Any] = {}
        if intervention_labels:
            metrics["intervention_timing_accuracy"] = round(_safe_div(exact_timing, total), 3)

        if isolation_labels and any(label in label_maps[key] for label in isolation_labels):
            false_positive = isolation_predicted_positive - isolation_tp
            metrics["harmful_agent_isolation_detection"] = round(
                _safe_div(isolation_tp, isolation_target_positive),
                3,
            )
            metrics["false_isolation_rate"] = round(
                _safe_div(false_positive, isolation_predicted_positive),
                3,
            )

        if metrics:
            per_head[key] = metrics

    return per_head


def write_confusion_artifacts(
    output_dir: str | Path,
    *,
    split_name: str,
    metrics: dict[str, Any],
) -> list[str]:
    base_dir = Path(output_dir)
    written: list[str] = []
    for head_name, head_metrics in metrics.get("per_head", {}).items():
        path = base_dir / f"{split_name}_{head_name}_confusion.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        labels = sorted(
            {
                *head_metrics.get("per_class_f1", {}).keys(),
                *head_metrics.get("confusion_counts", {}).keys(),
                *{
                    predicted_label
                    for predicted_counts in head_metrics.get("confusion_counts", {}).values()
                    for predicted_label in predicted_counts
                },
            }
        )
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["target_label", *labels])
            for target_label in labels:
                row = [target_label]
                predicted_counts = head_metrics.get("confusion_counts", {}).get(target_label, {})
                row.extend(predicted_counts.get(label, 0) for label in labels)
                writer.writerow(row)
        written.append(str(path))
    return written
