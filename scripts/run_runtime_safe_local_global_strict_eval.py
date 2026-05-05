#!/usr/bin/env python3
"""Run stricter signature-disjoint local-global offline evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.runtime_safe_local_global_model import (  # noqa: E402
    attach_signatures,
    build_label_audit,
    build_signature_audit,
    load_local_global_records,
    split_records_by_signature,
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    input_path = REPO_ROOT / "data/runtime_safe_graphs_local_global_control.jsonl"
    output_root = REPO_ROOT / "results/runtime_safe_local_global_control_training/strict_splits"
    output_root.mkdir(parents=True, exist_ok=True)

    records = load_local_global_records(input_path)
    signature_audit = build_signature_audit(records, old_split_seed=42)
    (output_root / "signature_audit.json").write_text(
        json.dumps(signature_audit, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    records_with_signatures = attach_signatures(records)
    _, split_metadata = split_records_by_signature(records_with_signatures, seed=42)
    split_label_audits = {}
    splits, _ = split_records_by_signature(records_with_signatures, seed=42)
    for split_name, split_records in splits.items():
        split_label_audits[split_name] = build_label_audit(split_records)
    split_metadata_payload = {
        **split_metadata,
        "split_mode": "signature_disjoint",
        "label_distributions": {
            split_name: {
                "edge": audit["edge_label_distribution"],
                "node": audit["node_label_distribution"],
                "graph": audit["graph_action_distribution"],
            }
            for split_name, audit in split_label_audits.items()
        },
    }
    (output_root / "split_metadata_signature_disjoint.json").write_text(
        json.dumps(split_metadata_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    runs = [
        "full_runtime_safe_features",
        "no_delta_history_features",
        "no_weight_history_features",
    ]
    original_metrics = _load_json(REPO_ROOT / "results/runtime_safe_local_global_control_training/metrics.json")["test"]
    summary_rows: list[dict[str, Any]] = []

    for feature_mode in runs:
        run_name = f"signature_disjoint__{feature_mode}__strict_eval"
        run_dir = output_root / run_name
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/train_runtime_safe_local_global_model.py"),
            "--input",
            str(input_path),
            "--output-dir",
            str(run_dir),
            "--task",
            "local_global",
            "--class-weighted-loss",
            "--save-learning-curve",
            "--split-mode",
            "signature_disjoint",
            "--feature-mode",
            feature_mode,
            "--epochs",
            "10",
            "--min-epochs",
            "5",
            "--early-stopping-patience",
            "3",
            "--batch-size",
            "128",
        ]
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

        metrics = _load_json(run_dir / "metrics.json")
        test_metrics = metrics["test"]
        row = {
            "run_name": run_name,
            "feature_mode": feature_mode,
            "epochs_requested": 10,
            "batch_size": 128,
            "edge_accuracy": test_metrics["edge"]["accuracy"],
            "edge_macro_f1": test_metrics["edge"]["macro_f1"],
            "edge_weighted_f1": test_metrics["edge"]["weighted_f1"],
            "edge_preserve_recall": test_metrics["edge"]["preserve_recall"],
            "edge_non_preserve_recall": test_metrics["edge"]["non_preserve_recall"],
            "edge_non_preserve_precision": test_metrics["edge"]["non_preserve_precision"],
            "edge_predicted_preserve_rate": round(
                test_metrics["edge"]["predicted_action_distribution"].get("preserve", 0)
                / max(1, sum(test_metrics["edge"]["predicted_action_distribution"].values())),
                6,
            ),
            "edge_true_preserve_rate": round(
                test_metrics["edge"]["true_action_distribution"].get("preserve", 0)
                / max(1, sum(test_metrics["edge"]["true_action_distribution"].values())),
                6,
            ),
            "node_accuracy": test_metrics["node"]["accuracy"],
            "node_macro_f1": test_metrics["node"]["macro_f1"],
            "node_weighted_f1": test_metrics["node"]["weighted_f1"],
            "node_preserve_recall": test_metrics["node"]["preserve_recall"],
            "node_non_preserve_recall": test_metrics["node"]["non_preserve_recall"],
            "node_predicted_preserve_rate": round(
                test_metrics["node"]["predicted_action_distribution"].get("preserve", 0)
                / max(1, sum(test_metrics["node"]["predicted_action_distribution"].values())),
                6,
            ),
            "node_true_preserve_rate": round(
                test_metrics["node"]["true_action_distribution"].get("preserve", 0)
                / max(1, sum(test_metrics["node"]["true_action_distribution"].values())),
                6,
            ),
            "graph_accuracy": test_metrics["graph"]["accuracy"],
            "graph_macro_f1": test_metrics["graph"]["macro_f1"],
            "graph_weighted_f1": test_metrics["graph"]["weighted_f1"],
            "edge_macro_f1_drop_vs_original": round(original_metrics["edge"]["macro_f1"] - test_metrics["edge"]["macro_f1"], 6),
            "node_macro_f1_drop_vs_original": round(original_metrics["node"]["macro_f1"] - test_metrics["node"]["macro_f1"], 6),
            "graph_macro_f1_drop_vs_original": round(original_metrics["graph"]["macro_f1"] - test_metrics["graph"]["macro_f1"], 6),
        }
        if "success" in test_metrics:
            row["validated_success_accuracy"] = test_metrics["success"]["accuracy"]
            row["validated_success_f1"] = test_metrics["success"]["f1"]
        if "liveness" in test_metrics:
            row["validated_liveness_accuracy"] = test_metrics["liveness"]["accuracy"]
            row["validated_liveness_f1"] = test_metrics["liveness"]["f1"]
        summary_rows.append(row)

    _write_csv(output_root / "strict_runs_summary.csv", summary_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
