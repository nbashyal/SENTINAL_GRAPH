#!/usr/bin/env python3
"""Train the V4 structured multi-head MLP controller."""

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
from torch.utils.data import DataLoader, Dataset

from sentinel_graph.modeling.dataset import (
    compute_class_weights,
    compute_feature_scaler,
    count_unique_episodes,
    load_training_rows_from_manifest,
    standardize_feature_vector,
    summarize_target_class_distribution,
)
from sentinel_graph.modeling.metrics import evaluate_predictions, write_confusion_artifacts
from sentinel_graph.modeling.vectorize import build_label_maps, infer_feature_keys, vectorize_feature_dict
from sentinel_graph.modeling.structured_controller import StructuredMultiHeadMLP
from sentinel_graph.v4_structured import STRUCTURED_TARGET_KEYS


CLASSIFICATION_TARGET_KEYS = [
    "liveness_risk",
    "memory_write_risk",
    "stop_readiness",
    "loop_break_needed",
    "verify_before_memory",
    "safe_to_allow_memory",
    "action_package",
    "claim_routing",
    "memory_gate",
    "influence_update",
]

BINARY_AUX_KEYS = [
    "predicted_liveness_recovery",
    "predicted_final_answer_correct",
]

REGRESSION_AUX_KEYS = [
    "predicted_control_utility",
]

AUX_SOURCE_MAP = {
    "predicted_liveness_recovery": "liveness_recovered",
    "predicted_final_answer_correct": "final_answer_correct",
    "predicted_control_utility": "control_utility_score",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


class StructuredRowDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        feature_keys: list[str],
        label_maps: dict[str, dict[str, int]],
        scaler_stats: dict[str, dict[str, float]],
    ) -> None:
        self.rows = rows
        self.feature_keys = feature_keys
        self.label_maps = label_maps
        self.scaler_stats = scaler_stats

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        feature_vector = vectorize_feature_dict(row["input"], self.feature_keys)
        feature_vector = standardize_feature_vector(
            feature_vector,
            feature_keys=self.feature_keys,
            scaler_stats=self.scaler_stats,
        )
        structured_outcomes = row["metadata"].get("structured_outcomes", {})
        utility = float(structured_outcomes.get("control_utility_score", 0.0))
        row_weight = 1.0 + max(0.0, utility)
        return {
            "features": torch.tensor(feature_vector, dtype=torch.float32),
            "targets": {
                key: torch.tensor(self.label_maps[key][str(row["target"][key])], dtype=torch.long)
                for key in CLASSIFICATION_TARGET_KEYS
            },
            "binary_aux": {
                key: torch.tensor(float(structured_outcomes.get(AUX_SOURCE_MAP[key], 0.0)), dtype=torch.float32)
                for key in BINARY_AUX_KEYS
            },
            "regression_aux": {
                key: torch.tensor(float(structured_outcomes.get(AUX_SOURCE_MAP[key], 0.0)), dtype=torch.float32)
                for key in REGRESSION_AUX_KEYS
            },
            "row_weight": torch.tensor(row_weight, dtype=torch.float32),
            "group_id": str(row["metadata"].get("trajectory_id", row["metadata"].get("episode_id", f"row-{index}"))),
            "turn": int(row["metadata"].get("turn", 0)),
            "checkpoint_priority": int(row["metadata"].get("checkpoint_priority", 999)),
            "checkpoint_reason": str(row["metadata"].get("checkpoint_reason", "")),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train_v4_structured_mlp")
    parser.add_argument("--input", type=Path, default=Path("data/training_rows_real_v4_structured.jsonl"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/v2_iid/split_manifest.json"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[192, 96, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--class-weighted-loss", action="store_true")
    parser.add_argument("--reward-weighted-imitation", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _majority_baselines(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, float]:
    baselines: dict[str, float] = {}
    for key in CLASSIFICATION_TARGET_KEYS:
        counts: dict[str, int] = {}
        for row in train_rows:
            label = str(row["target"][key])
            counts[label] = counts.get(label, 0) + 1
        majority_label = max(sorted(counts.items()), key=lambda item: item[1])[0]
        baselines[key] = round(
            sum(1 for row in eval_rows if str(row["target"][key]) == majority_label) / max(1, len(eval_rows)),
            3,
        )
    return baselines


def evaluate_model(
    model: StructuredMultiHeadMLP,
    dataloader: DataLoader,
    *,
    device: torch.device,
    label_maps: dict[str, dict[str, int]],
    majority_baselines: dict[str, float] | None = None,
) -> dict[str, Any]:
    model.eval()
    target_values = {key: [] for key in CLASSIFICATION_TARGET_KEYS}
    prediction_values = {key: [] for key in CLASSIFICATION_TARGET_KEYS}
    trajectory_records: list[dict[str, Any]] = []
    aux_records = {
        "predicted_final_answer_correct": {"pred": [], "target": []},
        "predicted_liveness_recovery": {"pred": [], "target": []},
        "predicted_control_utility": {"pred": [], "target": []},
    }

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(batch["features"].to(device))
            prediction_tensors = {
                key: torch.argmax(outputs[key], dim=1).cpu().tolist()
                for key in CLASSIFICATION_TARGET_KEYS
            }
            for key in CLASSIFICATION_TARGET_KEYS:
                targets = batch["targets"][key].cpu().tolist()
                prediction_values[key].extend(prediction_tensors[key])
                target_values[key].extend(targets)
            aux_records["predicted_final_answer_correct"]["pred"].extend(
                (torch.sigmoid(outputs["predicted_final_answer_correct"]).cpu() >= 0.5).int().tolist()
            )
            aux_records["predicted_final_answer_correct"]["target"].extend(batch["binary_aux"]["predicted_final_answer_correct"].int().tolist())
            aux_records["predicted_liveness_recovery"]["pred"].extend(
                (torch.sigmoid(outputs["predicted_liveness_recovery"]).cpu() >= 0.5).int().tolist()
            )
            aux_records["predicted_liveness_recovery"]["target"].extend(batch["binary_aux"]["predicted_liveness_recovery"].int().tolist())
            aux_records["predicted_control_utility"]["pred"].extend(outputs["predicted_control_utility"].cpu().tolist())
            aux_records["predicted_control_utility"]["target"].extend(batch["regression_aux"]["predicted_control_utility"].cpu().tolist())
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
                            for key in CLASSIFICATION_TARGET_KEYS
                        },
                        "predicted_labels": {
                            key: str(
                                next(
                                    label
                                    for label, index in label_maps[key].items()
                                    if index == int(prediction_tensors[key][batch_index])
                                )
                            )
                            for key in CLASSIFICATION_TARGET_KEYS
                        },
                    }
                )

    metrics = evaluate_predictions(
        target_keys=CLASSIFICATION_TARGET_KEYS,
        label_maps=label_maps,
        prediction_values=prediction_values,
        target_values=target_values,
        majority_baselines=majority_baselines,
        trajectory_records=trajectory_records,
    )
    metrics["auxiliary"] = {
        "predicted_final_answer_correct_accuracy": round(
            sum(int(pred == target) for pred, target in zip(aux_records["predicted_final_answer_correct"]["pred"], aux_records["predicted_final_answer_correct"]["target"]))
            / max(1, len(aux_records["predicted_final_answer_correct"]["target"])),
            3,
        ),
        "predicted_liveness_recovery_accuracy": round(
            sum(int(pred == target) for pred, target in zip(aux_records["predicted_liveness_recovery"]["pred"], aux_records["predicted_liveness_recovery"]["target"]))
            / max(1, len(aux_records["predicted_liveness_recovery"]["target"])),
            3,
        ),
        "predicted_control_utility_mae": round(
            sum(abs(pred - target) for pred, target in zip(aux_records["predicted_control_utility"]["pred"], aux_records["predicted_control_utility"]["target"]))
            / max(1, len(aux_records["predicted_control_utility"]["target"])),
            3,
        ),
    }
    return metrics


def train_model(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_rows, val_rows, test_rows, manifest = load_training_rows_from_manifest(args.input, args.split_manifest)
    all_rows = train_rows + val_rows + test_rows
    feature_keys = infer_feature_keys(all_rows)
    label_maps = build_label_maps(all_rows, CLASSIFICATION_TARGET_KEYS)
    scaler_stats = compute_feature_scaler(train_rows, feature_keys=feature_keys)
    class_weights = compute_class_weights(train_rows, label_maps=label_maps, target_keys=CLASSIFICATION_TARGET_KEYS) if args.class_weighted_loss else None

    train_dataset = StructuredRowDataset(train_rows, feature_keys=feature_keys, label_maps=label_maps, scaler_stats=scaler_stats)
    val_dataset = StructuredRowDataset(val_rows, feature_keys=feature_keys, label_maps=label_maps, scaler_stats=scaler_stats)
    test_dataset = StructuredRowDataset(test_rows, feature_keys=feature_keys, label_maps=label_maps, scaler_stats=scaler_stats)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cpu")
    model = StructuredMultiHeadMLP(
        input_dim=len(feature_keys),
        hidden_dims=list(args.hidden_dims),
        classification_head_dims={key: len(label_maps[key]) for key in CLASSIFICATION_TARGET_KEYS},
        regression_heads=REGRESSION_AUX_KEYS,
        binary_aux_heads=BINARY_AUX_KEYS,
        dropout=args.dropout,
    ).to(device)

    loss_fns = {
        key: nn.CrossEntropyLoss(
            reduction="none",
            weight=(torch.tensor(class_weights[key], dtype=torch.float32, device=device) if class_weights is not None else None),
        )
        for key in CLASSIFICATION_TARGET_KEYS
    }
    bce_loss = nn.BCEWithLogitsLoss(reduction="none")
    mse_loss = nn.MSELoss(reduction="none")

    epoch_summaries: list[dict[str, float]] = []
    for epoch_index in range(args.epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            features = batch["features"].to(device)
            targets = {key: value.to(device) for key, value in batch["targets"].items()}
            binary_aux = {key: value.to(device) for key, value in batch["binary_aux"].items()}
            regression_aux = {key: value.to(device) for key, value in batch["regression_aux"].items()}
            row_weights = batch["row_weight"].to(device)
            model.zero_grad(set_to_none=True)
            outputs = model(features)

            losses = []
            for key in CLASSIFICATION_TARGET_KEYS:
                per_row = loss_fns[key](outputs[key], targets[key])
                if args.reward_weighted_imitation:
                    per_row = per_row * row_weights
                losses.append(per_row.mean())
            for key in BINARY_AUX_KEYS:
                per_row = bce_loss(outputs[key], binary_aux[key])
                if args.reward_weighted_imitation:
                    per_row = per_row * row_weights
                losses.append(0.25 * per_row.mean())
            for key in REGRESSION_AUX_KEYS:
                per_row = mse_loss(outputs[key], regression_aux[key])
                if args.reward_weighted_imitation:
                    per_row = per_row * row_weights
                losses.append(0.10 * per_row.mean())

            loss = sum(losses) / len(losses)
            loss.backward()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter -= args.learning_rate * parameter.grad
            total_loss += float(loss.item())
            batch_count += 1
        epoch_summaries.append({"epoch": epoch_index + 1, "train_loss": round(total_loss / max(1, batch_count), 4)})

    val_majority = _majority_baselines(train_rows, val_rows)
    test_majority = _majority_baselines(train_rows, test_rows)
    val_metrics = evaluate_model(model, val_loader, device=device, label_maps=label_maps, majority_baselines=val_majority)
    test_metrics = evaluate_model(model, test_loader, device=device, label_maps=label_maps, majority_baselines=test_majority)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(feature_keys),
            "hidden_dims": list(args.hidden_dims),
            "classification_head_dims": {key: len(label_maps[key]) for key in CLASSIFICATION_TARGET_KEYS},
            "regression_heads": REGRESSION_AUX_KEYS,
            "binary_aux_heads": BINARY_AUX_KEYS,
            "dropout": args.dropout,
            "reward_weighted_imitation": args.reward_weighted_imitation,
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "feature_keys.json").write_text(json.dumps(feature_keys, indent=2), encoding="utf-8")
    (args.output_dir / "label_maps.json").write_text(json.dumps(label_maps, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "scaler_stats.json").write_text(json.dumps(scaler_stats, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "class_weights.json").write_text(json.dumps(class_weights, indent=2, sort_keys=True), encoding="utf-8")
    write_confusion_artifacts(args.output_dir, split_name="validation", metrics=val_metrics)
    write_confusion_artifacts(args.output_dir, split_name="test", metrics=test_metrics)

    comparison = {
        "v2_1_weighted_mlp": json.loads(Path("results/v2_1/iid/feature_mlp/metrics.json").read_text(encoding="utf-8"))["test"],
        "v2_1_sequence_gru": json.loads(Path("results/v2_1/iid/sequence_gru/len_full/metrics.json").read_text(encoding="utf-8"))["test"],
        "v2_1_hybrid_mlp_gru": json.loads(Path("results/v2_1/iid/hybrid_mlp_gru/len_full/metrics.json").read_text(encoding="utf-8"))["test"],
        "structured_mlp": test_metrics,
    }

    metrics = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "hidden_dims": list(args.hidden_dims),
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "class_weighted_loss": args.class_weighted_loss,
            "reward_weighted_imitation": args.reward_weighted_imitation,
        },
        "rows": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "episodes": {
            "train": count_unique_episodes(train_rows),
            "val": count_unique_episodes(val_rows),
            "test": count_unique_episodes(test_rows),
        },
        "class_distribution": {
            "train": summarize_target_class_distribution(train_rows, target_keys=CLASSIFICATION_TARGET_KEYS),
            "test": summarize_target_class_distribution(test_rows, target_keys=CLASSIFICATION_TARGET_KEYS),
        },
        "epoch_summaries": epoch_summaries,
        "validation": val_metrics,
        "test": test_metrics,
        "comparison": comparison,
        "manifest": manifest,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    metrics = train_model(args)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "mean_macro_f1": metrics["test"]["mean_macro_f1"],
                "mean_weighted_f1": metrics["test"]["mean_weighted_f1"],
                "action_package_macro_f1": metrics["test"]["per_head"]["action_package"]["macro_f1"],
                "memory_gate_macro_f1": metrics["test"]["per_head"]["memory_gate"]["macro_f1"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
