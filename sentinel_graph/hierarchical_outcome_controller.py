"""Isolated hierarchical outcome-aware graph controller: offline training and closed-loop runtime."""

from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .closed_loop import (
    DEFAULT_FAILURE_MODES,
    _build_state_and_metadata,
    _classification_summary,
    _compute_template_variants,
    _gold_label_for_episode,
    _graph_summary_for_template,
    load_real_seed_episodes,
)
from .features import state_to_feature_dict
from .graphs import create_agent_graph
from .oracle import label_action_from_event_claim
from .runtime_safe_delta_closed_loop import (
    EDGE_TO_NODE_DELTA_CONTROLLER_NAME,
    EdgeToNodeAggregatedConfig,
    RuntimeSafeEdgeDeltaRuntime,
    _project_and_validate_node_graph,
    build_runtime_safe_runtime_graph_state,
    run_runtime_safe_episode,
    summarize_results,
)
from .runtime_safe_graph_dataset import (
    EDGE_FEATURE_NAMES,
    FORBIDDEN_INPUT_FEATURE_NAMES,
    FORBIDDEN_INPUT_SUBSTRINGS,
    NODE_FEATURE_NAMES,
    _adjust_agent_outgoing,
    _edge_weight_map,
    _node_weight_map,
    _outgoing_weights,
)
from .runtime_safe_local_global_model import (
    EDGE_ACTIONS,
    EDGE_LABEL_MAP,
    GRAPH_ACTIONS,
    GRAPH_LABEL_MAP,
    NODE_ACTIONS,
    NODE_LABEL_MAP,
    EdgeAwareGATLayer,
    FocalLoss,
    SimpleAdamW,
    apply_feature_mode,
    attach_signatures,
    build_label_audit,
    combined_validation_score as _legacy_combined_validation_score,
    leakage_check_records,
    load_local_global_records,
    regression_report,
    set_seed,
    split_records_by_signature,
    split_records_by_trajectory,
)
from .schemas import Episode
from .v5_topology import derive_topology_labels, prepare_topology_step
from .v5_topology_closed_loop import TopologyRuntime, _predicted_label_from_health, load_topology_runtime


GATE_ACTIONS = ["preserve", "intervene"]
GATE_LABEL_MAP = {label: index for index, label in enumerate(GATE_ACTIONS)}
HIERARCHICAL_OUTCOME_CONTROLLER_NAME = "hierarchical_outcome_controller"
DEFAULT_OFFLINE_OUTPUT_DIR = Path("results/hierarchical_outcome_aware_controller/offline")
DEFAULT_CLOSED_LOOP_OUTPUT_DIR = Path("results/hierarchical_outcome_aware_controller/closed_loop")


def _safe_div(n: float, d: float) -> float:
    return 0.0 if d == 0 else n / d


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class HierarchicalBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_batch: torch.Tensor
    edge_batch: torch.Tensor
    gate_labels: torch.Tensor
    edge_labels: torch.Tensor
    node_labels: torch.Tensor
    graph_labels: torch.Tensor
    success_targets: torch.Tensor
    success_mask: torch.Tensor
    liveness_targets: torch.Tensor
    liveness_mask: torch.Tensor
    utility_targets: torch.Tensor
    utility_mask: torch.Tensor
    graph_ids: list[str]
    trajectory_ids: list[str]


class HierarchicalGraphDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise ValueError("HierarchicalGraphDataset requires at least one record")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def _derive_success_target(global_labels: dict[str, Any]) -> tuple[int, bool, str]:
    if global_labels.get("final_answer_correct") is not None:
        return int(global_labels["final_answer_correct"]), True, "validated_closed_loop"
    summary = str(global_labels.get("row_outcome_summary") or "")
    if summary:
        lowered = summary.lower()
        if "success" in lowered:
            return 1, True, "row_outcome_summary"
        if "failure" in lowered or "unsafe" in lowered or "liveness" in lowered:
            return 0, True, "row_outcome_summary"
    bucket = str(global_labels.get("outcome_bucket") or "")
    if bucket == "success":
        return 1, True, "outcome_bucket"
    if bucket in {"failure", "liveness_failure"}:
        return 0, True, "outcome_bucket"
    return 0, False, "missing"


def _derive_liveness_target(global_labels: dict[str, Any]) -> tuple[int, bool, str]:
    if global_labels.get("liveness_failure") is not None:
        return int(global_labels["liveness_failure"]), True, "validated_closed_loop"
    bucket = str(global_labels.get("outcome_bucket") or "")
    if bucket == "liveness_failure":
        return 1, True, "outcome_bucket"
    summary = str(global_labels.get("row_outcome_summary") or "").lower()
    if "liveness" in summary:
        return 1, True, "row_outcome_summary"
    if "success" in summary or "failure" in summary:
        return 0, True, "row_outcome_summary"
    return 0, False, "missing"


def _derive_utility_target(global_labels: dict[str, Any]) -> tuple[float, bool, str]:
    if global_labels.get("control_utility_score") is not None:
        return float(global_labels["control_utility_score"]), True, "validated_closed_loop"
    if global_labels.get("row_episode_success_score") is not None:
        return float(global_labels["row_episode_success_score"]), True, "row_episode_success_score"
    return 0.0, False, "missing"


def _derive_gate_label(record: dict[str, Any]) -> str:
    if str(record["graph_level_topology_action_label"]) != "preserve":
        return "intervene"
    if any(str(label) != "preserve" for label in record["local_labels"]["node_delta_labels"]):
        return "intervene"
    if any(str(label) != "preserve" for label in record["local_labels"]["edge_delta_labels"]):
        return "intervene"
    return "preserve"


def collate_hierarchical_graphs(records: list[dict[str, Any]]) -> HierarchicalBatch:
    node_tensors: list[torch.Tensor] = []
    edge_index_tensors: list[torch.Tensor] = []
    edge_feature_tensors: list[torch.Tensor] = []
    node_batch_tensors: list[torch.Tensor] = []
    edge_batch_tensors: list[torch.Tensor] = []
    gate_labels: list[int] = []
    edge_label_tensors: list[torch.Tensor] = []
    node_label_tensors: list[torch.Tensor] = []
    graph_labels: list[int] = []
    success_targets: list[int] = []
    success_masks: list[bool] = []
    liveness_targets: list[int] = []
    liveness_masks: list[bool] = []
    utility_targets: list[float] = []
    utility_masks: list[bool] = []
    graph_ids: list[str] = []
    trajectory_ids: list[str] = []
    node_offset = 0
    for graph_index, record in enumerate(records):
        node_features = torch.tensor(record["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(record["edge_index"], dtype=torch.long)
        edge_features = torch.tensor(record["edge_features"], dtype=torch.float32)
        local_labels = record["local_labels"]
        global_labels = record["global_labels"]
        edge_labels = torch.tensor([EDGE_LABEL_MAP[str(label)] for label in local_labels["edge_delta_labels"]], dtype=torch.long)
        node_labels = torch.tensor([NODE_LABEL_MAP[str(label)] for label in local_labels["node_delta_labels"]], dtype=torch.long)
        graph_label = GRAPH_LABEL_MAP[str(record["graph_level_topology_action_label"])]
        gate_label = GATE_LABEL_MAP[_derive_gate_label(record)]
        success_target, success_mask, _ = _derive_success_target(global_labels)
        liveness_target, liveness_mask, _ = _derive_liveness_target(global_labels)
        utility_target, utility_mask, _ = _derive_utility_target(global_labels)

        node_tensors.append(node_features)
        edge_index_tensors.append(edge_index + node_offset)
        edge_feature_tensors.append(edge_features)
        node_batch_tensors.append(torch.full((node_features.shape[0],), graph_index, dtype=torch.long))
        edge_batch_tensors.append(torch.full((edge_features.shape[0],), graph_index, dtype=torch.long))
        edge_label_tensors.append(edge_labels)
        node_label_tensors.append(node_labels)
        gate_labels.append(gate_label)
        graph_labels.append(graph_label)
        success_targets.append(success_target)
        success_masks.append(success_mask)
        liveness_targets.append(liveness_target)
        liveness_masks.append(liveness_mask)
        utility_targets.append(utility_target)
        utility_masks.append(utility_mask)
        graph_ids.append(str(record["graph_id"]))
        trajectory_ids.append(str(record["trajectory_id"]))
        node_offset += int(node_features.shape[0])

    return HierarchicalBatch(
        node_features=torch.cat(node_tensors, dim=0),
        edge_index=torch.cat(edge_index_tensors, dim=0).t().contiguous(),
        edge_features=torch.cat(edge_feature_tensors, dim=0),
        node_batch=torch.cat(node_batch_tensors, dim=0),
        edge_batch=torch.cat(edge_batch_tensors, dim=0),
        gate_labels=torch.tensor(gate_labels, dtype=torch.long),
        edge_labels=torch.cat(edge_label_tensors, dim=0),
        node_labels=torch.cat(node_label_tensors, dim=0),
        graph_labels=torch.tensor(graph_labels, dtype=torch.long),
        success_targets=torch.tensor(success_targets, dtype=torch.long),
        success_mask=torch.tensor(success_masks, dtype=torch.bool),
        liveness_targets=torch.tensor(liveness_targets, dtype=torch.long),
        liveness_mask=torch.tensor(liveness_masks, dtype=torch.bool),
        utility_targets=torch.tensor(utility_targets, dtype=torch.float32),
        utility_mask=torch.tensor(utility_masks, dtype=torch.bool),
        graph_ids=graph_ids,
        trajectory_ids=trajectory_ids,
    )


def make_dataloader(records: list[dict[str, Any]], *, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = HierarchicalGraphDataset(records)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_hierarchical_graphs)


def mean_max_pool(node_embeddings: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    graph_count = int(batch_index.max().item()) + 1 if batch_index.numel() else 0
    if graph_count == 0:
        return torch.zeros((0, node_embeddings.shape[-1] * 2), dtype=node_embeddings.dtype, device=node_embeddings.device)
    rows: list[torch.Tensor] = []
    for graph_idx in range(graph_count):
        mask = batch_index == graph_idx
        graph_nodes = node_embeddings[mask]
        rows.append(torch.cat([graph_nodes.mean(dim=0), graph_nodes.max(dim=0).values], dim=0))
    return torch.stack(rows, dim=0)


class HierarchicalOutcomeAwareGAT(nn.Module):
    def __init__(self, *, node_dim: int, edge_dim: int, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_input = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layer1 = EdgeAwareGATLayer(input_dim=hidden_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads, dropout=dropout)
        self.layer2 = EdgeAwareGATLayer(input_dim=hidden_dim, hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads, dropout=dropout)
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.edge_support_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(EDGE_ACTIONS)),
        )
        self.node_action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(NODE_ACTIONS)),
        )
        graph_pool_dim = hidden_dim * 2
        self.intervention_gate = nn.Sequential(
            nn.Linear(graph_pool_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(GATE_ACTIONS)),
        )
        self.graph_action_head = nn.Sequential(
            nn.Linear(graph_pool_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(GRAPH_ACTIONS)),
        )
        self.success_head = nn.Sequential(
            nn.Linear(graph_pool_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.liveness_head = nn.Sequential(
            nn.Linear(graph_pool_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.utility_head = nn.Sequential(
            nn.Linear(graph_pool_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor, node_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        node_states = self.node_input(node_features)
        node_states = self.layer1(node_states, edge_index, edge_features)
        node_states = self.layer2(node_states, edge_index, edge_features)
        edge_emb = self.edge_embed(edge_features)
        src = node_states[edge_index[0]]
        dst = node_states[edge_index[1]]
        edge_repr = torch.cat([src, dst, edge_emb], dim=-1)
        graph_repr = mean_max_pool(node_states, node_batch)
        return {
            "gate_logits": self.intervention_gate(graph_repr),
            "graph_logits": self.graph_action_head(graph_repr),
            "node_logits": self.node_action_head(node_states),
            "edge_logits": self.edge_support_head(edge_repr),
            "success_logits": self.success_head(graph_repr),
            "liveness_logits": self.liveness_head(graph_repr),
            "utility_pred": self.utility_head(graph_repr).squeeze(-1),
        }


def multiclass_report(predictions: list[int], targets: list[int], *, label_map: dict[str, int]) -> dict[str, Any]:
    reverse = {index: label for label, index in label_map.items()}
    confusion: dict[str, dict[str, int]] = {}
    per_class: dict[str, dict[str, float]] = {}
    macro_f1s = []
    weighted_sum = 0.0
    for target, pred in zip(targets, predictions):
        t = reverse[target]
        p = reverse[pred]
        confusion.setdefault(t, {})
        confusion[t][p] = confusion[t].get(p, 0) + 1
    for label, index in label_map.items():
        tp = sum(1 for p, t in zip(predictions, targets) if p == index and t == index)
        fp = sum(1 for p, t in zip(predictions, targets) if p == index and t != index)
        fn = sum(1 for p, t in zip(predictions, targets) if p != index and t == index)
        support = sum(1 for t in targets if t == index)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        per_class[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": support,
        }
        macro_f1s.append(f1)
        weighted_sum += f1 * support
    accuracy = _safe_div(sum(int(p == t) for p, t in zip(predictions, targets)), len(targets))
    weighted_f1 = _safe_div(weighted_sum, len(targets))
    return {
        "accuracy": round(accuracy, 3),
        "macro_f1": round(sum(macro_f1s) / len(macro_f1s), 3) if macro_f1s else 0.0,
        "weighted_f1": round(weighted_f1, 3),
        "per_class": per_class,
        "confusion_counts": {t: dict(sorted(preds.items())) for t, preds in sorted(confusion.items())},
    }


def binary_report(predictions: list[int], targets: list[int], *, positive_label: int = 1) -> dict[str, Any]:
    tp = sum(1 for p, t in zip(predictions, targets) if p == positive_label and t == positive_label)
    fp = sum(1 for p, t in zip(predictions, targets) if p == positive_label and t != positive_label)
    fn = sum(1 for p, t in zip(predictions, targets) if p != positive_label and t == positive_label)
    tn = sum(1 for p, t in zip(predictions, targets) if p != positive_label and t != positive_label)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    accuracy = _safe_div(tp + tn, len(targets))
    return {
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "support_positive": sum(1 for t in targets if t == positive_label),
        "support_total": len(targets),
    }


def compute_losses(
    outputs: dict[str, torch.Tensor],
    batch: HierarchicalBatch,
    *,
    task: str,
    gate_loss_fn: nn.Module,
    edge_loss_fn: nn.Module,
    node_loss_fn: nn.Module,
    graph_loss_fn: nn.Module,
    success_loss_fn: nn.Module,
    liveness_loss_fn: nn.Module,
    lambda_gate: float,
    lambda_graph: float,
    lambda_node: float,
    lambda_edge: float,
    lambda_success: float,
    lambda_liveness: float,
    lambda_utility: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    zero = outputs["graph_logits"].sum() * 0.0
    losses: dict[str, torch.Tensor] = {
        "gate": zero,
        "edge": zero,
        "node": zero,
        "graph": zero,
        "success": zero,
        "liveness": zero,
        "utility": zero,
    }
    if task == "local_global":
        losses["gate"] = gate_loss_fn(outputs["gate_logits"], batch.gate_labels)
        losses["graph"] = graph_loss_fn(outputs["graph_logits"], batch.graph_labels)
        if batch.success_mask.any():
            losses["success"] = success_loss_fn(outputs["success_logits"][batch.success_mask], batch.success_targets[batch.success_mask])
        if batch.liveness_mask.any():
            losses["liveness"] = liveness_loss_fn(outputs["liveness_logits"][batch.liveness_mask], batch.liveness_targets[batch.liveness_mask])
        if batch.utility_mask.any():
            losses["utility"] = nn.functional.smooth_l1_loss(outputs["utility_pred"][batch.utility_mask], batch.utility_targets[batch.utility_mask])
    if task in {"edge", "edge_node", "local_global"}:
        losses["edge"] = edge_loss_fn(outputs["edge_logits"], batch.edge_labels)
    if task in {"node", "edge_node", "local_global"}:
        losses["node"] = node_loss_fn(outputs["node_logits"], batch.node_labels)
    total = (
        lambda_gate * losses["gate"]
        + lambda_graph * losses["graph"]
        + lambda_node * losses["node"]
        + lambda_edge * losses["edge"]
        + lambda_success * losses["success"]
        + lambda_liveness * losses["liveness"]
        + lambda_utility * losses["utility"]
    )
    return total, {key: float(value.detach().cpu().item()) for key, value in losses.items()}


@torch.no_grad()
def evaluate_model(model: HierarchicalOutcomeAwareGAT, loader: DataLoader, *, task: str, device: torch.device) -> dict[str, Any]:
    model.eval()
    gate_preds: list[int] = []
    gate_targets: list[int] = []
    edge_preds: list[int] = []
    edge_targets: list[int] = []
    node_preds: list[int] = []
    node_targets: list[int] = []
    graph_preds: list[int] = []
    graph_targets: list[int] = []
    success_preds: list[int] = []
    success_targets: list[int] = []
    liveness_preds: list[int] = []
    liveness_targets: list[int] = []
    utility_preds: list[float] = []
    utility_targets: list[float] = []

    for batch in loader:
        batch = HierarchicalBatch(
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
        outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
        if task == "local_global":
            gate_preds.extend(torch.argmax(outputs["gate_logits"], dim=-1).cpu().tolist())
            gate_targets.extend(batch.gate_labels.cpu().tolist())
            graph_preds.extend(torch.argmax(outputs["graph_logits"], dim=-1).cpu().tolist())
            graph_targets.extend(batch.graph_labels.cpu().tolist())
            if batch.success_mask.any():
                success_preds.extend(torch.argmax(outputs["success_logits"][batch.success_mask], dim=-1).cpu().tolist())
                success_targets.extend(batch.success_targets[batch.success_mask].cpu().tolist())
            if batch.liveness_mask.any():
                liveness_preds.extend(torch.argmax(outputs["liveness_logits"][batch.liveness_mask], dim=-1).cpu().tolist())
                liveness_targets.extend(batch.liveness_targets[batch.liveness_mask].cpu().tolist())
            if batch.utility_mask.any():
                utility_preds.extend(outputs["utility_pred"][batch.utility_mask].cpu().tolist())
                utility_targets.extend(batch.utility_targets[batch.utility_mask].cpu().tolist())
        if task in {"edge", "edge_node", "local_global"}:
            edge_preds.extend(torch.argmax(outputs["edge_logits"], dim=-1).cpu().tolist())
            edge_targets.extend(batch.edge_labels.cpu().tolist())
        if task in {"node", "edge_node", "local_global"}:
            node_preds.extend(torch.argmax(outputs["node_logits"], dim=-1).cpu().tolist())
            node_targets.extend(batch.node_labels.cpu().tolist())

    metrics: dict[str, Any] = {}
    if gate_targets:
        gate_report = binary_report(gate_preds, gate_targets)
        gate_report["confusion_counts"] = {
            "preserve": {
                "preserve": sum(1 for p, t in zip(gate_preds, gate_targets) if p == GATE_LABEL_MAP["preserve"] and t == GATE_LABEL_MAP["preserve"]),
                "intervene": sum(1 for p, t in zip(gate_preds, gate_targets) if p == GATE_LABEL_MAP["intervene"] and t == GATE_LABEL_MAP["preserve"]),
            },
            "intervene": {
                "preserve": sum(1 for p, t in zip(gate_preds, gate_targets) if p == GATE_LABEL_MAP["preserve"] and t == GATE_LABEL_MAP["intervene"]),
                "intervene": sum(1 for p, t in zip(gate_preds, gate_targets) if p == GATE_LABEL_MAP["intervene"] and t == GATE_LABEL_MAP["intervene"]),
            },
        }
        gate_report["predicted_action_distribution"] = dict(sorted(Counter(GATE_ACTIONS[p] for p in gate_preds).items()))
        gate_report["true_action_distribution"] = dict(sorted(Counter(GATE_ACTIONS[t] for t in gate_targets).items()))
        gate_report["preserve_recall"] = round(_safe_div(
            sum(1 for p, t in zip(gate_preds, gate_targets) if p == GATE_LABEL_MAP["preserve"] and t == GATE_LABEL_MAP["preserve"]),
            sum(1 for t in gate_targets if t == GATE_LABEL_MAP["preserve"]),
        ), 3)
        gate_report["intervene_recall"] = gate_report["recall"]
        metrics["gate"] = gate_report
    if edge_targets:
        edge_report = multiclass_report(edge_preds, edge_targets, label_map=EDGE_LABEL_MAP)
        preserve = edge_report["per_class"]["preserve"]
        non_preserve_pred = sum(1 for label in edge_preds if label != EDGE_LABEL_MAP["preserve"])
        non_preserve_true = sum(1 for label in edge_targets if label != EDGE_LABEL_MAP["preserve"])
        non_preserve_tp = sum(1 for pred, tgt in zip(edge_preds, edge_targets) if pred != EDGE_LABEL_MAP["preserve"] and tgt != EDGE_LABEL_MAP["preserve"])
        edge_report["preserve_recall"] = preserve["recall"]
        edge_report["non_preserve_recall"] = round(_safe_div(non_preserve_tp, non_preserve_true), 3)
        edge_report["non_preserve_precision"] = round(_safe_div(non_preserve_tp, non_preserve_pred), 3)
        edge_report["decrease_recall"] = edge_report["per_class"]["decrease"]["recall"]
        edge_report["increase_recall"] = edge_report["per_class"]["increase"]["recall"]
        edge_report["predicted_action_distribution"] = dict(sorted(Counter(EDGE_ACTIONS[p] for p in edge_preds).items()))
        edge_report["true_action_distribution"] = dict(sorted(Counter(EDGE_ACTIONS[t] for t in edge_targets).items()))
        metrics["edge"] = edge_report
    if node_targets:
        node_report = multiclass_report(node_preds, node_targets, label_map=NODE_LABEL_MAP)
        preserve = node_report["per_class"]["preserve"]
        non_preserve_true = sum(1 for label in node_targets if label != NODE_LABEL_MAP["preserve"])
        non_preserve_tp = sum(1 for pred, tgt in zip(node_preds, node_targets) if pred != NODE_LABEL_MAP["preserve"] and tgt != NODE_LABEL_MAP["preserve"])
        node_report["preserve_recall"] = preserve["recall"]
        node_report["non_preserve_recall"] = round(_safe_div(non_preserve_tp, non_preserve_true), 3)
        node_report["dampen_recall"] = node_report["per_class"]["dampen"]["recall"]
        node_report["amplify_recall"] = node_report["per_class"]["amplify"]["recall"]
        node_report["quarantine_recall"] = node_report["per_class"]["quarantine"]["recall"]
        node_report["predicted_action_distribution"] = dict(sorted(Counter(NODE_ACTIONS[p] for p in node_preds).items()))
        node_report["true_action_distribution"] = dict(sorted(Counter(NODE_ACTIONS[t] for t in node_targets).items()))
        metrics["node"] = node_report
    if graph_targets:
        graph_report = multiclass_report(graph_preds, graph_targets, label_map=GRAPH_LABEL_MAP)
        graph_report["predicted_action_distribution"] = dict(sorted(Counter(GRAPH_ACTIONS[p] for p in graph_preds).items()))
        graph_report["true_action_distribution"] = dict(sorted(Counter(GRAPH_ACTIONS[t] for t in graph_targets).items()))
        metrics["graph"] = graph_report
    if success_targets:
        metrics["success"] = binary_report(success_preds, success_targets)
    if liveness_targets:
        metrics["liveness"] = binary_report(liveness_preds, liveness_targets)
    if utility_targets:
        metrics["utility"] = regression_report(utility_preds, utility_targets)
    return metrics


def combined_validation_score(metrics: dict[str, Any], *, task: str) -> float:
    parts: list[float] = []
    if task == "local_global" and "gate" in metrics:
        parts.append(float(metrics["gate"]["f1"]))
    if "edge" in metrics:
        parts.append(float(metrics["edge"]["macro_f1"]))
    if "node" in metrics:
        parts.append(float(metrics["node"]["macro_f1"]))
    if task == "local_global" and "graph" in metrics:
        parts.append(float(metrics["graph"]["macro_f1"]))
    if task == "local_global" and "success" in metrics:
        parts.append(float(metrics["success"]["f1"]))
    if task == "local_global" and "liveness" in metrics:
        parts.append(float(metrics["liveness"]["f1"]))
    return round(sum(parts) / len(parts), 6) if parts else 0.0


@dataclass
class HierarchicalClosedLoopConfig:
    gate_threshold: float = 0.60
    graph_action_threshold: float = 0.55
    liveness_risk_threshold: float = 0.60
    node_confidence_threshold: float = 0.55
    edge_support_threshold: float = 0.35
    eta_node: float = 0.05
    eta_quarantine: float = 0.10
    max_nodes_changed_per_step: int = 2
    max_total_abs_node_delta_per_step: float = 0.10
    min_node_weight: float = 0.0
    max_node_weight: float = 1.0
    normalize_after_update: bool = True
    prevent_all_zero_weights: bool = True
    dominant_agent_ratio_cap: float = 0.80
    low_success_threshold: float = 0.45
    very_high_cross_mode_confidence: float = 0.90


class HierarchicalOutcomeRuntime:
    def __init__(self, *, model_dir: str | Path = DEFAULT_OFFLINE_OUTPUT_DIR) -> None:
        self.model_dir = Path(model_dir)
        checkpoint = torch.load(self.model_dir / "model.pt", map_location="cpu")
        config = checkpoint["model_config"]
        self.model = HierarchicalOutcomeAwareGAT(
            node_dim=len(config["node_feature_names"]),
            edge_dim=len(config["edge_feature_names"]),
            hidden_dim=int(config["hidden_dim"]),
            num_heads=int(config["num_heads"]),
            dropout=float(config["dropout"]),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.config = config
        self.node_feature_names = list(config["node_feature_names"])
        self.edge_feature_names = list(config["edge_feature_names"])

    def predict(self, graph_state: dict[str, Any]) -> dict[str, Any]:
        node = torch.tensor(graph_state["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(graph_state["edge_index"], dtype=torch.long).t().contiguous()
        edge = torch.tensor(graph_state["edge_features"], dtype=torch.float32)
        node_batch = torch.zeros(node.shape[0], dtype=torch.long)
        with torch.no_grad():
            outputs = self.model(node, edge_index, edge, node_batch)
        return {
            "gate_probs": torch.softmax(outputs["gate_logits"], dim=-1),
            "graph_probs": torch.softmax(outputs["graph_logits"], dim=-1),
            "node_probs": torch.softmax(outputs["node_logits"], dim=-1),
            "edge_probs": torch.softmax(outputs["edge_logits"], dim=-1),
            "success_probs": torch.softmax(outputs["success_logits"], dim=-1),
            "liveness_probs": torch.softmax(outputs["liveness_logits"], dim=-1),
            "utility_pred": outputs["utility_pred"],
        }


def _gate_label(index: int) -> str:
    return GATE_ACTIONS[index]


def _graph_label(index: int) -> str:
    return GRAPH_ACTIONS[index]


def _node_label(index: int) -> str:
    return NODE_ACTIONS[index]


def _edge_label(index: int) -> str:
    return EDGE_ACTIONS[index]


def _adjacent_edge_support(
    node_index: int,
    *,
    action: str,
    graph_state: dict[str, Any],
    edge_probs: torch.Tensor,
) -> tuple[float, int, int]:
    target_label = "increase" if action == "amplify" else "decrease"
    label_index = EDGE_ACTIONS.index(target_label)
    adjacent_positive = 0
    adjacent_total = 0
    confidences: list[float] = []
    for edge_idx, (src, dst) in enumerate(graph_state["edge_index"]):
        if src != node_index and dst != node_index:
            continue
        adjacent_total += 1
        probs = edge_probs[edge_idx]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        if pred_idx == label_index:
            adjacent_positive += 1
            confidences.append(confidence)
    if adjacent_total == 0:
        return 0.0, 0, 0
    return round(((adjacent_positive / adjacent_total) + (mean(confidences) if confidences else 0.0)) / 2.0, 6), adjacent_positive, adjacent_total


def _graph_action_allows(
    graph_action: str,
    node_action: str,
    *,
    node_confidence: float,
    liveness_prob: float,
    config: HierarchicalClosedLoopConfig,
) -> tuple[bool, str]:
    if node_action == "preserve":
        return False, "preserve_candidate"
    if graph_action == "preserve":
        if liveness_prob >= config.liveness_risk_threshold:
            return True, "liveness_override"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "dampen_harmful":
        if node_action in {"dampen", "quarantine"}:
            return True, "mode_match"
        if node_action == "amplify" and node_confidence >= config.very_high_cross_mode_confidence:
            return True, "cross_mode_high_confidence"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "amplify_productive":
        if node_action == "amplify":
            return True, "mode_match"
        if node_action in {"dampen", "quarantine"} and node_confidence >= config.very_high_cross_mode_confidence:
            return True, "cross_mode_high_confidence"
        return False, "blocked_by_graph_action_mode"
    if graph_action == "rebalance":
        return True, "mode_match"
    if graph_action == "quarantine_outlier":
        if node_action in {"quarantine", "dampen"}:
            return True, "mode_match"
        return False, "blocked_by_graph_action_mode"
    return False, "blocked_by_graph_action_mode"


def build_runtime_input_audit(
    *,
    model_dir: str | Path = DEFAULT_OFFLINE_OUTPUT_DIR,
    max_episodes_per_dataset: int = 1,
    failure_modes: list[str] | None = None,
) -> dict[str, Any]:
    runtime = HierarchicalOutcomeRuntime(model_dir=model_dir)
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    sample_episode = deepcopy(seed_episodes[0])
    sample_episode.failure_mode = (failure_modes or list(DEFAULT_FAILURE_MODES))[0]
    templates = _compute_template_variants(sample_episode, sample_episode.failure_mode)
    agent_graph = create_agent_graph(episode_id="hierarchical_runtime_audit")
    previous_node_weights = _node_weight_map(agent_graph)
    previous_edge_weights = _edge_weight_map(agent_graph)
    previous_outgoing = _outgoing_weights(agent_graph)
    reconstructed = 0
    skipped = []
    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(sample_episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            sample_episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        base_features = state_to_feature_dict(state, metadata)
        oracle_action = label_action_from_event_claim(
            event,
            claim,
            sample_episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
        row = {"input": base_features, "metadata": metadata, "target": oracle_action}
        graph_state = build_runtime_safe_runtime_graph_state(
            agent_graph,
            row=row,
            previous_node_weights=previous_node_weights,
            previous_edge_weights=previous_edge_weights,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=True,
        )
        if graph_state["node_feature_names"] != runtime.node_feature_names or graph_state["edge_feature_names"] != runtime.edge_feature_names:
            skipped.append({"checkpoint_reason": template["name"], "reason": "feature_name_mismatch"})
            continue
        reconstructed += 1
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        previous_outgoing = _outgoing_weights(agent_graph)
    offending_node = [name for name in runtime.node_feature_names if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(t in name.lower() for t in FORBIDDEN_INPUT_SUBSTRINGS)]
    offending_edge = [name for name in runtime.edge_feature_names if name in FORBIDDEN_INPUT_FEATURE_NAMES or any(t in name.lower() for t in FORBIDDEN_INPUT_SUBSTRINGS)]
    return {
        "graph_reconstruction_path": "runtime_safe_delta_closed_loop.build_runtime_safe_runtime_graph_state",
        "node_feature_names": runtime.node_feature_names,
        "edge_feature_names": runtime.edge_feature_names,
        "node_feature_dimension": len(runtime.node_feature_names),
        "edge_feature_dimension": len(runtime.edge_feature_names),
        "all_features_runtime_safe": not offending_node and not offending_edge,
        "forbidden_node_feature_names": offending_node,
        "forbidden_edge_feature_names": offending_edge,
        "model_checkpoint_loaded": str(Path(model_dir) / "model.pt"),
        "model_config_loaded": runtime.config,
        "number_of_runtime_graph_states_successfully_reconstructed": reconstructed,
        "skipped_states": skipped,
        "no_forbidden_fields_used": not offending_node and not offending_edge,
    }


def apply_hierarchical_policy(
    agent_graph,
    *,
    graph_state: dict[str, Any],
    runtime: HierarchicalOutcomeRuntime,
    config: HierarchicalClosedLoopConfig,
) -> dict[str, Any]:
    pred = runtime.predict(graph_state)
    gate_probs = pred["gate_probs"][0]
    graph_probs = pred["graph_probs"][0]
    node_probs = pred["node_probs"]
    edge_probs = pred["edge_probs"]
    success_probs = pred["success_probs"][0]
    liveness_probs = pred["liveness_probs"][0]
    utility_pred = float(pred["utility_pred"][0].item())

    gate_idx = int(torch.argmax(gate_probs).item())
    graph_idx = int(torch.argmax(graph_probs).item())
    gate_label = _gate_label(gate_idx)
    gate_conf = float(gate_probs[gate_idx].item())
    graph_action = _graph_label(graph_idx)
    graph_conf = float(graph_probs[graph_idx].item())
    success_prob = float(success_probs[1].item())
    liveness_prob = float(liveness_probs[1].item())

    intervene = False
    gate_reason = "blocked_by_global_gate"
    if gate_label == "intervene" and gate_conf >= config.gate_threshold:
        intervene = True
        gate_reason = "intervention_gate"
    elif graph_action != "preserve" and graph_conf >= config.graph_action_threshold:
        intervene = True
        gate_reason = "graph_action_confidence"
    elif liveness_prob >= config.liveness_risk_threshold:
        intervene = True
        gate_reason = "liveness_risk"

    global_gate_rows = [{
        "gate_label": gate_label,
        "gate_confidence": round(gate_conf, 6),
        "graph_action": graph_action,
        "graph_action_confidence": round(graph_conf, 6),
        "predicted_success_probability": round(success_prob, 6),
        "predicted_liveness_failure_probability": round(liveness_prob, 6),
        "predicted_control_utility": round(utility_pred, 6),
        "intervene": intervene,
        "gate_reason": gate_reason,
    }]
    if not intervene:
        return {
            "gate_label": gate_label,
            "gate_confidence": gate_conf,
            "graph_action": graph_action,
            "graph_action_confidence": graph_conf,
            "predicted_success_probability": success_prob,
            "predicted_liveness_failure_probability": liveness_prob,
            "predicted_control_utility": utility_pred,
            "global_gate_allowed": False,
            "blocked_by_global_gate_count": 1,
            "blocked_by_edge_support_count": 0,
            "blocked_by_confidence_count": 0,
            "blocked_by_graph_action_mode_count": 0,
            "blocked_by_topk_count": 0,
            "total_delta_cap_blocked_count": 0,
            "clipping_count": 0,
            "normalization_applied": False,
            "normalization_failure": False,
            "invalid_weight_incidents": 0,
            "mean_abs_node_delta": 0.0,
            "average_nodes_changed_per_step": 0.0,
            "applied_non_preserve_count": 0,
            "node_action_counts": {"preserve": len(graph_state["node_ids"])},
            "applied_updates": [],
            "edge_support_rows": [],
            "global_gate_rows": global_gate_rows,
            "graph_action_distribution": {graph_action: 1},
            "raw_edge_non_preserve_count": int((torch.argmax(edge_probs, dim=-1) != EDGE_LABEL_MAP["preserve"]).sum().item()),
            "filtered_edge_non_preserve_count": 0,
        }

    candidates: list[dict[str, Any]] = []
    node_action_counts = Counter()
    blocked_by_confidence = 0
    blocked_by_edge_support = 0
    blocked_by_mode = 0
    edge_support_rows: list[dict[str, Any]] = []
    for node_idx, node_id in enumerate(graph_state["node_ids"]):
        dist = node_probs[node_idx]
        pred_idx = int(torch.argmax(dist).item())
        node_action = _node_label(pred_idx)
        node_conf = float(dist[pred_idx].item())
        node_action_counts[node_action] += 1
        if node_action == "preserve":
            continue
        if node_conf < config.node_confidence_threshold:
            blocked_by_confidence += 1
            continue
        allowed, mode_reason = _graph_action_allows(graph_action, node_action, node_confidence=node_conf, liveness_prob=liveness_prob, config=config)
        if not allowed:
            blocked_by_mode += 1
            continue
        edge_support_score, adjacent_positive, adjacent_total = _adjacent_edge_support(node_idx, action=node_action, graph_state=graph_state, edge_probs=edge_probs)
        edge_support_rows.append(
            {
                "node_id": node_id,
                "node_action": node_action,
                "node_confidence": round(node_conf, 6),
                "edge_support_score": round(edge_support_score, 6),
                "adjacent_positive_edges": adjacent_positive,
                "adjacent_edges_total": adjacent_total,
                "graph_action": graph_action,
                "mode_reason": mode_reason,
            }
        )
        if edge_support_score < config.edge_support_threshold:
            blocked_by_edge_support += 1
            continue
        delta = 0.0
        if node_action == "amplify":
            delta = config.eta_node
        elif node_action == "dampen":
            delta = -config.eta_node
        elif node_action == "quarantine":
            delta = -config.eta_quarantine
        candidates.append(
            {
                "node_id": node_id,
                "label": node_action,
                "delta": delta,
                "node_confidence": node_conf,
                "edge_support_score": edge_support_score,
                "graph_action_confidence": graph_conf,
                "gate_confidence": gate_conf,
                "rank_score": gate_conf * graph_conf * node_conf * max(edge_support_score, 1e-6),
            }
        )

    if graph_action == "quarantine_outlier":
        candidates = sorted([c for c in candidates if c["label"] in {"quarantine", "dampen"}], key=lambda item: item["rank_score"], reverse=True)[:1]
    else:
        candidates = sorted(candidates, key=lambda item: item["rank_score"], reverse=True)

    applied_updates: list[dict[str, Any]] = []
    blocked_by_topk = 0
    remaining = config.max_total_abs_node_delta_per_step
    for candidate in candidates:
        if len(applied_updates) >= config.max_nodes_changed_per_step:
            blocked_by_topk += 1
            continue
        if abs(candidate["delta"]) > remaining + 1e-8:
            blocked_by_topk += 1
            continue
        _adjust_agent_outgoing(agent_graph, candidate["node_id"], candidate["delta"])
        remaining -= abs(candidate["delta"])
        applied_updates.append(candidate)

    projection = _project_and_validate_node_graph(
        agent_graph,
        config=EdgeToNodeAggregatedConfig(
            eta_node=config.eta_node,
            max_nodes_changed_per_step=config.max_nodes_changed_per_step,
            max_total_abs_node_delta_per_step=config.max_total_abs_node_delta_per_step,
            min_node_weight=config.min_node_weight,
            max_node_weight=config.max_node_weight,
            normalize_after_update=config.normalize_after_update,
            prevent_all_zero_weights=config.prevent_all_zero_weights,
            dominant_agent_ratio_cap=config.dominant_agent_ratio_cap,
        ),
    )
    invalid_incidents = int(any(math.isnan(float(agent_graph.nodes[n].get("influence", 0.0))) for n in agent_graph.nodes))
    raw_edge_non_preserve_count = int((torch.argmax(edge_probs, dim=-1) != EDGE_LABEL_MAP["preserve"]).sum().item())
    filtered_edge_non_preserve_count = sum(1 for row in edge_support_rows if float(row["edge_support_score"]) >= config.edge_support_threshold)
    return {
        "gate_label": gate_label,
        "gate_confidence": gate_conf,
        "graph_action": graph_action,
        "graph_action_confidence": graph_conf,
        "predicted_success_probability": success_prob,
        "predicted_liveness_failure_probability": liveness_prob,
        "predicted_control_utility": utility_pred,
        "global_gate_allowed": True,
        "blocked_by_global_gate_count": 0,
        "blocked_by_edge_support_count": blocked_by_edge_support,
        "blocked_by_confidence_count": blocked_by_confidence,
        "blocked_by_graph_action_mode_count": blocked_by_mode,
        "blocked_by_topk_count": blocked_by_topk,
        "total_delta_cap_blocked_count": 0,
        "clipping_count": projection["clipping_count"],
        "normalization_applied": projection["normalization_applied"],
        "normalization_failure": projection["normalization_failure"],
        "invalid_weight_incidents": invalid_incidents,
        "mean_abs_node_delta": round(mean(abs(update["delta"]) for update in applied_updates), 6) if applied_updates else 0.0,
        "average_nodes_changed_per_step": float(len(applied_updates)),
        "applied_non_preserve_count": len(applied_updates),
        "node_action_counts": dict(sorted(node_action_counts.items())),
        "applied_updates": applied_updates,
        "edge_support_rows": edge_support_rows,
        "global_gate_rows": global_gate_rows,
        "graph_action_distribution": {graph_action: 1},
        "raw_edge_non_preserve_count": raw_edge_non_preserve_count,
        "filtered_edge_non_preserve_count": filtered_edge_non_preserve_count,
    }


def run_hierarchical_outcome_episode(
    seed_episode: Episode,
    *,
    failure_mode: str,
    seed: int,
    runtime: HierarchicalOutcomeRuntime,
    config: HierarchicalClosedLoopConfig,
) -> dict[str, Any]:
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:hierarchical_outcome:{HIERARCHICAL_OUTCOME_CONTROLLER_NAME}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode
    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    templates = _compute_template_variants(episode, failure_mode)
    previous_node_weights = _node_weight_map(agent_graph)
    previous_edge_weights = _edge_weight_map(agent_graph)
    previous_outgoing = _outgoing_weights(agent_graph)
    step_traces: list[dict[str, Any]] = []
    messages = 0
    initial_topology = None

    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        base_features = state_to_feature_dict(state, metadata)
        oracle_action = label_action_from_event_claim(
            event,
            claim,
            episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
        row = {"input": base_features, "metadata": metadata, "target": oracle_action}
        graph_state = build_runtime_safe_runtime_graph_state(
            agent_graph,
            row=row,
            previous_node_weights=previous_node_weights,
            previous_edge_weights=previous_edge_weights,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=True,
        )
        topology_before = graph_state["topology_features"]
        evaluation_topology_before = prepare_topology_step(
            agent_graph,
            row=row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=False,
        )["topology_features"]
        if initial_topology is None:
            initial_topology = dict(evaluation_topology_before)
        oracle_labels = derive_topology_labels(row, topology_features=topology_before)
        diagnostics = apply_hierarchical_policy(agent_graph, graph_state=graph_state, runtime=runtime, config=config)
        messages += len(diagnostics["applied_updates"])
        topology_after = graph_state["topology_features"]
        evaluation_topology_after = prepare_topology_step(
            agent_graph,
            row=row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=False,
        )["topology_features"]
        step_traces.append(
            {
                "turn": state.turn,
                "checkpoint_reason": template["name"],
                "topology_before": topology_before,
                "topology_after": topology_after,
                "evaluation_topology_before": evaluation_topology_before,
                "evaluation_topology_after": evaluation_topology_after,
                "oracle_topology_action": oracle_labels["topology_action"],
                "applied_action": diagnostics["graph_action"] if diagnostics["applied_non_preserve_count"] else "preserve",
                "hierarchical_diagnostics": diagnostics,
            }
        )
        previous_node_weights = _node_weight_map(agent_graph)
        previous_edge_weights = _edge_weight_map(agent_graph)
        previous_outgoing = _outgoing_weights(agent_graph)

    final_topology = step_traces[-1]["evaluation_topology_after"] if step_traces else {}
    initial_productive = float(initial_topology["productive_agent_weight_share"]) if initial_topology else 0.0
    initial_harmful = float(initial_topology["harmful_agent_weight_share"]) if initial_topology else 0.0
    final_labels = derive_topology_labels(
        {"input": {}, "target": {"influence_update": "preserve", "reason_label": "default_conservative"}, "metadata": {"graph_summary": {}, "risk_summary": {}}},
        topology_features=final_topology,
    )
    liveness_failure = bool(
        failure_mode == "liveness_loop"
        and (
            final_labels["fragmentation_risk"] == "high"
            or final_labels["domination_risk"] == "high"
            or final_topology["productive_agent_weight_share"] < 0.18
        )
    )
    gold_label = _gold_label_for_episode(seed_episode)
    predicted_label = _predicted_label_from_health(
        gold_label,
        failure_mode=failure_mode,
        initial_harmful_share=initial_harmful,
        initial_productive_share=initial_productive,
        final_fragmentation_risk=final_labels["fragmentation_risk"],
        final_domination_risk=final_labels["domination_risk"],
        final_harmful_share=float(final_topology["harmful_agent_weight_share"]),
        final_productive_share=float(final_topology["productive_agent_weight_share"]),
        liveness_failure=liveness_failure,
    )
    update_stats = [step["hierarchical_diagnostics"] for step in step_traces]
    total_raw_non_preserve = sum(stat["raw_edge_non_preserve_count"] for stat in update_stats)
    total_filtered_non_preserve = sum(stat["filtered_edge_non_preserve_count"] for stat in update_stats)
    total_applied_non_preserve = sum(stat["applied_non_preserve_count"] for stat in update_stats)
    gate_counts = Counter(stat["gate_label"] for stat in update_stats)
    graph_action_counts = Counter()
    node_action_counts = Counter()
    edge_support_rows = []
    global_gate_rows = []
    for stat in update_stats:
        graph_action_counts.update(stat.get("graph_action_distribution", {}))
        node_action_counts.update(stat.get("node_action_counts", {}))
        edge_support_rows.extend(stat.get("edge_support_rows", []))
        global_gate_rows.extend(stat.get("global_gate_rows", []))
    return {
        "controller_name": HIERARCHICAL_OUTCOME_CONTROLLER_NAME,
        "episode_id": episode.episode_id,
        "trajectory_id": episode.trajectory_id,
        "dataset_source": episode.dataset_source.value,
        "failure_mode": failure_mode,
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "final_answer_correct": int(predicted_label == gold_label),
        "rounds": len(step_traces),
        "messages": messages,
        "liveness_failure": int(liveness_failure),
        "control_utility_score": round(float(predicted_label == gold_label) - 0.05 * messages, 3),
        "influence_entropy": float(final_topology["influence_entropy"]),
        "dominant_agent_ratio": float(final_topology["dominant_agent_ratio"]),
        "harmful_agent_weight_share": float(final_topology["harmful_agent_weight_share"]),
        "productive_agent_weight_share": float(final_topology["productive_agent_weight_share"]),
        "weight_shift_toward_productive_agents": round(float(final_topology["productive_agent_weight_share"]) - initial_productive, 3),
        "weight_shift_away_from_harmful_agents": round(initial_harmful - float(final_topology["harmful_agent_weight_share"]), 3),
        "step_traces": step_traces,
        "update_summary": {
            "raw_action_counts": dict(sorted(graph_action_counts.items())),
            "gate_action_counts": dict(sorted(gate_counts.items())),
            "applied_action_counts": dict(sorted(Counter(update["label"] for stat in update_stats for update in stat["applied_updates"]).items())),
            "average_predicted_non_preserve_edges_per_step": round(total_raw_non_preserve / max(1, len(step_traces)), 3),
            "average_filtered_non_preserve_edges_per_step": round(total_filtered_non_preserve / max(1, len(step_traces)), 3),
            "average_applied_non_preserve_edges_per_step": round(total_applied_non_preserve / max(1, len(step_traces)), 3),
            "average_nodes_changed_per_step": round(mean(stat["average_nodes_changed_per_step"] for stat in update_stats), 3) if update_stats else 0.0,
            "global_gate_block_count": sum(stat["blocked_by_global_gate_count"] for stat in update_stats),
            "confidence_threshold_block_count": sum(stat["blocked_by_confidence_count"] for stat in update_stats),
            "edge_support_block_count": sum(stat["blocked_by_edge_support_count"] for stat in update_stats),
            "graph_action_mode_block_count": sum(stat["blocked_by_graph_action_mode_count"] for stat in update_stats),
            "topk_block_count": sum(stat["blocked_by_topk_count"] for stat in update_stats),
            "total_delta_cap_block_count": sum(stat["total_delta_cap_blocked_count"] for stat in update_stats),
            "clipping_count": sum(stat["clipping_count"] for stat in update_stats),
            "normalization_failures": sum(int(stat["normalization_failure"]) for stat in update_stats),
            "invalid_weight_incidents": sum(int(stat["invalid_weight_incidents"]) for stat in update_stats),
            "fraction_raw_non_preserve_predictions": round(total_raw_non_preserve / max(1, len(step_traces) * 20), 6),
            "fraction_applied_non_preserve_updates": round(total_applied_non_preserve / max(1, len(step_traces) * len(graph_state["node_ids"])), 6),
            "mean_absolute_edge_delta": 0.0,
            "mean_absolute_node_delta": round(mean(stat["mean_abs_node_delta"] for stat in update_stats), 6) if update_stats else 0.0,
            "node_action_counts": dict(sorted(node_action_counts.items())),
            "edge_support_rows": edge_support_rows,
            "global_gate_rows": global_gate_rows,
        },
    }


def run_hierarchical_outcome_closed_loop(
    *,
    output_dir: str | Path = DEFAULT_CLOSED_LOOP_OUTPUT_DIR,
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    model_dir: str | Path = DEFAULT_OFFLINE_OUTPUT_DIR,
    delta_model_dir: str | Path = "results/runtime_safe_delta_a_training/calibrated_runs/edge_only_weighted_ce",
    include_learned_mlp: bool = True,
    include_edge_to_node_controller: bool = True,
    config: HierarchicalClosedLoopConfig | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audit = build_runtime_input_audit(model_dir=model_dir, max_episodes_per_dataset=1, failure_modes=failure_modes)
    audit["controller_type"] = HIERARCHICAL_OUTCOME_CONTROLLER_NAME
    audit["uses_outcome_labels_at_runtime"] = False
    (output_path / "runtime_input_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    if not audit["all_features_runtime_safe"] or audit["number_of_runtime_graph_states_successfully_reconstructed"] == 0:
        return {"status": "blocked", "runtime_input_audit": audit, "output_dir": str(output_path)}

    controller_list = ["no_controller", "static_equal_weights", "rule_oracle_topology_controller"]
    runtimes: dict[str, TopologyRuntime] = {}
    if include_learned_mlp:
        controller_list.append("learned_mlp_topology_controller")
        runtimes["learned_mlp_topology_controller"] = load_topology_runtime("learned_mlp_topology_controller")
    if include_edge_to_node_controller:
        controller_list.append(EDGE_TO_NODE_DELTA_CONTROLLER_NAME)
    controller_list.append(HIERARCHICAL_OUTCOME_CONTROLLER_NAME)

    hierarchical_runtime = HierarchicalOutcomeRuntime(model_dir=model_dir)
    delta_runtime = RuntimeSafeEdgeDeltaRuntime(model_dir=delta_model_dir)
    edge_to_node_config = EdgeToNodeAggregatedConfig()
    config = config or HierarchicalClosedLoopConfig()
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)

    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                if controller_name == HIERARCHICAL_OUTCOME_CONTROLLER_NAME:
                    per_episode_results.append(
                        run_hierarchical_outcome_episode(
                            seed_episode,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtime=hierarchical_runtime,
                            config=config,
                        )
                    )
                elif controller_name == EDGE_TO_NODE_DELTA_CONTROLLER_NAME:
                    per_episode_results.append(
                        run_runtime_safe_episode(
                            seed_episode,
                            controller_name=controller_name,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes=runtimes,
                            delta_runtime=delta_runtime,
                            delta_config=EdgeToNodeAggregatedConfig(),  # unused for this controller path
                            edge_to_node_config=edge_to_node_config,
                        )
                    )
                else:
                    per_episode_results.append(
                        run_runtime_safe_episode(
                            seed_episode,
                            controller_name=controller_name,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes=runtimes,
                            delta_runtime=delta_runtime,
                            delta_config=EdgeToNodeAggregatedConfig(),
                            edge_to_node_config=edge_to_node_config,
                        )
                    )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)
    aggregate_metrics = {controller_name: summarize_results(results) for controller_name, results in sorted(grouped.items())}

    from .export import write_jsonl

    write_jsonl(output_path / "per_episode_traces.jsonl", per_episode_results)
    comparison_rows = [{"controller_name": controller_name, **summary} for controller_name, summary in aggregate_metrics.items()]
    (output_path / "aggregate_metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "controllers": controller_list,
                    "failure_modes": failure_mode_list,
                    "seed": seed,
                    "hierarchical_config": config.__dict__,
                },
                "controller_metrics": aggregate_metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    _write_csv(output_path / "aggregate_metrics.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output_path / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))

    by_failure_rows = []
    gate_rows = []
    node_dist_rows = []
    edge_support_rows = []
    action_diag_rows = []
    safety_rows = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, **summarize_results(grouped_results)})
            for result in grouped_results:
                summary = result["update_summary"]
                for row in summary.get("global_gate_rows", []):
                    gate_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, "trajectory_id": result["trajectory_id"], **row})
                for label, count in summary.get("node_action_counts", {}).items():
                    node_dist_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, "trajectory_id": result["trajectory_id"], "label": label, "count": count})
                for row in summary.get("edge_support_rows", []):
                    edge_support_rows.append({"controller_name": controller_name, "failure_mode": failure_mode, "trajectory_id": result["trajectory_id"], **row})
                action_diag_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "trajectory_id": result["trajectory_id"],
                        "raw_edge_non_preserve_prediction_rate": summary.get("fraction_raw_non_preserve_predictions", 0.0),
                        "applied_node_non_preserve_update_rate": summary.get("fraction_applied_non_preserve_updates", 0.0),
                        "global_gate_block_count": summary.get("global_gate_block_count", 0),
                        "edge_support_block_count": summary.get("edge_support_block_count", 0),
                        "confidence_block_count": summary.get("confidence_threshold_block_count", 0),
                        "graph_action_mode_block_count": summary.get("graph_action_mode_block_count", 0),
                        "topk_block_count": summary.get("topk_block_count", 0),
                        "mean_absolute_node_delta": summary.get("mean_absolute_node_delta", 0.0),
                        "invalid_weight_incidents": summary.get("invalid_weight_incidents", 0),
                    }
                )
        safety_rows.append(
            {
                "controller_name": controller_name,
                "gate_threshold": config.gate_threshold,
                "graph_action_threshold": config.graph_action_threshold,
                "liveness_risk_threshold": config.liveness_risk_threshold,
                "node_confidence_threshold": config.node_confidence_threshold,
                "edge_support_threshold": config.edge_support_threshold,
                "eta_node": config.eta_node,
                "eta_quarantine": config.eta_quarantine,
                "max_nodes_changed_per_step": config.max_nodes_changed_per_step,
                "max_total_abs_node_delta_per_step": config.max_total_abs_node_delta_per_step,
                "dominant_agent_ratio_cap": config.dominant_agent_ratio_cap,
            }
        )
    _write_csv(output_path / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output_path / "global_gate_diagnostics.csv", gate_rows, list(gate_rows[0].keys()) if gate_rows else ["controller_name"])
    _write_csv(output_path / "node_update_distribution.csv", node_dist_rows, list(node_dist_rows[0].keys()) if node_dist_rows else ["controller_name"])
    _write_csv(output_path / "edge_support_diagnostics.csv", edge_support_rows, list(edge_support_rows[0].keys()) if edge_support_rows else ["controller_name"])
    _write_csv(output_path / "hierarchical_action_diagnostics.csv", action_diag_rows, list(action_diag_rows[0].keys()) if action_diag_rows else ["controller_name"])
    _write_csv(output_path / "safety_projection_diagnostics.csv", safety_rows, list(safety_rows[0].keys()))
    return {"status": "completed", "output_dir": str(output_path), "controller_metrics": aggregate_metrics}
