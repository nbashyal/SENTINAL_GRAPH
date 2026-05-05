"""Pure-PyTorch runtime-safe local-global graph-control model and training helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


EDGE_ACTIONS = ["decrease", "preserve", "increase"]
EDGE_LABEL_MAP = {label: index for index, label in enumerate(EDGE_ACTIONS)}
NODE_ACTIONS = ["dampen", "preserve", "amplify", "quarantine"]
NODE_LABEL_MAP = {label: index for index, label in enumerate(NODE_ACTIONS)}
GRAPH_ACTIONS = ["preserve", "amplify_productive", "dampen_harmful", "rebalance", "quarantine_outlier"]
GRAPH_LABEL_MAP = {label: index for index, label in enumerate(GRAPH_ACTIONS)}

FORBIDDEN_INPUT_FIELDS = {
    "graph_level_topology_action_label",
    "node_delta_labels",
    "edge_delta_labels",
    "continuous_node_deltas",
    "continuous_edge_deltas",
    "next_node_weights",
    "next_edge_weights",
    "final_answer_correct",
    "liveness_failure",
    "control_utility_score",
    "outcome_bucket",
    "episode_success_score",
}
FORBIDDEN_INPUT_SUBSTRINGS = (
    "reason_label",
    "influence_update",
    "topology_action",
    "final_answer",
    "control_utility",
    "outcome",
    "episode_success",
    "oracle_",
)

FEATURE_MODE_RULES: dict[str, dict[str, Any]] = {
    "full_runtime_safe_features": {
        "node_exact": set(),
        "edge_exact": set(),
        "node_substrings": [],
        "edge_substrings": [],
        "description": "All current runtime-safe node and edge features.",
    },
    "no_delta_history_features": {
        "node_exact": {"observed_influence_delta"},
        "edge_exact": {"observed_edge_delta"},
        "node_substrings": ["observed_delta", "influence_delta", "weight_delta", "previous_weight_delta", "previous_influence_delta"],
        "edge_substrings": ["observed_delta", "edge_delta", "weight_delta", "previous_weight_delta"],
        "description": "Remove observed/past delta-history features while keeping current and previous weights.",
    },
    "no_weight_history_features": {
        "node_exact": {
            "current_influence_weight",
            "previous_influence_weight",
            "observed_influence_delta",
            "current_outgoing_weight_sum",
            "current_incoming_weight_sum",
            "current_outgoing_share",
            "current_incoming_share",
        },
        "edge_exact": {
            "current_edge_weight",
            "previous_edge_weight",
            "observed_edge_delta",
        },
        "node_substrings": ["current_weight", "previous_weight", "influence_weight", "node_weight", "weight_delta"],
        "edge_substrings": ["current_weight", "previous_weight", "edge_weight", "weight_delta"],
        "description": "Remove current/previous weight and weight-history features.",
    },
    "no_risk_summary_features": {
        "node_exact": {
            "false_consensus_risk",
            "memory_write_risk",
            "confidence",
        },
        "edge_exact": {
            "relation_confidence",
        },
        "node_substrings": [],
        "edge_substrings": [],
        "description": "Remove high-level risk/summary shortcut features.",
    },
}


@dataclass
class LocalGlobalBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    node_batch: torch.Tensor
    edge_batch: torch.Tensor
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


class LocalGlobalGraphDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise ValueError("LocalGlobalGraphDataset requires at least one record")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_local_global_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No local-global records found at {path}")
    return records


def _round_nested(values: Any, *, decimals: int = 3) -> Any:
    if isinstance(values, list):
        return [_round_nested(value, decimals=decimals) for value in values]
    if isinstance(values, float):
        return round(values, decimals)
    return values


def compute_record_signature(
    record: dict[str, Any],
    *,
    rounded: bool = False,
    include_labels: bool = False,
    decimals: int = 3,
) -> str:
    node_features = _round_nested(record["node_features"], decimals=decimals) if rounded else record["node_features"]
    edge_features = _round_nested(record["edge_features"], decimals=decimals) if rounded else record["edge_features"]
    payload: dict[str, Any] = {
        "edge_index": record["edge_index"],
        "node_features": node_features,
        "edge_features": edge_features,
    }
    if include_labels:
        payload["edge_labels"] = record["local_labels"]["edge_delta_labels"]
        payload["node_labels"] = record["local_labels"]["node_delta_labels"]
        payload["graph_label"] = record["graph_level_topology_action_label"]
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def attach_signatures(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attached = []
    for record in records:
        updated = dict(record)
        updated["exact_input_signature"] = compute_record_signature(record, rounded=False, include_labels=False)
        updated["rounded_input_signature"] = compute_record_signature(record, rounded=True, include_labels=False)
        updated["exact_input_label_signature"] = compute_record_signature(record, rounded=False, include_labels=True)
        updated["rounded_input_label_signature"] = compute_record_signature(record, rounded=True, include_labels=True)
        attached.append(updated)
    return attached


def leakage_check_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    offending_node: list[str] = []
    offending_edge: list[str] = []
    for record in records[:10]:
        for name in record.get("node_feature_names", []):
            lowered = str(name).lower()
            if lowered in FORBIDDEN_INPUT_FIELDS or any(token in lowered for token in FORBIDDEN_INPUT_SUBSTRINGS):
                offending_node.append(str(name))
        for name in record.get("edge_feature_names", []):
            lowered = str(name).lower()
            if lowered in FORBIDDEN_INPUT_FIELDS or any(token in lowered for token in FORBIDDEN_INPUT_SUBSTRINGS):
                offending_edge.append(str(name))
    return {
        "passed": not offending_node and not offending_edge,
        "offending_node_feature_names": sorted(set(offending_node)),
        "offending_edge_feature_names": sorted(set(offending_edge)),
        "forbidden_input_fields": sorted(FORBIDDEN_INPUT_FIELDS),
        "forbidden_input_substrings": list(FORBIDDEN_INPUT_SUBSTRINGS),
    }


def split_records_by_trajectory(
    records: list[dict[str, Any]],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["trajectory_id"])].append(record)
    trajectory_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(trajectory_ids)
    total = len(trajectory_ids)
    train_cut = int(total * train_ratio)
    val_cut = train_cut + int(total * val_ratio)
    split_ids = {
        "train": trajectory_ids[:train_cut],
        "val": trajectory_ids[train_cut:val_cut],
        "test": trajectory_ids[val_cut:],
    }
    splits = {name: [record for tid in ids for record in grouped[tid]] for name, ids in split_ids.items()}
    metadata = {
        "seed": seed,
        "trajectory_counts": {split: len(ids) for split, ids in split_ids.items()},
        "graph_counts": {split: len(items) for split, items in splits.items()},
        "trajectory_id_overlap": {
            "train_val": len(set(split_ids["train"]) & set(split_ids["val"])),
            "train_test": len(set(split_ids["train"]) & set(split_ids["test"])),
            "val_test": len(set(split_ids["val"]) & set(split_ids["test"])),
        },
    }
    return splits, metadata


def split_records_by_signature(
    records: list[dict[str, Any]],
    *,
    signature_key: str = "rounded_input_signature",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        signature = str(record[signature_key])
        grouped[signature].append(record)
    signature_ids = sorted(grouped)
    rng = random.Random(seed)
    rng.shuffle(signature_ids)
    total = len(signature_ids)
    train_cut = int(total * train_ratio)
    val_cut = train_cut + int(total * val_ratio)
    split_ids = {
        "train": signature_ids[:train_cut],
        "val": signature_ids[train_cut:val_cut],
        "test": signature_ids[val_cut:],
    }
    splits = {name: [record for sig in ids for record in grouped[sig]] for name, ids in split_ids.items()}
    metadata = {
        "seed": seed,
        "signature_key": signature_key,
        "signature_group_counts": {split: len(ids) for split, ids in split_ids.items()},
        "graph_counts": {split: len(items) for split, items in splits.items()},
        "signature_overlap": {
            "train_val": len(set(split_ids["train"]) & set(split_ids["val"])),
            "train_test": len(set(split_ids["train"]) & set(split_ids["test"])),
            "val_test": len(set(split_ids["val"]) & set(split_ids["test"])),
        },
        "trajectory_overlap": {
            "train_val": len({record["trajectory_id"] for record in splits["train"]} & {record["trajectory_id"] for record in splits["val"]}),
            "train_test": len({record["trajectory_id"] for record in splits["train"]} & {record["trajectory_id"] for record in splits["test"]}),
            "val_test": len({record["trajectory_id"] for record in splits["val"]} & {record["trajectory_id"] for record in splits["test"]}),
        },
    }
    return splits, metadata


def build_signature_audit(
    records: list[dict[str, Any]],
    *,
    old_split_seed: int = 42,
) -> dict[str, Any]:
    attached = attach_signatures(records)
    exact_counts = Counter(record["exact_input_signature"] for record in attached)
    rounded_counts = Counter(record["rounded_input_signature"] for record in attached)
    exact_label_counts = Counter(record["exact_input_label_signature"] for record in attached)
    rounded_label_counts = Counter(record["rounded_input_label_signature"] for record in attached)
    trajectory_splits, _ = split_records_by_trajectory(attached, seed=old_split_seed)
    overlap = {}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap[f"{a}_{b}_rounded_signature_overlap"] = len(
            {record["rounded_input_signature"] for record in trajectory_splits[a]}
            & {record["rounded_input_signature"] for record in trajectory_splits[b]}
        )
    return {
        "total_records": len(attached),
        "unique_exact_input_signatures": len(exact_counts),
        "unique_rounded_input_signatures": len(rounded_counts),
        "unique_exact_input_label_signatures": len(exact_label_counts),
        "unique_rounded_input_label_signatures": len(rounded_label_counts),
        "duplicate_group_counts": {
            "exact_input": sum(1 for count in exact_counts.values() if count > 1),
            "rounded_input": sum(1 for count in rounded_counts.values() if count > 1),
            "exact_input_label": sum(1 for count in exact_label_counts.values() if count > 1),
            "rounded_input_label": sum(1 for count in rounded_label_counts.values() if count > 1),
        },
        "largest_duplicate_group_size": {
            "exact_input": max(exact_counts.values()),
            "rounded_input": max(rounded_counts.values()),
            "exact_input_label": max(exact_label_counts.values()),
            "rounded_input_label": max(rounded_label_counts.values()),
        },
        "percent_records_in_duplicate_groups": {
            "exact_input": round(sum(count for count in exact_counts.values() if count > 1) / max(1, len(attached)), 6),
            "rounded_input": round(sum(count for count in rounded_counts.values() if count > 1) / max(1, len(attached)), 6),
            "exact_input_label": round(sum(count for count in exact_label_counts.values() if count > 1) / max(1, len(attached)), 6),
            "rounded_input_label": round(sum(count for count in rounded_label_counts.values() if count > 1) / max(1, len(attached)), 6),
        },
        "overlap_under_old_trajectory_split": overlap,
    }


def apply_feature_mode(records: list[dict[str, Any]], *, feature_mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if feature_mode not in FEATURE_MODE_RULES:
        raise ValueError(f"Unsupported feature mode: {feature_mode}")
    rules = FEATURE_MODE_RULES[feature_mode]

    def _keep(name: str, *, exact: set[str], substrings: list[str]) -> bool:
        if name in exact:
            return False
        lowered = name.lower()
        return not any(token in lowered for token in substrings)

    filtered_records: list[dict[str, Any]] = []
    removed_node_features: list[str] = []
    removed_edge_features: list[str] = []
    for record in records:
        node_keep_indices = [
            index
            for index, name in enumerate(record["node_feature_names"])
            if _keep(name, exact=rules["node_exact"], substrings=rules["node_substrings"])
        ]
        edge_keep_indices = [
            index
            for index, name in enumerate(record["edge_feature_names"])
            if _keep(name, exact=rules["edge_exact"], substrings=rules["edge_substrings"])
        ]
        removed_node_features.extend(
            name for index, name in enumerate(record["node_feature_names"]) if index not in node_keep_indices
        )
        removed_edge_features.extend(
            name for index, name in enumerate(record["edge_feature_names"]) if index not in edge_keep_indices
        )
        updated = dict(record)
        updated["node_feature_names"] = [record["node_feature_names"][index] for index in node_keep_indices]
        updated["edge_feature_names"] = [record["edge_feature_names"][index] for index in edge_keep_indices]
        updated["node_features"] = [[row[index] for index in node_keep_indices] for row in record["node_features"]]
        updated["edge_features"] = [[row[index] for index in edge_keep_indices] for row in record["edge_features"]]
        filtered_records.append(updated)

    metadata = {
        "feature_mode": feature_mode,
        "description": rules["description"],
        "removed_node_features": sorted(set(removed_node_features)),
        "removed_edge_features": sorted(set(removed_edge_features)),
        "retained_node_feature_names": filtered_records[0]["node_feature_names"] if filtered_records else [],
        "retained_edge_feature_names": filtered_records[0]["edge_feature_names"] if filtered_records else [],
    }
    return filtered_records, metadata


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


def collate_local_global_graphs(records: list[dict[str, Any]]) -> LocalGlobalBatch:
    node_tensors: list[torch.Tensor] = []
    edge_index_tensors: list[torch.Tensor] = []
    edge_feature_tensors: list[torch.Tensor] = []
    node_batch_tensors: list[torch.Tensor] = []
    edge_batch_tensors: list[torch.Tensor] = []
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
        node_labels = torch.tensor([NODE_LABEL_MAP[str(label)] for label in local_labels["node_delta_labels"]], dtype=torch.long)
        edge_labels = torch.tensor([EDGE_LABEL_MAP[str(label)] for label in local_labels["edge_delta_labels"]], dtype=torch.long)
        graph_label = GRAPH_LABEL_MAP[str(record["graph_level_topology_action_label"])]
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

    return LocalGlobalBatch(
        node_features=torch.cat(node_tensors, dim=0),
        edge_index=torch.cat(edge_index_tensors, dim=0).t().contiguous(),
        edge_features=torch.cat(edge_feature_tensors, dim=0),
        node_batch=torch.cat(node_batch_tensors, dim=0),
        edge_batch=torch.cat(edge_batch_tensors, dim=0),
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


class FocalLoss(nn.Module):
    def __init__(self, *, gamma: float = 2.0, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none", weight=self.class_weights)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class EdgeAwareGATLayer(nn.Module):
    def __init__(self, *, input_dim: int, hidden_dim: int, edge_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_dim % max(1, num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = max(1, num_heads)
        self.head_dim = hidden_dim // self.num_heads
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.q_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.e_proj = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.attn_vector = nn.Parameter(torch.zeros(self.num_heads, self.head_dim * 3))
        self.msg_edge_proj = nn.Linear(edge_dim, hidden_dim, bias=False)
        nn.init.xavier_uniform_(self.attn_vector)
        self.residual_proj = nn.Linear(input_dim, hidden_dim, bias=False) if input_dim != hidden_dim else nn.Identity()
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        num_nodes = int(node_features.shape[0])
        num_edges = int(edge_index.shape[1])
        device = node_features.device
        q_all = self.q_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        k_all = self.k_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        v_all = self.v_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        e_all = self.e_proj(edge_features).view(num_edges, self.num_heads, self.head_dim)
        msg_e = self.msg_edge_proj(edge_features).view(num_edges, self.num_heads, self.head_dim)
        source_index = edge_index[0]
        target_index = edge_index[1]
        q_dst = q_all[target_index]
        k_src = k_all[source_index]
        v_src = v_all[source_index]
        attn_input = torch.cat([q_dst, k_src, e_all], dim=-1)
        scores = self.leaky_relu((attn_input * self.attn_vector.unsqueeze(0)).sum(dim=-1))
        attention = torch.zeros_like(scores)
        for dst in range(num_nodes):
            positions = (target_index == dst).nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            attention[positions] = torch.softmax(scores[positions], dim=0)
        weighted_messages = (attention.unsqueeze(-1) * (v_src + msg_e)).reshape(num_edges, self.hidden_dim)
        aggregated = torch.zeros((num_nodes, self.hidden_dim), dtype=node_features.dtype, device=device)
        aggregated.index_add_(0, target_index, weighted_messages)
        residual = self.residual_proj(node_features)
        updated = self.update_mlp(torch.cat([residual, aggregated], dim=-1))
        updated = self.layer_norm(residual + self.dropout(updated))
        return torch.relu(updated)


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


class RuntimeSafeLocalGlobalGAT(nn.Module):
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
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(EDGE_ACTIONS)),
        )
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(NODE_ACTIONS)),
        )
        graph_pool_dim = hidden_dim * 2
        self.graph_head = nn.Sequential(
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
            "edge_logits": self.edge_head(edge_repr),
            "node_logits": self.node_head(node_states),
            "graph_logits": self.graph_head(graph_repr),
            "success_logits": self.success_head(graph_repr),
            "liveness_logits": self.liveness_head(graph_repr),
            "utility_pred": self.utility_head(graph_repr).squeeze(-1),
        }


class SimpleAdamW:
    """Minimal AdamW optimizer to avoid environment-specific torch.optim import issues."""

    def __init__(self, params, *, lr: float = 1e-3, weight_decay: float = 1e-4, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> None:
        self.params = [param for param in params if param.requires_grad]
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.state = {
            id(param): {
                "step": 0,
                "exp_avg": torch.zeros_like(param),
                "exp_avg_sq": torch.zeros_like(param),
            }
            for param in self.params
        }

    def zero_grad(self) -> None:
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for param in self.params:
            if param.grad is None:
                continue
            grad = param.grad
            state = self.state[id(param)]
            state["step"] += 1
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            exp_avg.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            bias_correction1 = 1.0 - self.beta1 ** state["step"]
            bias_correction2 = 1.0 - self.beta2 ** state["step"]
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)
            step_size = self.lr / bias_correction1
            if self.weight_decay:
                param.mul_(1.0 - self.lr * self.weight_decay)
            param.addcdiv_(exp_avg, denom, value=-step_size)

    def state_dict(self) -> dict[str, Any]:
        serialized = {
            str(param_id): {
                "step": state["step"],
                "exp_avg": state["exp_avg"].clone(),
                "exp_avg_sq": state["exp_avg_sq"].clone(),
            }
            for param_id, state in self.state.items()
        }
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "betas": [self.beta1, self.beta2],
            "eps": self.eps,
            "state": serialized,
        }


def _compute_class_weights(counts: Counter[str], label_map: dict[str, int]) -> torch.Tensor:
    total = sum(counts.values())
    class_count = max(1, len(label_map))
    weights = []
    for label, index in sorted(label_map.items(), key=lambda item: item[1]):
        support = counts.get(label, 0)
        weights.append(0.0 if support == 0 else total / (class_count * support))
    return torch.tensor(weights, dtype=torch.float32)


def build_label_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    edge_counts = Counter()
    node_counts = Counter()
    graph_counts = Counter()
    success_sources = Counter()
    liveness_sources = Counter()
    utility_sources = Counter()
    success_available = 0
    liveness_available = 0
    utility_available = 0
    for record in records:
        local_labels = record["local_labels"]
        global_labels = record["global_labels"]
        edge_counts.update(str(label) for label in local_labels["edge_delta_labels"])
        node_counts.update(str(label) for label in local_labels["node_delta_labels"])
        graph_counts[str(record["graph_level_topology_action_label"])] += 1
        _, success_mask, success_source = _derive_success_target(global_labels)
        _, liveness_mask, liveness_source = _derive_liveness_target(global_labels)
        _, utility_mask, utility_source = _derive_utility_target(global_labels)
        success_sources[success_source] += 1
        liveness_sources[liveness_source] += 1
        utility_sources[utility_source] += 1
        success_available += int(success_mask)
        liveness_available += int(liveness_mask)
        utility_available += int(utility_mask)
    return {
        "record_count": len(records),
        "edge_label_distribution": dict(sorted(edge_counts.items())),
        "node_label_distribution": dict(sorted(node_counts.items())),
        "graph_action_distribution": dict(sorted(graph_counts.items())),
        "success_label_available_count": success_available,
        "liveness_label_available_count": liveness_available,
        "utility_label_available_count": utility_available,
        "success_label_source_distribution": dict(sorted(success_sources.items())),
        "liveness_label_source_distribution": dict(sorted(liveness_sources.items())),
        "utility_label_source_distribution": dict(sorted(utility_sources.items())),
    }


def make_dataloader(records: list[dict[str, Any]], *, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = LocalGlobalGraphDataset(records)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_local_global_graphs)


def _safe_div(n: float, d: float) -> float:
    return 0.0 if d == 0 else n / d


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


def regression_report(predictions: list[float], targets: list[float]) -> dict[str, Any]:
    if not targets:
        return {"mae": None, "rmse": None, "count": 0}
    errors = [abs(p - t) for p, t in zip(predictions, targets)]
    squared = [(p - t) ** 2 for p, t in zip(predictions, targets)]
    return {
        "mae": round(sum(errors) / len(errors), 3),
        "rmse": round(math.sqrt(sum(squared) / len(squared)), 3),
        "count": len(targets),
    }


def compute_losses(
    outputs: dict[str, torch.Tensor],
    batch: LocalGlobalBatch,
    *,
    task: str,
    edge_loss_fn: nn.Module,
    node_loss_fn: nn.Module,
    graph_loss_fn: nn.Module,
    success_loss_fn: nn.Module,
    liveness_loss_fn: nn.Module,
    lambda_edge: float,
    lambda_node: float,
    lambda_graph: float,
    lambda_success: float,
    lambda_liveness: float,
    lambda_utility: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    zero = outputs["graph_logits"].sum() * 0.0
    losses: dict[str, torch.Tensor] = {
        "edge": zero,
        "node": zero,
        "graph": zero,
        "success": zero,
        "liveness": zero,
        "utility": zero,
    }
    if task in {"edge", "edge_node", "local_global"}:
        losses["edge"] = edge_loss_fn(outputs["edge_logits"], batch.edge_labels)
    if task in {"node", "edge_node", "local_global"}:
        losses["node"] = node_loss_fn(outputs["node_logits"], batch.node_labels)
    if task == "local_global":
        losses["graph"] = graph_loss_fn(outputs["graph_logits"], batch.graph_labels)
        if batch.success_mask.any():
            losses["success"] = success_loss_fn(outputs["success_logits"][batch.success_mask], batch.success_targets[batch.success_mask])
        if batch.liveness_mask.any():
            losses["liveness"] = liveness_loss_fn(outputs["liveness_logits"][batch.liveness_mask], batch.liveness_targets[batch.liveness_mask])
        if batch.utility_mask.any():
            losses["utility"] = nn.functional.smooth_l1_loss(outputs["utility_pred"][batch.utility_mask], batch.utility_targets[batch.utility_mask])
    total = (
        lambda_edge * losses["edge"]
        + lambda_node * losses["node"]
        + lambda_graph * losses["graph"]
        + lambda_success * losses["success"]
        + lambda_liveness * losses["liveness"]
        + lambda_utility * losses["utility"]
    )
    return total, {key: float(value.detach().cpu().item()) for key, value in losses.items()}


@torch.no_grad()
def evaluate_model(model: RuntimeSafeLocalGlobalGAT, loader: DataLoader, *, task: str, device: torch.device) -> dict[str, Any]:
    model.eval()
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
        batch = LocalGlobalBatch(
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
        outputs = model(batch.node_features, batch.edge_index, batch.edge_features, batch.node_batch)
        if task in {"edge", "edge_node", "local_global"}:
            edge_preds.extend(torch.argmax(outputs["edge_logits"], dim=-1).cpu().tolist())
            edge_targets.extend(batch.edge_labels.cpu().tolist())
        if task in {"node", "edge_node", "local_global"}:
            node_preds.extend(torch.argmax(outputs["node_logits"], dim=-1).cpu().tolist())
            node_targets.extend(batch.node_labels.cpu().tolist())
        if task == "local_global":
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

    metrics: dict[str, Any] = {}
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
        edge_report["majority_baseline_accuracy"] = round(max(Counter(edge_targets).values()) / len(edge_targets), 3)
        metrics["edge"] = edge_report
    if node_targets:
        node_report = multiclass_report(node_preds, node_targets, label_map=NODE_LABEL_MAP)
        preserve = node_report["per_class"]["preserve"]
        non_preserve_pred = sum(1 for label in node_preds if label != NODE_LABEL_MAP["preserve"])
        non_preserve_true = sum(1 for label in node_targets if label != NODE_LABEL_MAP["preserve"])
        non_preserve_tp = sum(1 for pred, tgt in zip(node_preds, node_targets) if pred != NODE_LABEL_MAP["preserve"] and tgt != NODE_LABEL_MAP["preserve"])
        node_report["preserve_recall"] = preserve["recall"]
        node_report["non_preserve_recall"] = round(_safe_div(non_preserve_tp, non_preserve_true), 3)
        node_report["dampen_recall"] = node_report["per_class"]["dampen"]["recall"]
        node_report["amplify_recall"] = node_report["per_class"]["amplify"]["recall"]
        node_report["quarantine_recall"] = node_report["per_class"]["quarantine"]["recall"]
        node_report["predicted_action_distribution"] = dict(sorted(Counter(NODE_ACTIONS[p] for p in node_preds).items()))
        node_report["true_action_distribution"] = dict(sorted(Counter(NODE_ACTIONS[t] for t in node_targets).items()))
        node_report["majority_baseline_accuracy"] = round(max(Counter(node_targets).values()) / len(node_targets), 3)
        metrics["node"] = node_report
    if graph_targets:
        graph_report = multiclass_report(graph_preds, graph_targets, label_map=GRAPH_LABEL_MAP)
        graph_report["predicted_action_distribution"] = dict(sorted(Counter(GRAPH_ACTIONS[p] for p in graph_preds).items()))
        graph_report["true_action_distribution"] = dict(sorted(Counter(GRAPH_ACTIONS[t] for t in graph_targets).items()))
        graph_report["majority_baseline_accuracy"] = round(max(Counter(graph_targets).values()) / len(graph_targets), 3)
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
