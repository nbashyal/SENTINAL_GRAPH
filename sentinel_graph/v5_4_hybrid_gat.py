"""Isolated pure-PyTorch hybrid GAT plus engineered-feature offline probe."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from .export import read_jsonl
from .modeling.dataset import compute_feature_scaler, standardize_feature_vector
from .modeling.vectorize import infer_feature_keys, vectorize_feature_dict
from .v5_4_custom_gat import (
    FocalLoss,
    GRAPH_ACTIONS,
    GRAPH_ACTION_LABEL_MAP,
    EdgeAwareGATLayer,
    extreme_aware_pool,
    load_raw_graph_dataset,
)
from .v5_feature_ablation import resolve_feature_mask


LEAKAGE_BLOCKLIST = {
    "episode_success_score",
}
LEAKAGE_SUBSTRINGS = (
    "final_answer",
    "control_utility",
    "outcome",
    "oracle_",
    "target_",
)


def hybrid_join_key(*, trajectory_id: str, timestep: int, dataset: str, failure_mode: str) -> str:
    return f"{trajectory_id}::{int(timestep)}::{dataset}::{failure_mode}"


def graph_record_join_key(record: dict[str, Any]) -> str:
    return hybrid_join_key(
        trajectory_id=str(record["trajectory_id"]),
        timestep=int(record["timestep"]),
        dataset=str(record["dataset"]),
        failure_mode=str(record["failure_mode"]),
    )


def row_join_key(row: dict[str, Any]) -> str:
    metadata = row.get("metadata", {})
    dataset = metadata.get("dataset_source", metadata.get("dataset", "unknown"))
    return hybrid_join_key(
        trajectory_id=str(metadata["trajectory_id"]),
        timestep=int(metadata.get("timestep", metadata.get("turn", 0))),
        dataset=str(dataset),
        failure_mode=str(metadata.get("failure_mode", "unknown")),
    )


def load_aligned_topology_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No aligned topology rows found at {path}")
    return rows


def filter_engineered_feature_keys(rows: list[dict[str, Any]], *, mask_name: str = "full_v5_1_features") -> list[str]:
    feature_keys = resolve_feature_mask(infer_feature_keys(rows), mask_name)
    filtered = [
        key
        for key in feature_keys
        if key not in LEAKAGE_BLOCKLIST and not any(substring in key for substring in LEAKAGE_SUBSTRINGS)
    ]
    if not filtered:
        raise ValueError("Leakage filtering removed all engineered features")
    return filtered


def build_feature_join_audit(
    graph_payload: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    graph_key_map: dict[str, dict[str, Any]] = {}
    row_key_map: dict[str, dict[str, Any]] = {}
    graph_group_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_group_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    duplicate_graph_keys: list[str] = []
    duplicate_row_keys: list[str] = []
    total_graph_objects = 0

    for split_name in ["train", "val", "test"]:
        for record in graph_payload[split_name]:
            total_graph_objects += 1
            key = graph_record_join_key(record)
            graph_group_map[key].append(record)
            if key in graph_key_map:
                duplicate_graph_keys.append(key)
            else:
                graph_key_map[key] = record

    for row in rows:
        key = row_join_key(row)
        row_group_map[key].append(row)
        if key in row_key_map:
            duplicate_row_keys.append(key)
        else:
            row_key_map[key] = row

    graph_keys = set(graph_group_map)
    row_keys = set(row_group_map)
    matched_keys = sorted(graph_keys & row_keys)
    unmatched_graph_keys = sorted(graph_keys - row_keys)
    unmatched_row_keys = sorted(row_keys - graph_keys)
    mismatched_duplicate_group_sizes = sorted(
        key
        for key in matched_keys
        if len(graph_group_map[key]) != len(row_group_map[key])
    )
    successful_joins = sum(min(len(graph_group_map[key]), len(row_group_map[key])) for key in matched_keys)
    audit = {
        "total_graph_objects_loaded": total_graph_objects,
        "total_aligned_rows_loaded": len(rows),
        "successful_joins": successful_joins,
        "unmatched_graph_objects": sum(len(graph_group_map[key]) for key in unmatched_graph_keys),
        "unmatched_rows": sum(len(row_group_map[key]) for key in unmatched_row_keys),
        "duplicate_graph_join_keys": sorted(set(duplicate_graph_keys)),
        "duplicate_row_join_keys": sorted(set(duplicate_row_keys)),
        "mismatched_duplicate_group_sizes": mismatched_duplicate_group_sizes,
        "occurrence_tiebreak_applied": bool(duplicate_graph_keys or duplicate_row_keys),
        "final_training_examples_after_join": successful_joins,
        "match_rate_vs_graphs": round(successful_joins / max(1, total_graph_objects), 3),
        "match_rate_vs_rows": round(successful_joins / max(1, len(rows)), 3),
    }
    return audit, graph_group_map, row_group_map


def build_joined_splits(
    graph_payload: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    audit, graph_group_map, row_group_map = build_feature_join_audit(graph_payload, rows)
    if audit["mismatched_duplicate_group_sizes"]:
        raise ValueError("Hybrid join group sizes do not match between graphs and rows")
    if audit["match_rate_vs_graphs"] < 0.95:
        raise ValueError(
            f"Hybrid join is suspiciously incomplete: only {audit['successful_joins']} / {audit['total_graph_objects_loaded']} graph states matched"
        )

    joined_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_positions: dict[str, int] = defaultdict(int)
    for split_name in ["train", "val", "test"]:
        for graph_record in graph_payload[split_name]:
            key = graph_record_join_key(graph_record)
            row_group = row_group_map.get(key)
            if not row_group:
                continue
            occurrence_index = seen_positions[key]
            if occurrence_index >= len(row_group):
                continue
            row = row_group[occurrence_index]
            seen_positions[key] += 1
            joined_splits[split_name].append(
                {
                    "join_key": f"{key}::occurrence:{occurrence_index}",
                    "graph_record": graph_record,
                    "row": row,
                }
            )
    return audit, joined_splits


@dataclass
class HybridGraphBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    batch_index: torch.Tensor
    engineered_features: torch.Tensor
    labels: torch.Tensor
    graph_ids: list[str]


class HybridGraphDataset(Dataset):
    def __init__(
        self,
        joined_records: list[dict[str, Any]],
        *,
        engineered_feature_keys: list[str],
        scaler_stats: dict[str, dict[str, float]] | None = None,
    ) -> None:
        if not joined_records:
            raise ValueError("HybridGraphDataset requires at least one joined record")
        self.records = joined_records
        self.engineered_feature_keys = engineered_feature_keys
        self.scaler_stats = scaler_stats

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.records[index]
        graph_record = item["graph_record"]
        row = item["row"]
        feature_vector = vectorize_feature_dict(row["input"], self.engineered_feature_keys)
        feature_vector = standardize_feature_vector(
            feature_vector,
            feature_keys=self.engineered_feature_keys,
            scaler_stats=self.scaler_stats,
        )
        return {
            "join_key": item["join_key"],
            "node_features": torch.tensor(graph_record["node_features"], dtype=torch.float32),
            "edge_index": torch.tensor(graph_record["edge_index"], dtype=torch.long),
            "edge_features": torch.tensor(graph_record["edge_features"], dtype=torch.float32),
            "engineered_features": torch.tensor(feature_vector, dtype=torch.float32),
            "label": GRAPH_ACTION_LABEL_MAP[str(graph_record["topology_action_label"])],
        }


def collate_hybrid_graphs(records: list[dict[str, Any]]) -> HybridGraphBatch:
    node_tensors: list[torch.Tensor] = []
    edge_index_tensors: list[torch.Tensor] = []
    edge_feature_tensors: list[torch.Tensor] = []
    batch_indices: list[torch.Tensor] = []
    engineered_tensors: list[torch.Tensor] = []
    labels: list[int] = []
    graph_ids: list[str] = []

    node_offset = 0
    for graph_index, record in enumerate(records):
        node_features = record["node_features"]
        edge_index = record["edge_index"]
        edge_features = record["edge_features"]
        node_tensors.append(node_features)
        edge_index_tensors.append(edge_index + node_offset)
        edge_feature_tensors.append(edge_features)
        batch_indices.append(torch.full((node_features.shape[0],), graph_index, dtype=torch.long))
        engineered_tensors.append(record["engineered_features"])
        labels.append(int(record["label"]))
        graph_ids.append(str(record["join_key"]))
        node_offset += int(node_features.shape[0])

    return HybridGraphBatch(
        node_features=torch.cat(node_tensors, dim=0),
        edge_index=torch.cat(edge_index_tensors, dim=0).t().contiguous(),
        edge_features=torch.cat(edge_feature_tensors, dim=0),
        batch_index=torch.cat(batch_indices, dim=0),
        engineered_features=torch.stack(engineered_tensors, dim=0),
        labels=torch.tensor(labels, dtype=torch.long),
        graph_ids=graph_ids,
    )


class HybridGATGraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        engineered_dim: int,
        hidden_dim: int = 64,
        engineered_hidden_dim: int = 64,
        num_heads: int = 4,
        num_actions: int = 5,
        dropout: float = 0.1,
        fusion: str = "concat",
    ) -> None:
        super().__init__()
        if fusion not in {"concat", "gated"}:
            raise ValueError("fusion must be 'concat' or 'gated'")
        self.hidden_dim = hidden_dim
        self.fusion = fusion
        self.input_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layer1 = EdgeAwareGATLayer(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.layer2 = EdgeAwareGATLayer(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.harmful_head = nn.Linear(hidden_dim, 1)
        self.productive_head = nn.Linear(hidden_dim, 1)
        self.outlier_head = nn.Linear(hidden_dim, 1)
        self.engineered_branch = nn.Sequential(
            nn.Linear(engineered_dim, engineered_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(engineered_hidden_dim, engineered_hidden_dim),
            nn.ReLU(),
        )
        graph_dim = hidden_dim * 5 + 3
        if fusion == "gated":
            self.graph_gate = nn.Linear(graph_dim + engineered_hidden_dim, 1)
            self.engineered_gate = nn.Linear(graph_dim + engineered_hidden_dim, 1)
            fused_dim = graph_dim + engineered_hidden_dim
        else:
            self.graph_gate = None
            self.engineered_gate = None
            fused_dim = graph_dim + engineered_hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_actions),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        batch_index: torch.Tensor,
        engineered_features: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | torch.Tensor:
        node_states = self.input_proj(node_features)
        node_states, attention1 = self.layer1(node_states, edge_index, edge_features, return_attention=True)
        node_states, attention2 = self.layer2(node_states, edge_index, edge_features, return_attention=True)
        harmful_scores = self.harmful_head(node_states).squeeze(-1)
        productive_scores = self.productive_head(node_states).squeeze(-1)
        outlier_scores = self.outlier_head(node_states).squeeze(-1)
        graph_embedding = extreme_aware_pool(
            node_states,
            batch_index,
            harmful_scores,
            productive_scores,
            outlier_scores,
        )
        engineered_embedding = self.engineered_branch(engineered_features)

        graph_gate_values = None
        engineered_gate_values = None
        if self.fusion == "gated":
            gate_input = torch.cat([graph_embedding, engineered_embedding], dim=-1)
            graph_gate_values = torch.sigmoid(self.graph_gate(gate_input))
            engineered_gate_values = torch.sigmoid(self.engineered_gate(gate_input))
            fused = torch.cat([graph_gate_values * graph_embedding, engineered_gate_values * engineered_embedding], dim=-1)
        else:
            fused = torch.cat([graph_embedding, engineered_embedding], dim=-1)

        logits = self.classifier(fused)
        if return_diagnostics:
            return logits, {
                "attention_layer1": attention1,
                "attention_layer2": attention2,
                "graph_embedding": graph_embedding,
                "engineered_embedding": engineered_embedding,
                "graph_gate": graph_gate_values,
                "engineered_gate": engineered_gate_values,
            }
        return logits
