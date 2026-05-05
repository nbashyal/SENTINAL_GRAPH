"""Pure-PyTorch message-passing GNN for the isolated V5.4 offline probe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset


GRAPH_ACTIONS = [
    "preserve",
    "amplify_productive",
    "dampen_harmful",
    "rebalance",
    "quarantine_outlier",
]
GRAPH_ACTION_LABEL_MAP = {label: index for index, label in enumerate(GRAPH_ACTIONS)}


@dataclass
class GraphBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    batch_index: torch.Tensor
    labels: torch.Tensor
    graph_ids: list[str]


class RawGraphDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise ValueError("RawGraphDataset requires at least one graph record")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def load_raw_graph_dataset(path: str | Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu")
    required = {"train", "val", "test", "node_feature_names", "edge_feature_names", "action_labels"}
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"Graph dataset at {path} is missing keys: {sorted(missing)}")
    return payload


def collate_raw_graphs(records: list[dict[str, Any]]) -> GraphBatch:
    node_tensors: list[torch.Tensor] = []
    edge_index_tensors: list[torch.Tensor] = []
    edge_feature_tensors: list[torch.Tensor] = []
    batch_indices: list[torch.Tensor] = []
    labels: list[int] = []
    graph_ids: list[str] = []

    node_offset = 0
    for graph_index, record in enumerate(records):
        node_features = torch.tensor(record["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(record["edge_index"], dtype=torch.long)
        edge_features = torch.tensor(record["edge_features"], dtype=torch.float32)
        label = GRAPH_ACTION_LABEL_MAP[str(record["topology_action_label"])]

        node_tensors.append(node_features)
        edge_index_tensors.append(edge_index + node_offset)
        edge_feature_tensors.append(edge_features)
        batch_indices.append(torch.full((node_features.shape[0],), graph_index, dtype=torch.long))
        labels.append(label)
        graph_ids.append(str(record.get("trajectory_id", f"graph-{graph_index}")) + f":{record.get('timestep', 0)}")
        node_offset += int(node_features.shape[0])

    return GraphBatch(
        node_features=torch.cat(node_tensors, dim=0),
        edge_index=torch.cat(edge_index_tensors, dim=0).t().contiguous(),
        edge_features=torch.cat(edge_feature_tensors, dim=0),
        batch_index=torch.cat(batch_indices, dim=0),
        labels=torch.tensor(labels, dtype=torch.long),
        graph_ids=graph_ids,
    )


class MessagePassingLayer(nn.Module):
    def __init__(self, *, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        node_states: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        source_index = edge_index[0]
        target_index = edge_index[1]
        source_states = node_states[source_index]
        target_states = node_states[target_index]
        messages = self.message_mlp(torch.cat([source_states, target_states, edge_features], dim=-1))

        aggregated = torch.zeros_like(node_states)
        aggregated.index_add_(0, target_index, messages)
        counts = torch.zeros((node_states.shape[0], 1), dtype=node_states.dtype, device=node_states.device)
        counts.index_add_(0, target_index, torch.ones((messages.shape[0], 1), dtype=node_states.dtype, device=node_states.device))
        aggregated = aggregated / counts.clamp_min(1.0)
        return self.update_mlp(torch.cat([node_states, aggregated], dim=-1))


class TopologyTorchGNN(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        num_actions: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layer1 = MessagePassingLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout)
        self.layer2 = MessagePassingLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        batch_index: torch.Tensor,
    ) -> torch.Tensor:
        node_states = self.input_proj(node_features)
        node_states = self.layer1(node_states, edge_index, edge_features)
        node_states = self.layer2(node_states, edge_index, edge_features)
        pooled = pooled_mean_max(node_states, batch_index)
        return self.classifier(pooled)


def pooled_mean_max(node_states: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    graph_count = int(batch_index.max().item()) + 1 if batch_index.numel() else 0
    if graph_count == 0:
        return torch.zeros((0, node_states.shape[-1] * 2), dtype=node_states.dtype, device=node_states.device)
    pooled_rows: list[torch.Tensor] = []
    for graph_idx in range(graph_count):
        mask = batch_index == graph_idx
        graph_nodes = node_states[mask]
        mean_pool = graph_nodes.mean(dim=0)
        max_pool = graph_nodes.max(dim=0).values
        pooled_rows.append(torch.cat([mean_pool, max_pool], dim=-1))
    return torch.stack(pooled_rows, dim=0)
