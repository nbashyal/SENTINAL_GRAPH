"""Custom pure-PyTorch edge-aware GAT for the isolated V5.4 offline probe."""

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


class EdgeAwareGATLayer(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        edge_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % max(1, num_heads) != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = max(1, num_heads)
        self.head_dim = hidden_dim // self.num_heads
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

        self.q_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.e_proj = nn.Linear(edge_dim, hidden_dim, bias=False)
        self.attn_vector = nn.Parameter(torch.zeros(self.num_heads, self.head_dim * 3))
        nn.init.xavier_uniform_(self.attn_vector)

        self.residual_proj = nn.Linear(input_dim, hidden_dim, bias=False) if input_dim != hidden_dim else nn.Identity()
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        num_nodes = int(node_features.shape[0])
        num_edges = int(edge_index.shape[1])
        device = node_features.device

        q_all = self.q_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        k_all = self.k_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        v_all = self.v_proj(node_features).view(num_nodes, self.num_heads, self.head_dim)
        e_all = self.e_proj(edge_features).view(num_edges, self.num_heads, self.head_dim)

        source_index = edge_index[0]
        target_index = edge_index[1]
        q_dst = q_all[target_index]
        k_src = k_all[source_index]
        v_src = v_all[source_index]

        attn_input = torch.cat([q_dst, k_src, e_all], dim=-1)
        scores = self.leaky_relu((attn_input * self.attn_vector.unsqueeze(0)).sum(dim=-1))

        attention = torch.zeros_like(scores)
        for dst in range(num_nodes):
            edge_positions = (target_index == dst).nonzero(as_tuple=False).flatten()
            if edge_positions.numel() == 0:
                continue
            dst_scores = scores[edge_positions]
            dst_weights = torch.softmax(dst_scores, dim=0)
            attention[edge_positions] = dst_weights

        weighted_messages = (attention.unsqueeze(-1) * v_src).reshape(num_edges, self.hidden_dim)
        aggregated = torch.zeros((num_nodes, self.hidden_dim), dtype=node_features.dtype, device=device)
        aggregated.index_add_(0, target_index, weighted_messages)
        residual = self.residual_proj(node_features)
        updated = self.update_mlp(torch.cat([residual, aggregated], dim=-1))
        updated = self.layer_norm(residual + self.dropout(updated))
        updated = torch.relu(updated)
        if return_attention:
            return updated, attention
        return updated


def extreme_aware_pool(
    node_embeddings: torch.Tensor,
    batch_index: torch.Tensor,
    harmful_scores: torch.Tensor,
    productive_scores: torch.Tensor,
    outlier_scores: torch.Tensor,
) -> torch.Tensor:
    graph_count = int(batch_index.max().item()) + 1 if batch_index.numel() else 0
    if graph_count == 0:
        pool_dim = int(node_embeddings.shape[-1]) * 5 + 3
        return torch.zeros((0, pool_dim), dtype=node_embeddings.dtype, device=node_embeddings.device)

    pooled_rows: list[torch.Tensor] = []
    for graph_idx in range(graph_count):
        mask = batch_index == graph_idx
        graph_nodes = node_embeddings[mask]
        graph_harmful = harmful_scores[mask]
        graph_productive = productive_scores[mask]
        graph_outlier = outlier_scores[mask]

        mean_pool = graph_nodes.mean(dim=0)
        max_pool = graph_nodes.max(dim=0).values
        harmful_idx = int(torch.argmax(graph_harmful).item())
        productive_idx = int(torch.argmax(graph_productive).item())
        outlier_idx = int(torch.argmax(graph_outlier).item())
        pooled_rows.append(
            torch.cat(
                [
                    mean_pool,
                    max_pool,
                    graph_nodes[harmful_idx],
                    graph_nodes[productive_idx],
                    graph_nodes[outlier_idx],
                    graph_harmful.max(dim=0).values.view(1),
                    graph_productive.max(dim=0).values.view(1),
                    graph_outlier.max(dim=0).values.view(1),
                ],
                dim=0,
            )
        )
    return torch.stack(pooled_rows, dim=0)


class CustomGATGraphClassifier(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_actions: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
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
        pool_dim = hidden_dim * 5 + 3
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_actions),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        batch_index: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]] | torch.Tensor:
        node_states = self.input_proj(node_features)
        if return_attention:
            node_states, attention1 = self.layer1(node_states, edge_index, edge_features, return_attention=True)
            node_states, attention2 = self.layer2(node_states, edge_index, edge_features, return_attention=True)
        else:
            node_states = self.layer1(node_states, edge_index, edge_features)
            node_states = self.layer2(node_states, edge_index, edge_features)
            attention1 = None
            attention2 = None

        harmful_scores = self.harmful_head(node_states).squeeze(-1)
        productive_scores = self.productive_head(node_states).squeeze(-1)
        outlier_scores = self.outlier_head(node_states).squeeze(-1)
        pooled = extreme_aware_pool(
            node_states,
            batch_index,
            harmful_scores,
            productive_scores,
            outlier_scores,
        )
        logits = self.classifier(pooled)
        if return_attention:
            return logits, {
                "attention_layer1": attention1,
                "attention_layer2": attention2,
                "harmful_scores": harmful_scores,
                "productive_scores": productive_scores,
                "outlier_scores": outlier_scores,
                "pooled_embedding": pooled,
            }
        return logits


class FocalLoss(nn.Module):
    def __init__(self, *, gamma: float = 2.0, class_weights: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
            weight=self.class_weights,
        )
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()
