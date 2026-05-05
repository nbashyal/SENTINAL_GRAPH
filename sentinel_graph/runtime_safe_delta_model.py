"""Pure-PyTorch offline delta-A models for the runtime-safe graph dataset."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset, WeightedRandomSampler

from .modeling.metrics import classification_report


EDGE_DELTA_ACTIONS = ["decrease", "preserve", "increase"]
EDGE_DELTA_LABEL_MAP = {label: index for index, label in enumerate(EDGE_DELTA_ACTIONS)}
NODE_DELTA_ACTIONS = ["dampen", "preserve", "amplify", "quarantine"]
NODE_DELTA_LABEL_MAP = {label: index for index, label in enumerate(NODE_DELTA_ACTIONS)}

FORBIDDEN_GRAPH_FIELDS = {
    "graph_level_topology_action_label",
    "node_delta_labels",
    "edge_delta_labels",
    "next_node_weights",
    "next_edge_weights",
    "node_weight_deltas",
    "edge_weight_deltas",
    "control_utility_score",
    "episode_success_score",
}
FORBIDDEN_GRAPH_SUBSTRINGS = (
    "final_answer",
    "control_utility",
    "episode_success",
    "oracle_",
    "target_",
    "outcome",
)


@dataclass
class RuntimeSafeDeltaBatch:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    batch_index: torch.Tensor
    edge_labels: torch.Tensor
    node_labels: torch.Tensor
    graph_ids: list[str]


class RuntimeSafeGraphDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise ValueError("RuntimeSafeGraphDataset requires at least one record")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_runtime_safe_graph_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"No runtime-safe graph records found at {path}")
    return records


def leakage_check_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    offending_node_features: list[str] = []
    offending_edge_features: list[str] = []
    for record in records[:5]:
        for name in record.get("node_feature_names", []):
            if name in FORBIDDEN_GRAPH_FIELDS or any(substring in name for substring in FORBIDDEN_GRAPH_SUBSTRINGS):
                offending_node_features.append(name)
        for name in record.get("edge_feature_names", []):
            if name in FORBIDDEN_GRAPH_FIELDS or any(substring in name for substring in FORBIDDEN_GRAPH_SUBSTRINGS):
                offending_edge_features.append(name)
    return {
        "passed": not offending_node_features and not offending_edge_features,
        "offending_node_feature_names": sorted(set(offending_node_features)),
        "offending_edge_feature_names": sorted(set(offending_edge_features)),
        "forbidden_graph_fields": sorted(FORBIDDEN_GRAPH_FIELDS),
        "forbidden_graph_substrings": list(FORBIDDEN_GRAPH_SUBSTRINGS),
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
    splits = {
        split_name: [record for trajectory_id in ids for record in grouped[trajectory_id]]
        for split_name, ids in split_ids.items()
    }
    metadata = {
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "trajectory_counts": {split: len(ids) for split, ids in split_ids.items()},
        "graph_counts": {split: len(items) for split, items in splits.items()},
    }
    return splits, metadata


def collate_runtime_safe_graphs(records: list[dict[str, Any]]) -> RuntimeSafeDeltaBatch:
    node_tensors: list[torch.Tensor] = []
    edge_index_tensors: list[torch.Tensor] = []
    edge_feature_tensors: list[torch.Tensor] = []
    batch_indices: list[torch.Tensor] = []
    edge_label_tensors: list[torch.Tensor] = []
    node_label_tensors: list[torch.Tensor] = []
    graph_ids: list[str] = []
    node_offset = 0
    for graph_index, record in enumerate(records):
        node_features = torch.tensor(record["node_features"], dtype=torch.float32)
        edge_index = torch.tensor(record["edge_index"], dtype=torch.long)
        edge_features = torch.tensor(record["edge_features"], dtype=torch.float32)
        node_labels = torch.tensor(
            [NODE_DELTA_LABEL_MAP[label] for label in record["labels"]["node_delta_labels"]],
            dtype=torch.long,
        )
        edge_labels = torch.tensor(
            [EDGE_DELTA_LABEL_MAP[label] for label in record["labels"]["edge_delta_labels"]],
            dtype=torch.long,
        )
        node_tensors.append(node_features)
        edge_index_tensors.append(edge_index + node_offset)
        edge_feature_tensors.append(edge_features)
        batch_indices.append(torch.full((node_features.shape[0],), graph_index, dtype=torch.long))
        edge_label_tensors.append(edge_labels)
        node_label_tensors.append(node_labels)
        graph_ids.append(str(record["graph_id"]))
        node_offset += int(node_features.shape[0])
    return RuntimeSafeDeltaBatch(
        node_features=torch.cat(node_tensors, dim=0),
        edge_index=torch.cat(edge_index_tensors, dim=0).t().contiguous(),
        edge_features=torch.cat(edge_feature_tensors, dim=0),
        batch_index=torch.cat(batch_indices, dim=0),
        edge_labels=torch.cat(edge_label_tensors, dim=0),
        node_labels=torch.cat(node_label_tensors, dim=0),
        graph_ids=graph_ids,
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

        weighted_messages = (attention.unsqueeze(-1) * v_src).reshape(num_edges, self.hidden_dim)
        aggregated = torch.zeros((num_nodes, self.hidden_dim), dtype=node_features.dtype, device=device)
        aggregated.index_add_(0, target_index, weighted_messages)
        residual = self.residual_proj(node_features)
        updated = self.update_mlp(torch.cat([residual, aggregated], dim=-1))
        updated = self.layer_norm(residual + self.dropout(updated))
        return torch.relu(updated)


class RuntimeSafeEdgeDeltaGAT(nn.Module):
    def __init__(
        self,
        *,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        task: str = "multitask",
    ) -> None:
        super().__init__()
        self.task = task
        self.node_input = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.edge_input = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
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
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(EDGE_DELTA_ACTIONS)),
        )
        self.node_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(NODE_DELTA_ACTIONS)),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        node_states = self.node_input(node_features)
        edge_emb = self.edge_input(edge_features)
        node_states = self.layer1(node_states, edge_index, edge_features)
        node_states = self.layer2(node_states, edge_index, edge_features)
        outputs: dict[str, torch.Tensor] = {}
        if self.task in {"edge", "multitask"}:
            src = node_states[edge_index[0]]
            dst = node_states[edge_index[1]]
            edge_inputs = torch.cat([src, dst, edge_emb], dim=-1)
            outputs["edge_logits"] = self.edge_classifier(edge_inputs)
        if self.task in {"node", "multitask"}:
            outputs["node_logits"] = self.node_classifier(node_states)
        return outputs


def build_train_loader(
    dataset: RuntimeSafeGraphDataset,
    *,
    batch_size: int,
    seed: int,
    balanced_sampler: bool,
    task: str,
) -> tuple[torch.utils.data.DataLoader, dict[str, Any] | None]:
    if not balanced_sampler:
        generator = torch.Generator().manual_seed(seed)
        return (
            torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_runtime_safe_graphs,
                generator=generator,
            ),
            None,
        )

    graph_weights = []
    label_counts = Counter()
    for record in dataset.records:
        labels = []
        if task in {"edge", "multitask"}:
            labels.extend(record["labels"]["edge_delta_labels"])
        if task in {"node", "multitask"}:
            labels.extend(record["labels"]["node_delta_labels"])
        chosen = next((label for label in labels if label != "preserve"), "preserve")
        label_counts[chosen] += 1
        graph_weights.append(chosen)
    sample_weights = [1.0 / label_counts[label] for label in graph_weights]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    return (
        torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate_runtime_safe_graphs,
        ),
        {"enabled": True, "label_counts": dict(sorted(label_counts.items()))},
    )


def class_weights_from_records(records: list[dict[str, Any]], *, label_key: str, label_space: list[str]) -> list[float]:
    counts = Counter()
    total = 0
    for record in records:
        labels = record["labels"][label_key]
        counts.update(labels)
        total += len(labels)
    return [0.0 if counts[label] == 0 else total / float(len(label_space) * counts[label]) for label in label_space]


def majority_baseline(records: list[dict[str, Any]], *, label_key: str, eval_records: list[dict[str, Any]]) -> float:
    counts = Counter()
    for record in records:
        counts.update(record["labels"][label_key])
    majority = counts.most_common(1)[0][0]
    eval_total = 0
    eval_correct = 0
    for record in eval_records:
        labels = record["labels"][label_key]
        eval_total += len(labels)
        eval_correct += sum(1 for label in labels if label == majority)
    return round(0.0 if eval_total == 0 else eval_correct / eval_total, 3)


def build_loss(*, focal_loss: bool, focal_gamma: float, class_weights: list[float] | None) -> nn.Module:
    weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
    if focal_loss:
        return FocalLoss(gamma=focal_gamma, class_weights=weights)
    return nn.CrossEntropyLoss(weight=weights)


def evaluate_delta_model(
    model: RuntimeSafeEdgeDeltaGAT,
    dataloader: torch.utils.data.DataLoader,
    *,
    train_records: list[dict[str, Any]],
    task: str,
) -> dict[str, Any]:
    model.eval()
    result: dict[str, Any] = {}
    with torch.no_grad():
        edge_predictions: list[int] = []
        edge_targets: list[int] = []
        node_predictions: list[int] = []
        node_targets: list[int] = []
        for batch in dataloader:
            outputs = model(batch.node_features, batch.edge_index, batch.edge_features)
            if "edge_logits" in outputs:
                edge_predictions.extend(torch.argmax(outputs["edge_logits"], dim=-1).cpu().tolist())
                edge_targets.extend(batch.edge_labels.cpu().tolist())
            if "node_logits" in outputs:
                node_predictions.extend(torch.argmax(outputs["node_logits"], dim=-1).cpu().tolist())
                node_targets.extend(batch.node_labels.cpu().tolist())

    if task in {"edge", "multitask"}:
        edge_report = classification_report(edge_predictions, edge_targets, label_map=EDGE_DELTA_LABEL_MAP)
        edge_report["majority_baseline_accuracy"] = majority_baseline(train_records, label_key="edge_delta_labels", eval_records=list(dataloader.dataset.records))
        edge_report["delta_over_majority_accuracy"] = round(edge_report["accuracy"] - edge_report["majority_baseline_accuracy"], 3)
        edge_report["beats_majority_baseline"] = edge_report["accuracy"] > edge_report["majority_baseline_accuracy"]
        edge_report["non_preserve_recall"] = round(
            (
                edge_report["per_class_f1"].get("decrease", 0.0)
                + edge_report["per_class_f1"].get("increase", 0.0)
            )
            / 2.0,
            3,
        )
        edge_report["predicted_action_distribution"] = dict(sorted(Counter(EDGE_DELTA_ACTIONS[idx] for idx in edge_predictions).items()))
        result["edge"] = edge_report

    if task in {"node", "multitask"}:
        node_report = classification_report(node_predictions, node_targets, label_map=NODE_DELTA_LABEL_MAP)
        node_report["majority_baseline_accuracy"] = majority_baseline(train_records, label_key="node_delta_labels", eval_records=list(dataloader.dataset.records))
        node_report["delta_over_majority_accuracy"] = round(node_report["accuracy"] - node_report["majority_baseline_accuracy"], 3)
        node_report["beats_majority_baseline"] = node_report["accuracy"] > node_report["majority_baseline_accuracy"]
        node_report["non_preserve_recall"] = round(
            (
                node_report["per_class_f1"].get("dampen", 0.0)
                + node_report["per_class_f1"].get("amplify", 0.0)
                + node_report["per_class_f1"].get("quarantine", 0.0)
            )
            / 3.0,
            3,
        )
        node_report["predicted_action_distribution"] = dict(sorted(Counter(NODE_DELTA_ACTIONS[idx] for idx in node_predictions).items()))
        result["node"] = node_report

    return result
