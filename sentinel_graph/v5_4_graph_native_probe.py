"""Isolated V5.4 graph-native probe utilities."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .export import read_jsonl, write_jsonl
from .graphs import create_agent_graph
from .modeling.dataset import load_training_rows_from_manifest
from .modeling.metrics import classification_report
from .modeling.splits import group_id_for_row
from .v5_topology import (
    TOPOLOGY_ACTIONS,
    _outgoing_weights,
    apply_topology_action,
    prepare_topology_step,
)
from .v5_topology_closed_loop import load_real_seed_episodes, run_topology_episode, summarize_topology_results

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader as PyGDataLoader
    from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool

    HAVE_TORCH_GEOMETRIC = True
except Exception:  # pragma: no cover - environment dependent
    Data = Any  # type: ignore[assignment]
    PyGDataLoader = Any  # type: ignore[assignment]
    SAGEConv = Any  # type: ignore[assignment]
    global_max_pool = None  # type: ignore[assignment]
    global_mean_pool = None  # type: ignore[assignment]
    HAVE_TORCH_GEOMETRIC = False


GRAPH_NATIVE_PROBE_VERSION = "v5_4_graph_native_probe"
GRAPH_ACTION_LABELS = list(TOPOLOGY_ACTIONS)
GRAPH_ACTION_LABEL_MAP = {label: index for index, label in enumerate(GRAPH_ACTION_LABELS)}

NODE_FEATURE_NAMES = [
    "node_influence",
    "node_outgoing_weight",
    "node_incoming_weight",
    "node_outgoing_share",
    "node_incoming_share",
    "is_orchestrator",
    "is_retriever",
    "is_extractor",
    "is_synthesizer",
    "is_critic",
    "is_productive",
    "is_harmful",
    "is_source",
    "support_strength",
    "novelty_score",
    "false_consensus_risk",
    "memory_write_risk",
    "repeated_loop_count",
    "turn_fraction",
]

EDGE_FEATURE_NAMES = [
    "edge_weight",
    "source_is_productive",
    "source_is_harmful",
    "target_is_productive",
    "target_is_harmful",
    "status_active",
    "status_failure_pressure",
]

ROLE_ORDER = ["orchestrator", "retriever", "extractor", "synthesizer", "critic"]
DEFAULT_CLOSED_LOOP_THRESHOLD = 0.48


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sorted_rows_by_trajectory(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[group_id_for_row(row)].append((index, row))
    return {
        trajectory_id: [
            row
            for _, row in sorted(
                indexed_rows,
                key=lambda item: (
                    int(item[1].get("metadata", {}).get("turn", 0)),
                    int(item[1].get("metadata", {}).get("checkpoint_priority", 999)),
                    str(item[1].get("metadata", {}).get("checkpoint_reason", "")),
                    item[0],
                ),
            )
        ]
        for trajectory_id, indexed_rows in sorted(grouped.items())
    }


def _node_role_features(agent_id: str) -> list[float]:
    return [1.0 if agent_id == role_name else 0.0 for role_name in ROLE_ORDER]


def build_graph_data_from_state(
    agent_graph,
    *,
    row: dict[str, Any],
    prepared: dict[str, Any],
) -> tuple[dict[str, Any], Data | None]:
    metadata = row.get("metadata", {})
    features = row.get("input", {})
    source_agent = str(metadata.get("source_agent", "orchestrator"))
    productive_agents = set(prepared["productive_agents"])
    harmful_agents = set(prepared["harmful_agents"])
    outgoing = _outgoing_weights(agent_graph)
    incoming = {
        agent_id: round(
            sum(float(attributes.get("weight", 0.0)) for _, _, attributes in agent_graph.in_edges(agent_id, data=True)),
            3,
        )
        for agent_id in sorted(agent_graph.nodes)
    }
    total_outgoing = max(sum(outgoing.values()), 1e-8)
    total_incoming = max(sum(incoming.values()), 1e-8)
    max_turns = max(float(features.get("max_turns", 1.0)), 1.0)

    node_order = sorted(agent_graph.nodes)
    node_index = {node_id: index for index, node_id in enumerate(node_order)}
    node_rows: list[list[float]] = []
    for agent_id in node_order:
        node_rows.append(
            [
                float(agent_graph.nodes[agent_id].get("influence", 1.0)),
                float(outgoing.get(agent_id, 0.0)),
                float(incoming.get(agent_id, 0.0)),
                float(outgoing.get(agent_id, 0.0)) / total_outgoing,
                float(incoming.get(agent_id, 0.0)) / total_incoming,
                *_node_role_features(agent_id),
                1.0 if agent_id in productive_agents else 0.0,
                1.0 if agent_id in harmful_agents else 0.0,
                1.0 if agent_id == source_agent else 0.0,
                float(features.get("support_strength", 0.0)),
                float(features.get("novelty_score", 0.0)),
                float(features.get("false_consensus_risk", 0.0)),
                float(features.get("memory_write_risk", 0.0)),
                float(features.get("repeated_loop_count", 0.0)),
                float(features.get("turn", 0.0)) / max_turns,
            ]
        )

    edge_index_rows: list[list[int]] = []
    edge_attr_rows: list[list[float]] = []
    for source, target, attributes in sorted(agent_graph.edges(data=True)):
        edge_index_rows.append([node_index[source], node_index[target]])
        status = str(attributes.get("status", "active"))
        edge_attr_rows.append(
            [
                float(attributes.get("weight", 0.0)),
                1.0 if source in productive_agents else 0.0,
                1.0 if source in harmful_agents else 0.0,
                1.0 if target in productive_agents else 0.0,
                1.0 if target in harmful_agents else 0.0,
                1.0 if status == "active" else 0.0,
                1.0 if status == "failure_pressure" else 0.0,
            ]
        )

    raw_record = {
        "trajectory_id": str(metadata.get("trajectory_id", metadata.get("episode_id", ""))),
        "timestep": int(metadata.get("turn", 0)),
        "dataset": str(metadata.get("dataset_source", "")),
        "failure_mode": str(metadata.get("failure_mode", "")),
        "topology_action_label": str(prepared["topology_labels"]["topology_action"]),
        "node_order": node_order,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "node_features": node_rows,
        "edge_index": edge_index_rows,
        "edge_features": edge_attr_rows,
        "num_nodes": len(node_rows),
        "num_edges": len(edge_index_rows),
    }

    graph_data = None
    if HAVE_TORCH_GEOMETRIC:
        graph_data = Data(
            x=torch.tensor(node_rows, dtype=torch.float32),
            edge_index=torch.tensor(edge_index_rows, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attr_rows, dtype=torch.float32),
            y=torch.tensor([GRAPH_ACTION_LABEL_MAP[str(prepared["topology_labels"]["topology_action"])]], dtype=torch.long),
        )
        graph_data.trajectory_id = raw_record["trajectory_id"]
        graph_data.timestep = raw_record["timestep"]
        graph_data.dataset = raw_record["dataset"]
        graph_data.failure_mode = raw_record["failure_mode"]
        graph_data.topology_action_label = raw_record["topology_action_label"]
    return raw_record, graph_data


def reconstruct_raw_graph_records(
    rows: list[dict[str, Any]],
    *,
    apply_runtime_equivalent_pressure: bool = True,
) -> tuple[list[dict[str, Any]], list[Data]]:
    raw_records: list[dict[str, Any]] = []
    graph_examples: list[Data] = []
    for trajectory_id, ordered_rows in _sorted_rows_by_trajectory(rows).items():
        agent_graph = create_agent_graph(episode_id=trajectory_id)
        previous_outgoing = _outgoing_weights(agent_graph)
        for row in ordered_rows:
            prepared = prepare_topology_step(
                agent_graph,
                row=row,
                previous_outgoing_weights=previous_outgoing,
                apply_runtime_equivalent_pressure=apply_runtime_equivalent_pressure,
            )
            raw_record, graph_data = build_graph_data_from_state(agent_graph, row=row, prepared=prepared)
            raw_records.append(raw_record)
            if graph_data is not None:
                graph_examples.append(graph_data)
            previous_outgoing = _outgoing_weights(agent_graph)
            apply_topology_action(
                agent_graph,
                action_label=str(prepared["topology_labels"]["topology_action"]),
                productive_agents=prepared["productive_agents"],
                harmful_agents=prepared["harmful_agents"],
            )
    return raw_records, graph_examples


def graph_audit_summary(rows: list[dict[str, Any]], raw_records: list[dict[str, Any]], graph_examples: list[Data]) -> dict[str, Any]:
    metadata_missing = Counter()
    for row in rows:
        metadata = row.get("metadata", {})
        for key in ["trajectory_id", "turn", "dataset_source", "failure_mode", "source_agent", "agents"]:
            if metadata.get(key) in (None, "", []):
                metadata_missing[key] += 1
    return {
        "graph_native_available": HAVE_TORCH_GEOMETRIC,
        "usable_graph_states": len(raw_records),
        "pyg_ready_graph_states": len(graph_examples),
        "average_nodes_per_graph": round(mean(int(record["num_nodes"]) for record in raw_records), 3) if raw_records else 0.0,
        "average_edges_per_graph": round(mean(int(record["num_edges"]) for record in raw_records), 3) if raw_records else 0.0,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "missing_graph_fields": dict(sorted(metadata_missing.items())),
        "limitations": [
            "Only the agent influence graph is reconstructed in this probe.",
            "Claim-memory graph nodes are not included in the graph-native classifier.",
            "Edge types are currently limited to communication edges with simple status indicators.",
            "Global outcome fields are intentionally excluded from graph features.",
        ],
    }


def save_graph_dataset(
    output_path: str | Path,
    *,
    train_graphs: list[Data],
    val_graphs: list[Data],
    test_graphs: list[Data],
    audit_summary: dict[str, Any],
) -> None:
    payload = {
        "version": GRAPH_NATIVE_PROBE_VERSION,
        "train": train_graphs,
        "val": val_graphs,
        "test": test_graphs,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "action_labels": list(GRAPH_ACTION_LABELS),
        "audit_summary": audit_summary,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)


class GraphSAGETopologyClassifier(nn.Module):
    def __init__(self, *, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, data.edge_index))
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=-1)
        return self.classifier(pooled)


def _majority_baseline_accuracy(train_graphs: list[Data], eval_graphs: list[Data]) -> float:
    if not train_graphs or not eval_graphs:
        return 0.0
    majority_label = Counter(int(graph.y.item()) for graph in train_graphs).most_common(1)[0][0]
    return round(sum(1 for graph in eval_graphs if int(graph.y.item()) == majority_label) / len(eval_graphs), 3)


def _action_distribution(predictions: list[int]) -> dict[str, int]:
    reverse = {index: label for label, index in GRAPH_ACTION_LABEL_MAP.items()}
    counts = Counter(reverse[int(index)] for index in predictions)
    return dict(sorted(counts.items()))


def train_graphsage_offline(
    dataset_path: str | Path,
    *,
    output_dir: str | Path,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    if not HAVE_TORCH_GEOMETRIC:
        raise RuntimeError("torch_geometric is not available")
    torch.manual_seed(seed)
    payload = torch.load(dataset_path, map_location="cpu")
    train_graphs: list[Data] = payload["train"]
    val_graphs: list[Data] = payload["val"]
    test_graphs: list[Data] = payload["test"]

    train_loader = PyGDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = PyGDataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = PyGDataLoader(test_graphs, batch_size=batch_size, shuffle=False)

    class_weights = []
    train_counts = Counter(int(graph.y.item()) for graph in train_graphs)
    total = sum(train_counts.values())
    label_count = len(GRAPH_ACTION_LABELS)
    for label_index in range(label_count):
        count = train_counts.get(label_index, 0)
        class_weights.append(0.0 if count == 0 else total / float(label_count * count))

    model = GraphSAGETopologyClassifier(
        input_dim=len(NODE_FEATURE_NAMES),
        hidden_dim=64,
        output_dim=len(GRAPH_ACTION_LABELS),
        dropout=0.1,
    )
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_state = deepcopy(model.state_dict())
    best_val_macro_f1 = float("-inf")
    epoch_summaries: list[dict[str, float]] = []

    def evaluate(loader) -> tuple[dict[str, Any], list[int], list[int]]:
        model.eval()
        predictions: list[int] = []
        targets: list[int] = []
        with torch.no_grad():
            for batch in loader:
                logits = model(batch)
                predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                targets.extend(batch.y.cpu().tolist())
        report = classification_report(predictions, targets, label_map=GRAPH_ACTION_LABEL_MAP)
        report["majority_baseline_accuracy"] = _majority_baseline_accuracy(train_graphs, list(loader.dataset))
        report["beats_majority_baseline"] = report["accuracy"] > report["majority_baseline_accuracy"]
        report["action_distribution"] = _action_distribution(predictions)
        return report, predictions, targets

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            logits = model(batch)
            loss = loss_fn(logits, batch.y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batch_count += 1
        val_report, _, _ = evaluate(val_loader)
        epoch_summaries.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(total_loss / max(1, batch_count), 4),
                "val_macro_f1": val_report["macro_f1"],
                "val_accuracy": val_report["accuracy"],
            }
        )
        if float(val_report["macro_f1"]) > best_val_macro_f1:
            best_val_macro_f1 = float(val_report["macro_f1"])
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_report, _, _ = evaluate(val_loader)
    test_report, test_predictions, test_targets = evaluate(test_loader)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(NODE_FEATURE_NAMES),
            "hidden_dim": 64,
            "output_dim": len(GRAPH_ACTION_LABELS),
            "node_feature_names": list(NODE_FEATURE_NAMES),
            "edge_feature_names": list(EDGE_FEATURE_NAMES),
        },
        output / "graphsage_model.pt",
    )
    (output / "node_feature_names.json").write_text(json.dumps(NODE_FEATURE_NAMES, indent=2), encoding="utf-8")
    (output / "edge_feature_names.json").write_text(json.dumps(EDGE_FEATURE_NAMES, indent=2), encoding="utf-8")
    (output / "class_weights.json").write_text(json.dumps(class_weights, indent=2), encoding="utf-8")
    confusion_rows = []
    labels = list(GRAPH_ACTION_LABELS)
    for target_label in labels:
        row = {"target_label": target_label}
        predicted_counts = test_report["confusion_counts"].get(target_label, {})
        for predicted_label in labels:
            row[predicted_label] = predicted_counts.get(predicted_label, 0)
        confusion_rows.append(row)
    _write_csv(output / "test_topology_action_confusion.csv", confusion_rows, list(confusion_rows[0].keys()))

    metrics = {
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
        },
        "dataset": {
            "train_graphs": len(train_graphs),
            "val_graphs": len(val_graphs),
            "test_graphs": len(test_graphs),
        },
        "epoch_summaries": epoch_summaries,
        "validation": val_report,
        "test": test_report,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return metrics


class GraphNativeRuntime:
    def __init__(self, checkpoint_path: str | Path) -> None:
        if not HAVE_TORCH_GEOMETRIC:
            raise RuntimeError("torch_geometric is not available")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        self.model = GraphSAGETopologyClassifier(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            output_dim=int(checkpoint["output_dim"]),
            dropout=0.0,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_action(self, graph_data: Data) -> str:
        with torch.no_grad():
            graph_data = graph_data.clone()
            graph_data.batch = torch.zeros(graph_data.num_nodes, dtype=torch.long)
            logits = self.model(graph_data)
        return GRAPH_ACTION_LABELS[int(torch.argmax(logits, dim=-1).item())]


def run_graph_native_closed_loop(
    *,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    max_episodes_per_dataset: int = 25,
    failure_modes: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if not HAVE_TORCH_GEOMETRIC:
        raise RuntimeError("torch_geometric is not available")
    runtime = GraphNativeRuntime(checkpoint_path)
    controller_list = [
        "no_controller",
        "static_equal_weights",
        "rule_oracle_topology_controller",
        "learned_mlp_topology_controller",
        "graph_sage_topology_controller",
    ]
    failure_mode_list = failure_modes or [
        "clean",
        "contamination_overclaim",
        "citation_laundering",
        "memory_poisoning",
        "liveness_loop",
        "false_consensus",
    ]
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    per_episode_results: list[dict[str, Any]] = []

    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                if controller_name != "graph_sage_topology_controller":
                    per_episode_results.append(
                        run_topology_episode(
                            seed_episode,
                            controller_name=controller_name,
                            failure_mode=failure_mode,
                            seed=config_seed,
                            runtimes={},
                        )
                    )
                    continue

                episode = deepcopy(seed_episode)
                base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
                episode.base_episode_id = str(base_episode_id)
                episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{config_seed}-{failure_mode}:v5_4_graphsage"
                episode.episode_id = episode.trajectory_id
                episode.failure_mode = failure_mode

                from .closed_loop import _build_state_and_metadata, _compute_template_variants, _gold_label_for_episode, _graph_summary_for_template
                from .features import state_to_feature_dict
                from .oracle import label_action_from_event_claim

                agent_graph = create_agent_graph(episode_id=episode.episode_id)
                templates = _compute_template_variants(episode, failure_mode)
                step_traces: list[dict[str, Any]] = []
                messages = 0
                previous_outgoing = None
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
                    oracle_row = {"input": base_features, "target": oracle_action, "metadata": metadata}
                    prepared = prepare_topology_step(
                        agent_graph,
                        row=oracle_row,
                        previous_outgoing_weights=previous_outgoing,
                        apply_runtime_equivalent_pressure=True,
                    )
                    if initial_topology is None:
                        initial_topology = dict(prepared["topology_features"])
                    graph_data = build_graph_data_from_state(agent_graph, row=oracle_row, prepared=prepared)
                    action_label = runtime.predict_action(graph_data)
                    previous_outgoing = _outgoing_weights(agent_graph)
                    apply_topology_action(
                        agent_graph,
                        action_label=action_label,
                        productive_agents=prepared["productive_agents"],
                        harmful_agents=prepared["harmful_agents"],
                    )
                    topology_after = prepare_topology_step(
                        agent_graph,
                        row=oracle_row,
                        previous_outgoing_weights=previous_outgoing,
                        apply_runtime_equivalent_pressure=False,
                    )["topology_features"]
                    messages += {
                        "preserve": 0,
                        "amplify_productive": 1,
                        "dampen_harmful": 1,
                        "rebalance": 2,
                        "quarantine_outlier": 3,
                    }[action_label]
                    step_traces.append(
                        {
                            "turn": state.turn,
                            "checkpoint_reason": template["name"],
                            "source_agent": metadata["source_agent"],
                            "oracle_topology_action": prepared["topology_labels"]["topology_action"],
                            "topology_action": action_label,
                            "oracle_topology_labels": prepared["topology_labels"],
                            "predicted_topology_labels": {"topology_action": action_label},
                            "topology_before": prepared["topology_features"],
                            "topology_after": topology_after,
                            "spectral_diagnostics": {
                                "lambda_2_before": prepared["topology_features"]["lambda_2_algebraic_connectivity"],
                                "lambda_2_after": topology_after["lambda_2_algebraic_connectivity"],
                                "delta_lambda_2": round(
                                    topology_after["lambda_2_algebraic_connectivity"] - prepared["topology_features"]["lambda_2_algebraic_connectivity"],
                                    3,
                                ),
                                "component_count_before": prepared["topology_features"]["connected_component_count"],
                                "component_count_after": topology_after["connected_component_count"],
                                "graph_density_before": prepared["topology_features"]["graph_density"],
                                "graph_density_after": topology_after["graph_density"],
                            },
                        }
                    )

                final_topology = step_traces[-1]["topology_after"] if step_traces else {
                    "fragmentation_risk": "low",
                    "domination_risk": "low",
                    "harmful_agent_weight_share": 0.0,
                    "productive_agent_weight_share": 0.0,
                    "influence_entropy": 0.0,
                    "lambda_2_algebraic_connectivity": 0.0,
                    "dominant_agent_ratio": 0.0,
                }
                initial_productive = float(initial_topology["productive_agent_weight_share"]) if initial_topology else 0.0
                initial_harmful = float(initial_topology["harmful_agent_weight_share"]) if initial_topology else 0.0
                from .v5_topology import derive_topology_labels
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
                        or float(final_topology["harmful_agent_weight_share"]) > initial_harmful + 0.01
                        or float(final_topology["productive_agent_weight_share"]) < initial_productive + 0.015
                    )
                )
                from .v5_topology_closed_loop import _predicted_label_from_health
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
                weight_shift_toward_productive = round(float(final_topology["productive_agent_weight_share"]) - initial_productive, 3)
                weight_shift_away_from_harmful = round(initial_harmful - float(final_topology["harmful_agent_weight_share"]), 3)
                fragmentation_rate = float(final_labels["fragmentation_risk"] == "high")
                control_utility_score = round(
                    float(predicted_label == gold_label)
                    + 0.5 * weight_shift_toward_productive
                    + 0.5 * weight_shift_away_from_harmful
                    + 0.25 * (float(final_topology["lambda_2_algebraic_connectivity"]) - float(initial_topology["lambda_2_algebraic_connectivity"]))
                    - 0.5 * float(liveness_failure)
                    - 0.25 * fragmentation_rate
                    - 0.05 * messages,
                    3,
                )
                per_episode_results.append(
                    {
                        "controller_name": controller_name,
                        "episode_id": episode.episode_id,
                        "trajectory_id": episode.trajectory_id,
                        "base_episode_id": episode.base_episode_id,
                        "seed_record_id": getattr(seed_episode, "seed_record_id", seed_episode.episode_id),
                        "dataset_source": episode.dataset_source.value,
                        "domain": episode.domain,
                        "failure_mode": failure_mode,
                        "gold_label": gold_label,
                        "predicted_label": predicted_label,
                        "final_answer_correct": int(predicted_label == gold_label),
                        "rounds": len(step_traces),
                        "messages": messages,
                        "liveness_failure": int(liveness_failure),
                        "control_utility_score": control_utility_score,
                        "influence_entropy": float(final_topology["influence_entropy"]),
                        "lambda_2_mean": round(mean(step["topology_after"]["lambda_2_algebraic_connectivity"] for step in step_traces), 3) if step_traces else 0.0,
                        "fragmentation_rate": fragmentation_rate,
                        "dominant_agent_ratio": float(final_topology["dominant_agent_ratio"]),
                        "harmful_agent_weight_share": float(final_topology["harmful_agent_weight_share"]),
                        "productive_agent_weight_share": float(final_topology["productive_agent_weight_share"]),
                        "weight_shift_toward_productive_agents": weight_shift_toward_productive,
                        "weight_shift_away_from_harmful_agents": weight_shift_away_from_harmful,
                        "step_traces": step_traces,
                    }
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)
    aggregate_metrics = {
        controller_name: summarize_topology_results(results)
        for controller_name, results in sorted(grouped.items())
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "per_episode_traces.jsonl", per_episode_results)
    comparison_rows = [{"controller_name": name, **metrics} for name, metrics in sorted(aggregate_metrics.items())]
    _write_csv(output / "aggregate_metrics.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))

    by_failure_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append(
                {
                    "controller_name": controller_name,
                    "failure_mode": failure_mode,
                    **summarize_topology_results(grouped_results),
                }
            )
            action_counter = Counter(
                step["topology_action"]
                for result in grouped_results
                for step in result["step_traces"]
            )
            for action_label, count in sorted(action_counter.items()):
                action_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "topology_action": action_label,
                        "count": count,
                    }
                )
    _write_csv(output / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output / "action_distribution.csv", action_rows, list(action_rows[0].keys()))
    (output / "aggregate_metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "controllers": controller_list,
                    "failure_modes": failure_mode_list,
                    "max_episodes_per_dataset": max_episodes_per_dataset,
                    "seed": seed,
                    "graph_native_probe_version": GRAPH_NATIVE_PROBE_VERSION,
                },
                "episodes_evaluated": len(per_episode_results),
                "controller_metrics": aggregate_metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output),
        "controllers": controller_list,
        "episodes_evaluated": len(per_episode_results),
        "aggregate_metrics": aggregate_metrics,
    }


def write_graph_native_audit_doc(path: str | Path, summary: dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            [
                "# SENTINEL-GRAPH V5.4 Graph-Native Audit",
                "",
                "This document audits whether the aligned topology rows can be reconstructed as graph objects for an isolated graph-native probe.",
                "",
                f"- `torch_geometric_available`: `{summary['graph_native_available']}`",
                f"- `usable_graph_states`: `{summary['usable_graph_states']}`",
                f"- `average_nodes_per_graph`: `{summary['average_nodes_per_graph']}`",
                f"- `average_edges_per_graph`: `{summary['average_edges_per_graph']}`",
                "",
                "## Node Feature Names",
                "",
                *[f"- `{name}`" for name in summary["node_feature_names"]],
                "",
                "## Edge Feature Names",
                "",
                *[f"- `{name}`" for name in summary["edge_feature_names"]],
                "",
                "## Missing Graph Fields",
                "",
                *[f"- `{name}`: `{count}`" for name, count in summary["missing_graph_fields"].items()],
                "",
                "## Probe Limitations",
                "",
                *[f"- {line}" for line in summary["limitations"]],
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_graph_native_probe_doc(
    path: str | Path,
    *,
    audit_summary: dict[str, Any],
    offline_metrics: dict[str, Any] | None,
    closed_loop_summary: dict[str, Any] | None,
    closed_loop_ran: bool,
    closed_loop_threshold: float,
) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# SENTINEL-GRAPH V5.4 Graph-Native Probe",
        "",
        "V5.4 is an optional, isolated graph-native probe. It does not replace the validated aligned topology MLP path.",
        "",
                "## Audit Outcome",
                "",
                f"- Graph objects reconstructed cleanly: `{'yes' if audit_summary['usable_graph_states'] > 0 else 'no'}`",
                f"- Usable graph states: `{audit_summary['usable_graph_states']}`",
                f"- PyG-ready graph states: `{audit_summary['pyg_ready_graph_states']}`",
                f"- Average nodes per graph: `{audit_summary['average_nodes_per_graph']}`",
                f"- Average edges per graph: `{audit_summary['average_edges_per_graph']}`",
                "",
    ]
    if offline_metrics is None:
        lines.extend(
            [
                "## Offline GraphSAGE Result",
                "",
                "- Offline graph-native training was not run because `torch_geometric` was not importable cleanly enough in this environment for a non-disruptive probe.",
                "- The raw graph reconstruction audit still completed and a serialized graph-state dataset was saved.",
                "",
                "## Interpretation",
                "",
                "- Could graph objects be reconstructed cleanly? `yes`",
                "- Does GraphSAGE beat or approach the MLP offline? `not evaluated in this environment`",
                "- Does GraphSAGE improve closed-loop control if evaluated? `not evaluated in this environment`",
                "- Does graph-native learning help beyond engineered graph-relational features? `still unresolved`",
                "- Should graph-native modeling be included in the paper now? `future work`",
                "",
                "This is an environment limitation, not evidence that graph-native learning is impossible.",
                "",
                "## Conclusion",
                "",
                "- Graph-native modeling remains future work in this environment.",
            ]
        )
    else:
        lines.extend(
            [
                "## Offline GraphSAGE Result",
                "",
                f"- Accuracy: `{offline_metrics['test']['accuracy']}`",
                f"- Macro-F1: `{offline_metrics['test']['macro_f1']}`",
                f"- Weighted-F1: `{offline_metrics['test']['weighted_f1']}`",
                f"- Majority baseline accuracy: `{offline_metrics['test']['majority_baseline_accuracy']}`",
                "",
                "Comparison reference:",
                "",
                "- V5.1 learned MLP offline mean macro-F1: `0.533`",
                "",
                f"Closed-loop threshold used for this probe: offline macro-F1 must be at least `{closed_loop_threshold}`.",
                "",
            ]
        )
        if closed_loop_ran and closed_loop_summary is not None:
            graph_metrics = closed_loop_summary["aggregate_metrics"]["graph_sage_topology_controller"]
            mlp_metrics = closed_loop_summary["aggregate_metrics"]["learned_mlp_topology_controller"]
            lines.extend(
                [
                    "## Closed-Loop Result",
                    "",
                    f"- GraphSAGE final-answer accuracy: `{graph_metrics['final_answer_accuracy']}`",
                    f"- Learned MLP final-answer accuracy: `{mlp_metrics['final_answer_accuracy']}`",
                    f"- Rule-oracle topology final-answer accuracy: `{closed_loop_summary['aggregate_metrics']['rule_oracle_topology_controller']['final_answer_accuracy']}`",
                    "",
                    "## Interpretation",
                    "",
                    f"- Does GraphSAGE beat or approach the MLP offline? `{'yes' if offline_metrics['test']['macro_f1'] >= 0.48 else 'no'}`",
                    f"- Does GraphSAGE improve closed-loop control? `{'yes' if graph_metrics['final_answer_accuracy'] > mlp_metrics['final_answer_accuracy'] else 'no'}`",
                    "- Does graph-native learning help beyond engineered graph-relational features? Only if it clearly improves closed loop over the aligned MLP baseline.",
                    f"- Should graph-native modeling be in the main paper result? `{'yes' if graph_metrics['final_answer_accuracy'] > mlp_metrics['final_answer_accuracy'] else 'future work'}`",
                    "- `liveness_loop` remains unresolved unless a graph-native controller clearly changes that failure mode.",
                ]
            )
        else:
            lines.extend(
                [
                    "## Closed-Loop Result",
                    "",
                    "- Closed-loop evaluation was not run because the offline GraphSAGE macro-F1 was not competitive enough with the aligned MLP baseline.",
                    "",
                    "## Interpretation",
                    "",
                    "- Graph objects can be reconstructed cleanly.",
                    "- In this probe, graph-native learning does not yet justify replacing the engineered-feature MLP path.",
                    "- Graph-native modeling should remain future work unless a stronger offline graph result appears.",
                ]
            )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
