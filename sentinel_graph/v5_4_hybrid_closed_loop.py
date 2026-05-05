"""Audit-only closed-loop wrapper for the isolated V5.4 hybrid GAT probe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .v5_4_hybrid_gat import (
    build_joined_splits,
    filter_engineered_feature_keys,
    load_aligned_topology_rows,
    load_raw_graph_dataset,
)


RUNTIME_BLOCKING_REASON = (
    "Blocked: the offline graph-native dataset encodes node-level harmful-agent indicators "
    "derived from oracle-side target fields during graph construction. An exact runtime "
    "reconstruction would therefore require target-side information such as reason_label "
    "and influence_update, which is not allowed in closed loop."
)


def build_runtime_input_audit(
    *,
    model_dir: str | Path,
    graph_input: str | Path,
    rows_input: str | Path,
) -> dict[str, Any]:
    model_path = Path(model_dir)
    config = json.loads((model_path / "model_config.json").read_text(encoding="utf-8"))
    graph_payload = load_raw_graph_dataset(graph_input)
    rows = load_aligned_topology_rows(rows_input)
    join_audit, _joined_splits = build_joined_splits(graph_payload, rows)
    engineered_feature_keys = filter_engineered_feature_keys(rows)

    return {
        "status": "blocked",
        "blocking_reason": RUNTIME_BLOCKING_REASON,
        "node_feature_dimension": len(graph_payload["node_feature_names"]),
        "edge_feature_dimension": len(graph_payload["edge_feature_names"]),
        "engineered_feature_dimension": len(engineered_feature_keys),
        "engineered_feature_keys": engineered_feature_keys,
        "feature_standardization_loaded_correctly": False,
        "feature_standardization_status": (
            "No scaler artifact was saved for the offline hybrid run; it would need to be reconstructed from the "
            "training split, but the graph branch is already blocked on oracle-derived node features."
        ),
        "graph_construction_path_matches_offline": False,
        "graph_construction_status": (
            "Offline graph construction used oracle-dependent harmful-agent tagging via prepare_topology_step/infer_harmful_agents."
        ),
        "leakage_filters_applied_to_engineered_features": True,
        "blocked_node_features": ["is_harmful"],
        "conditionally_safe_node_features": ["is_productive"],
        "number_of_runtime_states_successfully_converted": 0,
        "join_audit": join_audit,
        "model_config_excerpt": {
            "hidden_dim": config.get("hidden_dim"),
            "engineered_hidden_dim": config.get("engineered_hidden_dim"),
            "num_heads": config.get("num_heads"),
            "fusion": config.get("fusion"),
        },
    }


def run_v5_4_hybrid_closed_loop_probe(
    *,
    model_dir: str | Path = "results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2",
    graph_input: str | Path = "data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt",
    rows_input: str | Path = "data/training_rows_real_v5_1_topology_aligned.jsonl",
    output_dir: str | Path = "results/v5_4_graph_native_probe/closed_loop_hybrid_gat_v2_concat",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    audit = build_runtime_input_audit(
        model_dir=model_dir,
        graph_input=graph_input,
        rows_input=rows_input,
    )
    (output_path / "runtime_input_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "status": "blocked",
        "output_dir": str(output_path),
        "runtime_input_audit": audit,
    }
