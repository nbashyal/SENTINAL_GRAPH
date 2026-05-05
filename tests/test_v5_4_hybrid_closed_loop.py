from __future__ import annotations

import json
from pathlib import Path

from sentinel_graph.v5_4_hybrid_closed_loop import (
    RUNTIME_BLOCKING_REASON,
    build_runtime_input_audit,
    run_v5_4_hybrid_closed_loop_probe,
)


def test_runtime_input_audit_detects_blocking_leakage_path():
    audit = build_runtime_input_audit(
        model_dir="results/v5_4_graph_native_probe/offline_hybrid_gat_training_v2",
        graph_input="data/v5_4_graph_native_probe/training_graphs_real_v5_4_topology.pt",
        rows_input="data/training_rows_real_v5_1_topology_aligned.jsonl",
    )
    assert audit["status"] == "blocked"
    assert audit["graph_construction_path_matches_offline"] is False
    assert audit["leakage_filters_applied_to_engineered_features"] is True
    assert "reason_label" in audit["blocking_reason"]
    assert audit["number_of_runtime_states_successfully_converted"] == 0


def test_closed_loop_probe_writes_runtime_audit(tmp_path):
    output_dir = tmp_path / "hybrid_closed_loop_probe"
    summary = run_v5_4_hybrid_closed_loop_probe(output_dir=output_dir)
    assert summary["status"] == "blocked"
    audit_path = output_dir / "runtime_input_audit.json"
    assert audit_path.exists()
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert payload["status"] == "blocked"
    assert payload["blocking_reason"] == RUNTIME_BLOCKING_REASON
