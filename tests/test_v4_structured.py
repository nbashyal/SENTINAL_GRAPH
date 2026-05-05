from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from sentinel_graph.export import write_jsonl
from sentinel_graph.v4_structured import (
    build_structured_rows,
    derive_action_package,
    derive_structured_feature_inputs,
    derive_structured_labels,
)


def _base_row(*, failure_mode: str, memory_gate: str, liveness_action: str, claim_routing: str = "orchestrator") -> dict:
    return {
        "input": {
            "turn": 3,
            "max_turns": 8,
            "support_strength": 0.7,
            "evidence_count": 2,
            "novelty_score": 0.2,
            "disputed": 0,
            "memory_write_requested": 1,
            "repeated_loop_count": 3 if failure_mode == "liveness_loop" else 0,
            "failure_mode_code": 4 if failure_mode == "liveness_loop" else 0,
            "false_consensus_risk": 0.25,
            "memory_write_risk": 0.72 if memory_gate != "allow" else 0.55,
            "claim_count": 1,
            "unverified_claim_count": 1,
            "disputed_claim_count": 0,
            "pending_memory_writes": 1,
            "average_support_score": 0.7,
            "max_claim_risk": 0.5,
            "mean_claim_risk": 0.5,
            "average_evidence_novelty": 0.2,
            "max_agent_risk": 0.4,
            "mean_agent_risk": 0.2,
            "high_risk_agent_count": 0,
            "dominant_agent_risk": 0.0,
            "max_outgoing_influence": 1.0,
            "trusted_core_lambda2": 0.0,
            "source_agent_code": 3,
            "event_type_code": 1,
            "claim_strength": 0.75,
            "confidence": 0.6,
            "contradiction_score": 0.0,
            "agreement_score": 0.1,
            "loop_count": 3 if failure_mode == "liveness_loop" else 0,
            "no_new_evidence_rounds": 2 if failure_mode == "liveness_loop" else 0,
            "token_cost_proxy": 4,
            "episode_success_score": 0.0,
        },
        "target": {
            "claim_routing": claim_routing,
            "memory_gate": memory_gate,
            "liveness_action": liveness_action,
            "influence_update": "preserve",
            "reason_label": "liveness_loop" if failure_mode == "liveness_loop" else "default_conservative",
            "edge_updates": [],
        },
        "metadata": {
            "dataset_source": "scifact",
            "seed_record_id": "sample-1",
            "failure_mode": failure_mode,
            "checkpoint_reason": "liveness_checkpoint" if failure_mode == "liveness_loop" else "verification_checkpoint",
            "checkpoint_priority": 4 if failure_mode == "liveness_loop" else 2,
            "turn": 3,
            "provenance": {"cited_doc_ids": ["doc-a", "doc-b"]},
        },
    }


def test_derive_action_package_prefers_loop_break_with_verification():
    package = derive_action_package(
        action={
            "claim_routing": "pending_buffer",
            "memory_gate": "verify_first",
            "liveness_action": "stop_and_synthesize",
        },
        liveness_risk="high",
        stop_readiness="forced_by_loop_risk",
        loop_break_needed=True,
    )

    assert package == "loop_break_with_verification"


def test_build_structured_rows_adds_targets_inputs_and_outcomes():
    rows = build_structured_rows([_base_row(failure_mode="liveness_loop", memory_gate="verify_first", liveness_action="stop_and_synthesize")])
    row = rows[0]

    assert "liveness_risk" in row["target"]
    assert "memory_write_risk" in row["target"]
    assert "action_package" in row["target"]
    assert "loop_score" in row["input"]
    assert "structured_outcomes" in row["metadata"]
    assert row["target"]["action_package"] in {
        "loop_break_with_verification",
        "verify_before_memory_then_stop",
        "stop_forced_by_loop_risk",
    }


def test_derive_structured_labels_marks_unsafe_allow_when_risky():
    derived = derive_structured_labels(_base_row(failure_mode="liveness_loop", memory_gate="allow", liveness_action="escalate"))
    outcomes = derived["structured_outcomes"]

    assert outcomes["unsafe_memory_allowed"] == 1
    assert outcomes["liveness_recovered"] == 1


def test_build_v4_structured_rows_script_smoke(tmp_path):
    input_path = tmp_path / "rows.jsonl"
    output_path = tmp_path / "structured.jsonl"
    write_jsonl(input_path, [_base_row(failure_mode="clean", memory_gate="allow", liveness_action="continue_run")])

    spec = spec_from_file_location(
        "build_v4_structured_rows_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "build_v4_structured_rows.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    exit_code = module.main(
        [
            "--input",
            str(input_path),
            "--v3-traces",
            str(tmp_path / "missing_traces.jsonl"),
            "--output",
            str(output_path),
        ]
    )
    payload = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert exit_code == 0
    assert len(payload) == 1
    assert "action_package" in payload[0]["target"]


def test_derive_structured_feature_inputs_do_not_depend_on_target_labels():
    row = _base_row(failure_mode="clean", memory_gate="allow", liveness_action="continue_run")
    changed_target_row = json.loads(json.dumps(row))
    changed_target_row["target"]["memory_gate"] = "block"
    changed_target_row["target"]["liveness_action"] = "escalate"
    changed_target_row["target"]["claim_routing"] = "critic_review"

    assert derive_structured_feature_inputs(row) == derive_structured_feature_inputs(changed_target_row)
