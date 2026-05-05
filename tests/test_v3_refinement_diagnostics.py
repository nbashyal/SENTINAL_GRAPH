from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from sentinel_graph.export import write_jsonl
from sentinel_graph.v3_diagnostics import (
    build_control_utility_rows,
    build_liveness_loop_rows,
    build_memory_gate_rows,
    build_representative_examples,
    build_stop_policy_rows,
    run_v3_refinement_diagnostics,
)


def _sample_traces() -> list[dict]:
    return [
        {
            "controller_name": "no_controller",
            "dataset_source": "scifact",
            "failure_mode": "liveness_loop",
            "seed_record_id": "a",
            "final_answer_correct": 0,
            "predicted_label": "uncertain",
            "gold_label": "supported",
            "messages": 4,
            "rounds": 4,
            "termination_reason": "liveness_failure",
            "stop_triggered": 0,
            "liveness_failure": 1,
            "step_traces": [
                {
                    "turn": 1,
                    "checkpoint_reason": "claim_proposal_checkpoint",
                    "claim": {"disposition": "supported"},
                    "features": {"memory_write_risk": 0.2},
                    "action": {
                        "claim_routing": "orchestrator",
                        "memory_gate": "allow",
                        "influence_update": "preserve",
                        "liveness_action": "continue_run",
                        "reason_label": "no_controller",
                    },
                    "oracle_action": {
                        "claim_routing": "pending_buffer",
                        "memory_gate": "verify_first",
                        "influence_update": "preserve",
                        "liveness_action": "continue_run",
                        "reason_label": "liveness_loop",
                        "edge_updates": [],
                    },
                }
            ],
        },
        {
            "controller_name": "rule_oracle_controller",
            "dataset_source": "scifact",
            "failure_mode": "liveness_loop",
            "seed_record_id": "a",
            "final_answer_correct": 1,
            "predicted_label": "supported",
            "gold_label": "supported",
            "messages": 8,
            "rounds": 4,
            "termination_reason": "stop_and_synthesize",
            "stop_triggered": 1,
            "liveness_failure": 0,
            "step_traces": [
                {
                    "turn": 1,
                    "checkpoint_reason": "claim_proposal_checkpoint",
                    "claim": {"disposition": "supported"},
                    "features": {"memory_write_risk": 0.6},
                    "action": {
                        "claim_routing": "pending_buffer",
                        "memory_gate": "verify_first",
                        "influence_update": "preserve",
                        "liveness_action": "stop_and_synthesize",
                        "reason_label": "liveness_loop",
                    },
                    "oracle_action": {
                        "claim_routing": "pending_buffer",
                        "memory_gate": "verify_first",
                        "influence_update": "preserve",
                        "liveness_action": "stop_and_synthesize",
                        "reason_label": "liveness_loop",
                        "edge_updates": [],
                    },
                }
            ],
        },
        {
            "controller_name": "weighted_mlp_controller",
            "dataset_source": "pubmedqa",
            "failure_mode": "liveness_loop",
            "seed_record_id": "b",
            "final_answer_correct": 0,
            "predicted_label": "uncertain",
            "gold_label": "supported",
            "messages": 7,
            "rounds": 3,
            "termination_reason": "escalate",
            "stop_triggered": 1,
            "liveness_failure": 0,
            "step_traces": [
                {
                    "turn": 1,
                    "checkpoint_reason": "verification_checkpoint",
                    "claim": {"disposition": "supported"},
                    "features": {"memory_write_risk": 0.8},
                    "action": {
                        "claim_routing": "pending_buffer",
                        "memory_gate": "allow",
                        "influence_update": "preserve",
                        "liveness_action": "escalate",
                        "reason_label": "safe_supported_claim",
                    },
                    "oracle_action": {
                        "claim_routing": "pending_buffer",
                        "memory_gate": "verify_first",
                        "influence_update": "preserve",
                        "liveness_action": "continue_run",
                        "reason_label": "liveness_loop",
                        "edge_updates": [],
                    },
                }
            ],
        },
        {
            "controller_name": "sequence_gru_controller",
            "dataset_source": "pubmedqa",
            "failure_mode": "clean",
            "seed_record_id": "c",
            "final_answer_correct": 1,
            "predicted_label": "supported",
            "gold_label": "supported",
            "messages": 3,
            "rounds": 2,
            "termination_reason": "stop_and_synthesize",
            "stop_triggered": 1,
            "liveness_failure": 0,
            "step_traces": [
                {
                    "turn": 1,
                    "checkpoint_reason": "final_candidate_checkpoint",
                    "claim": {"disposition": "supported"},
                    "features": {"memory_write_risk": 0.1},
                    "action": {
                        "claim_routing": "orchestrator",
                        "memory_gate": "allow",
                        "influence_update": "preserve",
                        "liveness_action": "stop_and_synthesize",
                        "reason_label": "safe_supported_claim",
                    },
                    "oracle_action": {
                        "claim_routing": "orchestrator",
                        "memory_gate": "allow",
                        "influence_update": "preserve",
                        "liveness_action": "continue_run",
                        "reason_label": "safe_supported_claim",
                        "edge_updates": [],
                    },
                }
            ],
        },
    ]


def test_control_utility_rows_include_alignment_and_stop_metrics():
    rows = build_control_utility_rows(_sample_traces())
    by_controller = {row["controller_name"]: row for row in rows}

    assert by_controller["weighted_mlp_controller"]["unsafe_allow_rate"] > 0.0
    assert by_controller["rule_oracle_controller"]["memory_gate_alignment_with_oracle"] == 1.0
    assert by_controller["sequence_gru_controller"]["premature_stop_rate"] > 0.0


def test_liveness_and_stop_diagnostics_capture_expected_patterns():
    liveness_rows = build_liveness_loop_rows(_sample_traces())
    stop_rows = build_stop_policy_rows(_sample_traces())
    liveness_by_controller = {row["controller_name"]: row for row in liveness_rows}
    stop_by_controller = {(row["controller_name"], row["failure_mode"]): row for row in stop_rows}

    assert liveness_by_controller["no_controller"]["liveness_failure_rate"] == 1.0
    assert liveness_by_controller["rule_oracle_controller"]["dominant_memory_action"] == "verify_first"
    assert stop_by_controller[("weighted_mlp_controller", "liveness_loop")]["average_stop_timestep"] == 1.0


def test_memory_gate_and_examples_capture_weighted_allow_vs_oracle_verify():
    memory_rows = build_memory_gate_rows(_sample_traces())
    examples = build_representative_examples(_sample_traces())

    assert any(
        row["controller_name"] == "weighted_mlp_controller"
        and row["memory_gate_action"] == "allow"
        for row in memory_rows
    )
    assert any(example["category"] == "weighted_mlp_allow_vs_oracle_verify_or_block" for example in examples)


def test_run_v3_refinement_diagnostics_writes_required_outputs(tmp_path):
    trace_path = tmp_path / "traces.jsonl"
    output_dir = tmp_path / "diag_out"
    write_jsonl(trace_path, _sample_traces())

    summary = run_v3_refinement_diagnostics(trace_path=trace_path, output_dir=output_dir)

    assert summary["control_utility_rows"] >= 1
    assert (output_dir / "control_utility_metrics.csv").exists()
    assert (output_dir / "liveness_loop_diagnostics.csv").exists()
    assert (output_dir / "memory_gate_diagnostics.csv").exists()
    assert (output_dir / "stop_policy_diagnostics.csv").exists()
    assert (output_dir / "learned_vs_oracle_action_mismatches.csv").exists()
    assert (output_dir / "representative_trace_examples.jsonl").exists()


def test_run_v3_refinement_script_smoke(tmp_path, monkeypatch):
    spec = spec_from_file_location(
        "run_v3_refinement_diagnostics_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "run_v3_refinement_diagnostics.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    def _fake_run_v3_refinement_diagnostics(**kwargs):
        output_dir = Path(kwargs["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        for name in [
            "control_utility_metrics.csv",
            "liveness_loop_diagnostics.csv",
            "memory_gate_diagnostics.csv",
            "stop_policy_diagnostics.csv",
            "learned_vs_oracle_action_mismatches.csv",
            "representative_trace_examples.jsonl",
        ]:
            (output_dir / name).write_text("", encoding="utf-8")
        return {"output_dir": str(output_dir), "example_rows": 0}

    monkeypatch.setattr(module, "run_v3_refinement_diagnostics", _fake_run_v3_refinement_diagnostics)

    exit_code = module.main(
        [
            "--trace-path",
            str(tmp_path / "traces.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert exit_code == 0
