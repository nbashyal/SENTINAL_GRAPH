from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sentinel_graph.closed_loop import (
    load_learned_controller,
    normalize_controller_name,
    run_closed_loop_episode,
    run_closed_loop_evaluation,
)
from sentinel_graph.datasets import map_normalized_record_to_episode


def _seed_episode(record_id: str, *, dataset_source: str, disputed: bool = False):
    record = {
        "id": record_id,
        "query": f"Question for {record_id}?",
        "claim": f"Claim for {record_id}",
        "evidence": [f"Evidence A for {record_id}", f"Evidence B for {record_id}"],
        "support_strength": 0.85 if not disputed else 0.35,
        "novelty_score": 0.7,
        "disputed": disputed,
        "domain": "biomedicine",
        "dataset_source": dataset_source,
        "provenance": {"raw_id": record_id},
    }
    return map_normalized_record_to_episode(record)


def test_normalize_controller_name_supports_static_alias():
    assert normalize_controller_name("static_majority") == "static_majority_or_static_aggregation"
    assert normalize_controller_name("static_majority_or_static_aggregation") == "static_majority_or_static_aggregation"


def test_run_closed_loop_episode_static_alias_produces_trace():
    episode = _seed_episode("scifact-1", dataset_source="scifact")
    result = run_closed_loop_episode(
        episode,
        controller_name="static_majority",
        failure_mode="clean",
        seed=42,
        majority_action={
            "claim_routing": "orchestrator",
            "memory_gate": "allow",
            "influence_update": "preserve",
            "liveness_action": "continue_run",
            "reason_label": "default_conservative",
        },
        learned_runtimes={},
    )

    assert result["controller_name"] == "static_majority_or_static_aggregation"
    assert result["rounds"] >= 1
    assert result["messages"] >= result["rounds"]
    assert result["step_traces"][0]["checkpoint_reason"] == "claim_proposal_checkpoint"


def test_run_closed_loop_evaluation_writes_required_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sentinel_graph.closed_loop.load_real_seed_episodes",
        lambda max_episodes_per_dataset=None: [
            _seed_episode("scifact-1", dataset_source="scifact"),
            _seed_episode("pubmedqa-1", dataset_source="pubmedqa", disputed=True),
        ],
    )
    output_dir = tmp_path / "v3_eval"

    summary = run_closed_loop_evaluation(
        output_dir=output_dir,
        controllers=[
            "no_controller",
            "static_majority_or_static_aggregation",
            "rule_oracle_controller",
        ],
        failure_modes=["clean", "false_consensus"],
        seed=11,
        max_rounds=2,
    )

    assert summary["episodes_evaluated"] == 12
    assert (output_dir / "per_episode_traces.jsonl").exists()
    assert (output_dir / "aggregate_metrics.json").exists()
    assert (output_dir / "aggregate_metrics.csv").exists()
    assert (output_dir / "controller_comparison.csv").exists()
    assert (output_dir / "by_dataset_metrics.csv").exists()
    assert (output_dir / "by_failure_mode_metrics.csv").exists()
    assert (output_dir / "by_dataset_failure_mode_metrics.csv").exists()
    assert (output_dir / "action_distribution.csv").exists()
    assert (output_dir / "termination_distribution.csv").exists()
    assert (output_dir / "learned_vs_oracle_diagnostics.csv").exists()

    payload = json.loads((output_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert payload["config"]["max_rounds"] == 2
    assert payload["config"]["episodes_per_dataset_per_failure_mode"] is None
    assert sorted(payload["controller_metrics"]) == [
        "no_controller",
        "rule_oracle_controller",
        "static_majority_or_static_aggregation",
    ]
    assert payload["controller_metrics"]["no_controller"]["accuracy_by_dataset"]["pubmedqa"] in {0.0, 1.0}
    assert "false_consensus" in payload["controller_metrics"]["rule_oracle_controller"]["accuracy_by_failure_mode"]


def test_weighted_mlp_closed_loop_smoke_runs():
    episode = _seed_episode("scifact-mlp", dataset_source="scifact")
    learned_runtime = load_learned_controller("weighted_mlp_controller")
    result = run_closed_loop_episode(
        episode,
        controller_name="weighted_mlp_controller",
        failure_mode="clean",
        seed=7,
        majority_action={
            "claim_routing": "orchestrator",
            "memory_gate": "allow",
            "influence_update": "preserve",
            "liveness_action": "continue_run",
            "reason_label": "default_conservative",
        },
        learned_runtimes={"weighted_mlp_controller": learned_runtime},
    )

    assert result["controller_name"] == "weighted_mlp_controller"
    assert result["predicted_label"] in {"supported", "disputed", "uncertain"}


def test_run_v3_closed_loop_script_smoke(tmp_path, monkeypatch):
    spec = spec_from_file_location(
        "run_v3_closed_loop_script",
        str(Path(__file__).resolve().parents[1] / "scripts" / "run_v3_closed_loop.py"),
    )
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    def _fake_run_closed_loop_evaluation(**kwargs):
        output_dir = Path(kwargs["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "per_episode_traces.jsonl").write_text("", encoding="utf-8")
        (output_dir / "aggregate_metrics.json").write_text("{}", encoding="utf-8")
        (output_dir / "aggregate_metrics.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "controller_comparison.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "by_dataset_metrics.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "by_failure_mode_metrics.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "by_dataset_failure_mode_metrics.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "action_distribution.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "termination_distribution.csv").write_text("controller_name\n", encoding="utf-8")
        (output_dir / "learned_vs_oracle_diagnostics.csv").write_text("controller_name\n", encoding="utf-8")
        return {"output_dir": str(output_dir), "controllers": kwargs["controllers"], "episodes_evaluated": 0, "aggregate_metrics": {}}

    monkeypatch.setattr(module, "run_closed_loop_evaluation", _fake_run_closed_loop_evaluation)

    exit_code = module.main(
        [
            "--output-dir",
            str(tmp_path / "script_out"),
            "--max-episodes-per-dataset",
            "1",
            "--episodes-per-dataset-per-failure-mode",
            "2",
            "--seed",
            "5",
        ]
    )

    assert exit_code == 0
