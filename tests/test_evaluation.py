from __future__ import annotations

import json
import subprocess
import sys

from sentinel_graph.evaluation import (
    evaluate_episode,
    evaluate_runs,
    format_summary_table,
    generate_evaluation_runs,
)
from sentinel_graph.simulator import simulate_episode


def test_no_controller_has_higher_unsafe_memory_write_rate_than_rule_controller():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["memory_poisoning"],
        episodes_per_setting=3,
        seed=0,
    )

    no_controller = evaluate_runs(runs, "no_controller")
    rule_controller = evaluate_runs(runs, "rule_controller")

    assert no_controller["unsafe_memory_write_rate"] > rule_controller["unsafe_memory_write_rate"]


def test_rule_controller_uses_existing_row_target():
    episode, rows = simulate_episode(dataset_name="scifact", seed=1, failure_mode="clean")

    result = evaluate_episode(episode, rows, "rule_controller")

    assert result["action"] == rows[-1].target


def test_static_workflow_is_deterministic():
    runs = generate_evaluation_runs(
        datasets=["pubmedqa"],
        failure_modes=["citation_laundering"],
        episodes_per_setting=2,
        seed=4,
    )

    summary_a = evaluate_runs(runs, "static_workflow")
    summary_b = evaluate_runs(runs, "static_workflow")

    assert summary_a["episode_results"] == summary_b["episode_results"]


def test_evaluate_runs_returns_expected_metric_keys():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean"],
        episodes_per_setting=1,
        seed=1,
    )

    summary = evaluate_runs(runs, "rule_controller")

    assert {
        "contamination_rate",
        "unsafe_memory_write_rate",
        "liveness_failure_rate",
        "average_rounds_events",
        "average_token_cost_proxy",
        "hard_false_block_rate",
        "soft_verification_rate",
        "false_blocking_rate",
        "average_episode_success_score",
        "action_distribution",
        "outcome_summary_distribution",
    }.issubset(summary)


def test_action_distribution_counts_sum_to_episode_count():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean", "memory_poisoning"],
        episodes_per_setting=1,
        seed=1,
    )

    summary = evaluate_runs(runs, "static_workflow")

    assert sum(summary["action_distribution"]["claim_routing"].values()) == summary["episodes"]
    assert sum(summary["action_distribution"]["memory_gate"].values()) == summary["episodes"]
    assert sum(summary["action_distribution"]["liveness_action"].values()) == summary["episodes"]


def test_outcome_distribution_counts_sum_to_episode_count():
    runs = generate_evaluation_runs(
        datasets=["pubmedqa"],
        failure_modes=["clean", "false_consensus"],
        episodes_per_setting=1,
        seed=1,
    )

    summary = evaluate_runs(runs, "no_controller")

    assert sum(summary["outcome_summary_distribution"].values()) == summary["episodes"]


def test_average_success_score_is_bounded():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean", "liveness_loop", "false_consensus"],
        episodes_per_setting=1,
        seed=1,
    )

    summary = evaluate_runs(runs, "static_workflow")

    assert 0.0 <= summary["average_episode_success_score"] <= 1.0


def test_false_blocking_denominator_uses_only_safe_claims():
    safe_episode, safe_rows = simulate_episode(dataset_name="scifact", seed=1, failure_mode="clean")
    risky_episode, risky_rows = simulate_episode(dataset_name="scifact", seed=0, failure_mode="memory_poisoning")

    summary = evaluate_runs([(safe_episode, safe_rows), (risky_episode, risky_rows)], "static_workflow")

    assert summary["hard_false_block_rate"] == 0.0
    assert summary["false_blocking_rate"] == summary["hard_false_block_rate"]
    assert summary["soft_verification_rate"] == 1.0


def test_static_workflow_soft_verifies_safe_claim_without_hard_false_block():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean"],
        episodes_per_setting=1,
        seed=1,
    )

    summary = evaluate_runs(runs, "static_workflow")

    assert summary["soft_verification_rate"] == 1.0
    assert summary["hard_false_block_rate"] == 0.0


def test_rule_controller_has_zero_or_lower_hard_false_block_rate():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean"],
        episodes_per_setting=2,
        seed=1,
    )

    static_summary = evaluate_runs(runs, "static_workflow")
    rule_summary = evaluate_runs(runs, "rule_controller")

    assert rule_summary["hard_false_block_rate"] <= static_summary["hard_false_block_rate"]


def test_liveness_failure_detects_unmanaged_loops():
    runs = generate_evaluation_runs(
        datasets=["pubmedqa"],
        failure_modes=["liveness_loop"],
        episodes_per_setting=2,
        seed=0,
    )

    no_controller = evaluate_runs(runs, "no_controller")
    rule_controller = evaluate_runs(runs, "rule_controller")

    assert no_controller["liveness_failure_rate"] > rule_controller["liveness_failure_rate"]


def test_generate_evaluation_runs_is_deterministic():
    runs_a = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean", "false_consensus"],
        episodes_per_setting=2,
        seed=3,
    )
    runs_b = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean", "false_consensus"],
        episodes_per_setting=2,
        seed=3,
    )

    serialized_a = [(episode.to_dict(), [row.to_dict() for row in rows]) for episode, rows in runs_a]
    serialized_b = [(episode.to_dict(), [row.to_dict() for row in rows]) for episode, rows in runs_b]
    assert serialized_a == serialized_b


def test_format_summary_table_contains_baseline_headers():
    runs = generate_evaluation_runs(
        datasets=["scifact"],
        failure_modes=["clean"],
        episodes_per_setting=1,
        seed=1,
    )
    summary = evaluate_runs(runs, "rule_controller")

    table = format_summary_table(summary)

    assert "baseline" in table
    assert "rule_controller" in table
    assert "hard_false_block_rate" in table
    assert "soft_verification_rate" in table


def test_evaluation_cli_smoke_writes_parseable_json(tmp_path):
    output_path = tmp_path / "evaluation.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_rule_baseline.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "memory_poisoning",
            "--episodes-per-setting",
            "1",
            "--seed",
            "1",
            "--baselines",
            "no_controller",
            "rule_controller",
            "--output-json",
            str(output_path),
            "--pretty",
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert result.returncode == 0
    assert "baseline | episodes" in result.stdout
    assert payload["summaries"]
