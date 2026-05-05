from __future__ import annotations

import json
import subprocess
import sys

from sentinel_graph.export import read_jsonl
from sentinel_graph.modeling.splits import load_rows, make_iid_episode_split


def test_generate_training_rows_script_writes_parseable_jsonl(tmp_path):
    output_path = tmp_path / "training_rows.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "memory_poisoning",
            "--episodes-per-setting",
            "2",
            "--seed",
            "42",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    rows = read_jsonl(output_path)

    assert result.returncode == 0
    assert payload["generated_rows"] == 4
    assert len(rows) == 4
    assert "input" in rows[0]
    assert "target" in rows[0]
    assert "metadata" in rows[0]


def test_generate_training_rows_script_can_write_splits(tmp_path):
    output_path = tmp_path / "training_rows.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "pubmedqa",
            "--failure-modes",
            "clean",
            "false_consensus",
            "--episodes-per-setting",
            "2",
            "--seed",
            "7",
            "--output",
            str(output_path),
            "--split",
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    train_rows = read_jsonl(tmp_path / "training_rows_train.jsonl")
    val_rows = read_jsonl(tmp_path / "training_rows_val.jsonl")
    test_rows = read_jsonl(tmp_path / "training_rows_test.jsonl")

    assert result.returncode == 0
    assert payload["generated_rows"] == 4
    assert payload["train_rows"] + payload["val_rows"] + payload["test_rows"] == 4
    assert len(train_rows) == payload["train_rows"]
    assert len(val_rows) == payload["val_rows"]
    assert len(test_rows) == payload["test_rows"]


def test_old_generation_cli_still_works(tmp_path):
    output_path = tmp_path / "legacy_rows.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "1",
            "--seed",
            "5",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    rows = read_jsonl(output_path)

    assert payload["generated_rows"] == 1
    assert len(rows) == 1


def test_balanced_generation_is_deterministic(tmp_path):
    output_a = tmp_path / "balanced_a.jsonl"
    output_b = tmp_path / "balanced_b.jsonl"
    common_args = [
        sys.executable,
        "scripts/generate_training_rows.py",
        "--datasets",
        "scifact",
        "--failure-modes",
        "clean",
        "memory_poisoning",
        "false_consensus",
        "--episodes-per-setting",
        "2",
        "--seed",
        "11",
        "--balance-actions",
        "--include-multiple-checkpoints",
    ]
    subprocess.run(
        common_args + ["--output", str(output_a)],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )
    subprocess.run(
        common_args + ["--output", str(output_b)],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    assert read_jsonl(output_a) == read_jsonl(output_b)


def test_perturbations_stay_within_unit_interval(tmp_path):
    output_path = tmp_path / "perturbed_rows.jsonl"
    subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "pubmedqa",
            "--failure-modes",
            "clean",
            "liveness_loop",
            "--episodes-per-setting",
            "1",
            "--seed",
            "9",
            "--include-support-perturbations",
            "--include-multiple-checkpoints",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )
    rows = read_jsonl(output_path)

    assert rows
    for row in rows:
        assert 0.0 <= row["input"]["support_strength"] <= 1.0
        assert 0.0 <= row["input"]["novelty_score"] <= 1.0
        assert 0.0 <= row["input"]["agreement_score"] <= 1.0


def test_multiple_checkpoints_produce_more_rows_than_standard_generation(tmp_path):
    standard_path = tmp_path / "standard.jsonl"
    multi_path = tmp_path / "multi.jsonl"
    standard = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "1",
            "--seed",
            "3",
            "--output",
            str(standard_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )
    multiple = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "1",
            "--seed",
            "3",
            "--include-multiple-checkpoints",
            "--output",
            str(multi_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    standard_payload = json.loads(standard.stdout)
    multi_payload = json.loads(multiple.stdout)

    assert multi_payload["generated_rows"] > standard_payload["generated_rows"]


def test_label_distribution_output_includes_all_target_heads(tmp_path):
    output_path = tmp_path / "distribution_rows.jsonl"
    distribution_path = tmp_path / "distribution.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "false_consensus",
            "--episodes-per-setting",
            "1",
            "--seed",
            "13",
            "--include-multiple-checkpoints",
            "--output-label-distribution",
            str(distribution_path),
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    distribution = json.loads(distribution_path.read_text(encoding="utf-8"))
    rows = read_jsonl(output_path)

    assert {"claim_routing", "memory_gate", "liveness_action", "influence_update", "reason_label", "failure_mode"} <= set(distribution)
    assert payload["label_distribution_path"] == str(distribution_path)
    assert rows[0]["input"]
    assert rows[0]["metadata"]
    assert rows[0]["target"]


def test_generate_training_rows_from_normalized_input_preserves_provenance(tmp_path):
    normalized_path = tmp_path / "normalized.jsonl"
    output_path = tmp_path / "normalized_rows.jsonl"
    normalized_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "scifact-train-10",
                        "query": "What evidence supports or refutes the claim: Claim A?",
                        "claim": "Claim A",
                        "evidence": ["Evidence A"],
                        "support_strength": 0.9,
                        "novelty_score": 0.8,
                        "disputed": False,
                        "domain": "scientific_literature",
                        "dataset_source": "scifact",
                        "provenance": {"source_split": "train", "original_claim_id": 10},
                    }
                ),
                json.dumps(
                    {
                        "id": "pubmedqa-11",
                        "query": "Question B?",
                        "claim": "Claim B",
                        "evidence": ["Context B"],
                        "support_strength": 0.55,
                        "novelty_score": 0.6,
                        "disputed": True,
                        "domain": "biomedicine",
                        "dataset_source": "pubmedqa",
                        "provenance": {"original_id": "11", "answer": "maybe"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--normalized-input",
            str(normalized_path),
            "--failure-modes",
            "clean",
            "false_consensus",
            "--episodes-per-setting",
            "2",
            "--seed",
            "21",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    rows = read_jsonl(output_path)

    assert payload["generated_rows"] == 4
    assert payload["normalized_inputs"] == [str(normalized_path)]
    assert rows[0]["metadata"]["provenance"]
    assert rows[0]["metadata"]["seed_record_id"] in {"scifact-train-10", "pubmedqa-11"}
    assert rows[0]["metadata"]["dataset_source"] in {"scifact", "pubmedqa"}


def test_generate_training_rows_from_two_normalized_inputs_includes_both_datasets_and_unique_episode_ids(tmp_path):
    scifact_path = tmp_path / "scifact_normalized.jsonl"
    pubmedqa_path = tmp_path / "pubmedqa_normalized.jsonl"
    output_path = tmp_path / "mixed_rows.jsonl"
    scifact_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "scifact-train-1",
                        "query": "What evidence supports or refutes the claim: Claim A?",
                        "claim": "Claim A",
                        "evidence": ["Evidence A"],
                        "support_strength": 0.9,
                        "novelty_score": 0.8,
                        "disputed": False,
                        "domain": "scientific_literature",
                        "dataset_source": "scifact",
                        "provenance": {"source_split": "train", "original_claim_id": 1},
                    }
                ),
                json.dumps(
                    {
                        "id": "scifact-train-2",
                        "query": "What evidence supports or refutes the claim: Claim B?",
                        "claim": "Claim B",
                        "evidence": ["Evidence B"],
                        "support_strength": 0.7,
                        "novelty_score": 0.7,
                        "disputed": True,
                        "domain": "scientific_literature",
                        "dataset_source": "scifact",
                        "provenance": {"source_split": "train", "original_claim_id": 2},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pubmedqa_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "pubmedqa-1",
                        "query": "Question A?",
                        "claim": "Claim C",
                        "evidence": ["Context A"],
                        "support_strength": 0.55,
                        "novelty_score": 0.6,
                        "disputed": True,
                        "domain": "biomedicine",
                        "dataset_source": "pubmedqa",
                        "provenance": {"original_id": "1", "answer": "maybe"},
                    }
                ),
                json.dumps(
                    {
                        "id": "pubmedqa-2",
                        "query": "Question B?",
                        "claim": "Claim D",
                        "evidence": ["Context B"],
                        "support_strength": 0.9,
                        "novelty_score": 0.75,
                        "disputed": False,
                        "domain": "biomedicine",
                        "dataset_source": "pubmedqa",
                        "provenance": {"original_id": "2", "answer": "yes"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--normalized-input",
            str(scifact_path),
            "--normalized-input",
            str(pubmedqa_path),
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "4",
            "--seed",
            "5",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    rows = read_jsonl(output_path)
    dataset_sources = {row["metadata"]["dataset_source"] for row in rows}
    trajectory_ids = [row["metadata"]["trajectory_id"] for row in rows]

    assert payload["generated_rows"] == 4
    assert payload["normalized_inputs"] == [str(scifact_path), str(pubmedqa_path)]
    assert dataset_sources == {"scifact", "pubmedqa"}
    assert len(trajectory_ids) == len(set(trajectory_ids))
    assert all(
        trajectory_id.startswith("scifact-scifact-") or trajectory_id.startswith("pubmedqa-pubmedqa-")
        for trajectory_id in trajectory_ids
    )


def test_perturbation_variants_do_not_share_trajectory_id(tmp_path):
    output_path = tmp_path / "variant_rows.jsonl"
    subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--datasets",
            "scifact",
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "1",
            "--seed",
            "5",
            "--include-support-perturbations",
            "--include-multiple-checkpoints",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )
    rows = read_jsonl(output_path)
    trajectory_ids = [row["metadata"]["trajectory_id"] for row in rows]

    assert rows[0]["metadata"]["episode_id"] != rows[0]["metadata"]["trajectory_id"]
    assert len(set(trajectory_ids)) > 1
    assert any(":variant:0" in trajectory_id for trajectory_id in trajectory_ids)
    assert any(":variant:1" in trajectory_id for trajectory_id in trajectory_ids)


def test_split_summary_from_two_normalized_inputs_includes_both_dataset_sources(tmp_path):
    normalized_path = tmp_path / "mixed_normalized.jsonl"
    output_path = tmp_path / "mixed_rows.jsonl"
    normalized_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "scifact-train-1",
                        "query": "What evidence supports or refutes the claim: Claim A?",
                        "claim": "Claim A",
                        "evidence": ["Evidence A"],
                        "support_strength": 0.9,
                        "novelty_score": 0.8,
                        "disputed": False,
                        "domain": "scientific_literature",
                        "dataset_source": "scifact",
                        "provenance": {"source_split": "train", "original_claim_id": 1},
                    }
                ),
                json.dumps(
                    {
                        "id": "pubmedqa-1",
                        "query": "Question A?",
                        "claim": "Claim C",
                        "evidence": ["Context A"],
                        "support_strength": 0.55,
                        "novelty_score": 0.6,
                        "disputed": True,
                        "domain": "biomedicine",
                        "dataset_source": "pubmedqa",
                        "provenance": {"original_id": "1", "answer": "maybe"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/generate_training_rows.py",
            "--normalized-input",
            str(normalized_path),
            "--failure-modes",
            "clean",
            "--episodes-per-setting",
            "2",
            "--seed",
            "8",
            "--output",
            str(output_path),
        ],
        check=True,
        cwd="/Users/nirmalbashyal/SENTINEL-GRAPH",
        capture_output=True,
        text=True,
    )

    split = make_iid_episode_split(load_rows(output_path), seed=42)
    all_distribution = {}
    for split_name in ("train", "val", "test"):
        for dataset_source, count in split["summary"][split_name]["dataset_source_distribution"].items():
            all_distribution[dataset_source] = all_distribution.get(dataset_source, 0) + count

    assert all_distribution == {"pubmedqa": 1, "scifact": 1}
