from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from sentinel_graph.datasets import load_normalized_records


def _load_script_module(module_name: str, relative_path: str):
    script_path = Path(__file__).resolve().parents[1] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


normalize_scifact = _load_script_module("normalize_scifact", "scripts/normalize_scifact.py")
normalize_pubmedqa = _load_script_module("normalize_pubmedqa", "scripts/normalize_pubmedqa.py")


def test_scifact_normalization_joins_corpus_and_preserves_provenance(tmp_path):
    claims_path = tmp_path / "claims.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    claims_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": 7,
                        "claim": "Example support claim.",
                        "evidence": {"101": [{"sentences": [0, 2], "label": "SUPPORT"}]},
                        "cited_doc_ids": [101],
                    }
                ),
                json.dumps(
                    {
                        "id": 8,
                        "claim": "Missing evidence claim.",
                        "evidence": {},
                        "cited_doc_ids": [999],
                    }
                ),
                json.dumps({"id": 9, "evidence": {}, "cited_doc_ids": []}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    corpus_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "doc_id": 101,
                        "title": "Doc",
                        "abstract": ["Sentence zero.", "Sentence one.", "Sentence two."],
                    }
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rows, summary = normalize_scifact.normalize_scifact_records(claims_path, corpus_path, split="train")

    assert [row["id"] for row in rows] == ["scifact-train-7", "scifact-train-8"]
    assert rows[0]["query"] == "What evidence supports or refutes the claim: Example support claim.?"
    assert rows[0]["evidence"] == ["Sentence zero. Sentence two."]
    assert rows[0]["disputed"] is False
    assert rows[0]["support_strength"] == 0.9
    assert rows[0]["provenance"]["labels"] == ["SUPPORT"]
    assert rows[0]["provenance"]["evidence_sentence_ids"] == {"101": [[0, 2]]}
    assert rows[1]["evidence"] == []
    assert rows[1]["disputed"] is True
    assert rows[1]["support_strength"] == 0.4
    assert summary["normalized_rows"] == 2
    assert summary["skipped_malformed"] == 1
    assert summary["missing_corpus_docs"] == 1


def test_scifact_normalize_cli_writes_jsonl_and_summary(tmp_path, capsys):
    claims_path = tmp_path / "claims.jsonl"
    corpus_path = tmp_path / "corpus.jsonl"
    output_path = tmp_path / "normalized.jsonl"
    claims_path.write_text(
        json.dumps(
            {
                "id": 1,
                "claim": "A supported claim",
                "evidence": {"42": [{"sentences": [0], "label": "SUPPORTS"}]},
                "cited_doc_ids": [42],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus_path.write_text(
        json.dumps({"doc_id": 42, "title": "Title", "abstract": ["Alpha sentence."]}) + "\n",
        encoding="utf-8",
    )

    exit_code = normalize_scifact.main(
        [
            "--claims",
            str(claims_path),
            "--corpus",
            str(corpus_path),
            "--split",
            "train",
            "--output",
            str(output_path),
        ]
    )
    output = capsys.readouterr().out
    rows = load_normalized_records(output_path)

    assert exit_code == 0
    assert rows[0]["dataset_source"] == "scifact"
    assert '"dataset": "scifact"' in output


def test_pubmedqa_normalization_uses_ground_truth_then_falls_back_to_final_decision(tmp_path):
    input_path = tmp_path / "ori_pqal.json"
    ground_truth_path = tmp_path / "test_ground_truth.json"
    input_path.write_text(
        json.dumps(
            {
                "100": {
                    "QUESTION": "Does treatment help?",
                    "CONTEXTS": ["Context one.", "Context two."],
                    "LONG_ANSWER": "Treatment appears to help.",
                    "LABELS": ["BACKGROUND", "RESULTS"],
                    "MESHES": ["Humans"],
                    "YEAR": "2020",
                    "final_decision": "yes",
                },
                "101": {
                    "QUESTION": "Is the result uncertain?",
                    "CONTEXTS": ["Only context."],
                    "LONG_ANSWER": "",
                    "LABELS": ["RESULTS"],
                    "MESHES": [],
                    "YEAR": "2021",
                    "final_decision": "maybe",
                },
                "bad": {
                    "QUESTION": "",
                    "CONTEXTS": ["missing question"],
                },
            }
        ),
        encoding="utf-8",
    )
    ground_truth_path.write_text(json.dumps({"100": "no"}), encoding="utf-8")

    rows, summary = normalize_pubmedqa.normalize_pubmedqa_records(input_path, ground_truth_path)

    assert [row["id"] for row in rows] == ["pubmedqa-100", "pubmedqa-101"]
    assert rows[0]["query"] == "Does treatment help?"
    assert rows[0]["disputed"] is True
    assert rows[0]["support_strength"] == 0.1
    assert rows[0]["provenance"]["answer"] == "no"
    assert rows[0]["provenance"]["answer_source"] == "ground_truth"
    assert rows[1]["claim"] == "For the question 'Is the result uncertain?', the answer is maybe."
    assert rows[1]["support_strength"] == 0.55
    assert rows[1]["provenance"]["answer_source"] == "final_decision"
    assert summary["normalized_rows"] == 2
    assert summary["skipped_malformed"] == 1
    assert summary["labeled_from_ground_truth"] == 1
    assert summary["labeled_from_final_decision"] == 1


def test_pubmedqa_normalize_cli_writes_jsonl_and_summary(tmp_path, capsys):
    input_path = tmp_path / "ori_pqal.json"
    ground_truth_path = tmp_path / "test_ground_truth.json"
    output_path = tmp_path / "normalized.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "200": {
                    "QUESTION": "Can evidence answer this?",
                    "CONTEXTS": ["Context."],
                    "LONG_ANSWER": "Evidence says yes.",
                    "LABELS": [],
                    "MESHES": [],
                    "YEAR": "2022",
                    "final_decision": "yes",
                }
            }
        ),
        encoding="utf-8",
    )
    ground_truth_path.write_text(json.dumps({}), encoding="utf-8")

    exit_code = normalize_pubmedqa.main(
        [
            "--input",
            str(input_path),
            "--ground-truth",
            str(ground_truth_path),
            "--output",
            str(output_path),
        ]
    )
    output = capsys.readouterr().out
    rows = load_normalized_records(output_path)

    assert exit_code == 0
    assert rows[0]["dataset_source"] == "pubmedqa"
    assert '"dataset": "pubmedqa"' in output
