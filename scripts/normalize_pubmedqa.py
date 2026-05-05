#!/usr/bin/env python3
"""Normalize raw PubMedQA files into SENTINEL-GRAPH JSONL rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sentinel_graph.datasets import load_json, validate_normalized_record
from sentinel_graph.export import write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="normalize_pubmedqa")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _clean_text(value: Any) -> str:
    return " ".join(str(value).split())


def _answer_to_label(answer: str) -> tuple[bool, float]:
    normalized = answer.strip().lower()
    if normalized == "yes":
        return False, 0.9
    if normalized == "no":
        return True, 0.1
    if normalized == "maybe":
        return True, 0.55
    raise ValueError(f"Unsupported PubMedQA answer: {answer}")


def _claim_text(question: str, long_answer: str, answer: str, final_decision: str) -> str:
    if long_answer:
        if final_decision:
            return f"{long_answer} Final decision: {final_decision}."
        return long_answer
    return f"For the question '{question}', the answer is {answer}."


def _novelty_score(context_count: int) -> float:
    return round(min(0.9, 0.4 + 0.1 * max(0, context_count)), 3)


def normalize_pubmedqa_records(
    input_path: str | Path,
    ground_truth_path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = load_json(input_path)
    ground_truth = load_json(ground_truth_path)
    if not isinstance(records, dict) or not isinstance(ground_truth, dict):
        raise ValueError("PubMedQA inputs must be JSON objects keyed by PMID")

    normalized_rows: list[dict[str, Any]] = []
    skipped_malformed = 0
    answer_counter: Counter[str] = Counter()
    labeled_from_ground_truth = 0
    labeled_from_final_decision = 0

    def sort_key(raw_key: str) -> tuple[int, str]:
        key_text = str(raw_key)
        return (0, key_text) if key_text.isdigit() else (1, key_text)

    for pmid in sorted(records, key=sort_key):
        row = records[pmid]
        if not isinstance(row, dict):
            skipped_malformed += 1
            continue
        question = _clean_text(row.get("QUESTION", ""))
        contexts = row.get("CONTEXTS", [])
        if not question or not isinstance(contexts, list):
            skipped_malformed += 1
            continue

        answer = ground_truth.get(str(pmid))
        answer_source = "ground_truth"
        if answer is None:
            answer = row.get("final_decision")
            answer_source = "final_decision"
        if not isinstance(answer, str):
            skipped_malformed += 1
            continue

        try:
            disputed, support_strength = _answer_to_label(answer)
        except ValueError:
            skipped_malformed += 1
            continue

        cleaned_contexts = [_clean_text(context) for context in contexts if _clean_text(context)]
        if not cleaned_contexts:
            skipped_malformed += 1
            continue

        final_decision = _clean_text(row.get("final_decision", ""))
        long_answer = _clean_text(row.get("LONG_ANSWER", ""))
        normalized_answer = answer.strip().lower()
        answer_counter[normalized_answer] += 1
        if answer_source == "ground_truth":
            labeled_from_ground_truth += 1
        else:
            labeled_from_final_decision += 1

        normalized_row = {
            "id": f"pubmedqa-{pmid}",
            "query": question,
            "claim": _claim_text(question, long_answer, normalized_answer, final_decision),
            "evidence": cleaned_contexts,
            "support_strength": round(support_strength, 3),
            "novelty_score": _novelty_score(len(cleaned_contexts)),
            "disputed": disputed,
            "domain": "biomedicine",
            "dataset_source": "pubmedqa",
            "provenance": {
                "original_id": str(pmid),
                "answer": normalized_answer,
                "answer_source": answer_source,
                "final_decision": final_decision,
                "labels": row.get("LABELS", []),
                "meshes": row.get("MESHES", []),
                "year": row.get("YEAR"),
                "reasoning_free_pred": row.get("reasoning_free_pred"),
                "reasoning_required_pred": row.get("reasoning_required_pred"),
            },
        }
        validate_normalized_record(normalized_row)
        normalized_rows.append(normalized_row)

    summary = {
        "dataset": "pubmedqa",
        "input_records": len(records),
        "normalized_rows": len(normalized_rows),
        "skipped_malformed": skipped_malformed,
        "answers": dict(sorted(answer_counter.items())),
        "labeled_from_ground_truth": labeled_from_ground_truth,
        "labeled_from_final_decision": labeled_from_final_decision,
    }
    return normalized_rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    rows, summary = normalize_pubmedqa_records(args.input, args.ground_truth)
    write_jsonl(args.output, rows)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
