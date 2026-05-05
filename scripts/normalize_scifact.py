#!/usr/bin/env python3
"""Normalize raw SciFact files into SENTINEL-GRAPH JSONL rows."""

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

from sentinel_graph.datasets import load_jsonl, validate_normalized_record
from sentinel_graph.export import write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="normalize_scifact")
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    corpus_rows = load_jsonl(path)
    return {
        str(row["doc_id"]): row
        for row in corpus_rows
        if isinstance(row, dict) and "doc_id" in row
    }


def _clean_text(value: Any) -> str:
    return " ".join(str(value).split())


def _join_abstract(abstract_sentences: list[Any]) -> str:
    cleaned = [_clean_text(sentence) for sentence in abstract_sentences if _clean_text(sentence)]
    return " ".join(cleaned)


def _sentence_evidence(doc_row: dict[str, Any], sentence_ids: list[int]) -> str:
    abstract = doc_row.get("abstract", [])
    if not isinstance(abstract, list):
        return ""
    selected = [
        _clean_text(abstract[sentence_index])
        for sentence_index in sentence_ids
        if isinstance(sentence_index, int) and 0 <= sentence_index < len(abstract)
    ]
    return " ".join(sentence for sentence in selected if sentence)


def _normalize_label(labels: list[str], has_missing_evidence: bool) -> tuple[bool, float, str]:
    normalized_labels = {label.upper() for label in labels if label}
    if normalized_labels & {"SUPPORT", "SUPPORTS"}:
        return False, 0.9, "support"
    if normalized_labels & {"CONTRADICT", "REFUTES"}:
        return True, 0.1, "contradict"
    if normalized_labels & {"NOT_ENOUGH_INFO"}:
        return True, 0.45, "not_enough_info"
    if has_missing_evidence:
        return True, 0.4, "missing_evidence"
    return True, 0.45, "unlabeled"


def _novelty_score(evidence_count: int, sentence_evidence_count: int) -> float:
    if sentence_evidence_count > 0:
        return 0.85
    if evidence_count > 0:
        return 0.65
    return 0.25


def normalize_scifact_records(
    claims_path: str | Path,
    corpus_path: str | Path,
    *,
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    corpus_by_id = load_corpus(corpus_path)
    normalized_rows: list[dict[str, Any]] = []
    label_counter: Counter[str] = Counter()
    skipped_malformed = 0
    missing_corpus_docs = 0

    for line_number, row in enumerate(load_jsonl(claims_path), start=1):
        if not isinstance(row, dict) or "id" not in row or "claim" not in row:
            skipped_malformed += 1
            continue

        claim_id = row["id"]
        claim_text = _clean_text(row.get("claim", ""))
        if not claim_text:
            skipped_malformed += 1
            continue

        evidence_map = row.get("evidence", {})
        if evidence_map is None:
            evidence_map = {}
        if not isinstance(evidence_map, dict):
            skipped_malformed += 1
            continue

        cited_doc_ids = [str(doc_id) for doc_id in row.get("cited_doc_ids", [])]
        evidence_texts: list[str] = []
        evidence_doc_ids: list[str] = []
        evidence_sentence_ids: dict[str, list[list[int]]] = {}
        labels: list[str] = []
        sentence_evidence_count = 0

        ordered_doc_ids = list(evidence_map)
        for cited_doc_id in cited_doc_ids:
            if cited_doc_id not in evidence_map:
                ordered_doc_ids.append(cited_doc_id)

        seen_doc_ids: set[str] = set()
        for raw_doc_id in ordered_doc_ids:
            doc_id = str(raw_doc_id)
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            doc_row = corpus_by_id.get(doc_id)
            if doc_row is None:
                missing_corpus_docs += 1
                continue

            sentence_groups: list[list[int]] = []
            doc_labels: list[str] = []
            for evidence_entry in evidence_map.get(raw_doc_id, evidence_map.get(doc_id, [])) or []:
                if not isinstance(evidence_entry, dict):
                    continue
                sentence_ids = evidence_entry.get("sentences", [])
                if isinstance(sentence_ids, list):
                    normalized_sentence_ids = [sentence_id for sentence_id in sentence_ids if isinstance(sentence_id, int)]
                    if normalized_sentence_ids:
                        sentence_groups.append(normalized_sentence_ids)
                label = evidence_entry.get("label")
                if label is not None:
                    doc_labels.append(str(label))

            doc_evidence_parts: list[str] = []
            for sentence_ids in sentence_groups:
                sentence_text = _sentence_evidence(doc_row, sentence_ids)
                if sentence_text:
                    doc_evidence_parts.append(sentence_text)
                    sentence_evidence_count += 1
            if not doc_evidence_parts:
                abstract_text = _join_abstract(doc_row.get("abstract", []))
                if abstract_text:
                    doc_evidence_parts.append(abstract_text)

            combined_doc_text = " ".join(part for part in doc_evidence_parts if part)
            if combined_doc_text:
                evidence_texts.append(combined_doc_text)
                evidence_doc_ids.append(doc_id)
                evidence_sentence_ids[doc_id] = sentence_groups
            labels.extend(doc_labels)

        disputed, support_strength, label_bucket = _normalize_label(
            labels,
            has_missing_evidence=not evidence_texts,
        )
        label_counter[label_bucket] += 1

        normalized_row = {
            "id": f"scifact-{split}-{claim_id}",
            "query": f"What evidence supports or refutes the claim: {claim_text}?",
            "claim": claim_text,
            "evidence": evidence_texts,
            "support_strength": round(support_strength, 3),
            "novelty_score": _novelty_score(len(evidence_texts), sentence_evidence_count),
            "disputed": disputed,
            "domain": "scientific_literature",
            "dataset_source": "scifact",
            "provenance": {
                "source_split": split,
                "original_claim_id": claim_id,
                "cited_doc_ids": cited_doc_ids,
                "matched_doc_ids": evidence_doc_ids,
                "labels": labels,
                "evidence_sentence_ids": evidence_sentence_ids,
                "raw_line_number": line_number,
            },
        }
        validate_normalized_record(normalized_row)
        normalized_rows.append(normalized_row)

    summary = {
        "dataset": "scifact",
        "split": split,
        "input_claims": len(load_jsonl(claims_path)),
        "normalized_rows": len(normalized_rows),
        "skipped_malformed": skipped_malformed,
        "missing_corpus_docs": missing_corpus_docs,
        "label_buckets": dict(sorted(label_counter.items())),
    }
    return normalized_rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    rows, summary = normalize_scifact_records(args.claims, args.corpus, split=args.split)
    write_jsonl(args.output, rows)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
