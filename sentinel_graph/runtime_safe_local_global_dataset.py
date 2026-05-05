"""Runtime-safe local-global graph-control dataset builder."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .export import read_jsonl, write_jsonl
from .runtime_safe_graph_dataset import (
    EDGE_FEATURE_NAMES,
    FORBIDDEN_INPUT_FEATURE_NAMES,
    FORBIDDEN_INPUT_SUBSTRINGS,
    NODE_FEATURE_NAMES,
)


LOCAL_GLOBAL_DATASET_VERSION = "runtime_safe_local_global_control_v1"
DEFAULT_CONTROLLER_NAME = "v5_1_learned_mlp_topology_controller"
REQUIRED_RECORD_FIELDS = {
    "graph_id",
    "trajectory_id",
    "episode_id",
    "dataset",
    "failure_mode",
    "timestep",
    "node_ids",
    "node_features",
    "node_feature_names",
    "edge_index",
    "edge_features",
    "edge_feature_names",
    "current_node_weights",
    "current_edge_weights",
    "graph_level_topology_action_label",
    "local_labels",
    "global_labels",
    "metadata",
}


def _trajectory_base(trajectory_id: str) -> str:
    return str(trajectory_id).split(":v5_topology:")[0]


def _safe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _outcome_bucket(*, final_answer_correct: bool | None, liveness_failure: bool | None, row_outcome_summary: str | None) -> str:
    if liveness_failure:
        return "liveness_failure"
    if final_answer_correct is True:
        return "success"
    if final_answer_correct is False:
        return "failure"
    if row_outcome_summary:
        summary = row_outcome_summary.lower()
        if "liveness" in summary:
            return "liveness_failure"
        if "success" in summary:
            return "success"
        if "failure" in summary or "unsafe" in summary:
            return "failure"
    return "unknown"


def _productive_indices(record: dict[str, Any]) -> list[int]:
    if "is_productive_candidate" not in record["node_feature_names"]:
        return []
    idx = record["node_feature_names"].index("is_productive_candidate")
    return [i for i, feat in enumerate(record["node_features"]) if float(feat[idx]) > 0.5]


def _risk_indices(record: dict[str, Any]) -> list[int]:
    if "is_risk_candidate" not in record["node_feature_names"]:
        return []
    idx = record["node_feature_names"].index("is_risk_candidate")
    return [i for i, feat in enumerate(record["node_features"]) if float(feat[idx]) > 0.5]


def _derive_local_global_flags(record: dict[str, Any]) -> tuple[bool | None, bool | None]:
    local_labels = record["local_labels"]
    node_delta_labels = local_labels.get("node_delta_labels") or []
    productive = _productive_indices(record)
    risks = _risk_indices(record)
    productive_increased = any(
        idx < len(node_delta_labels) and str(node_delta_labels[idx]) == "amplify" for idx in productive
    ) if productive else None
    harmful_reduced = any(
        idx < len(node_delta_labels) and str(node_delta_labels[idx]) in {"dampen", "quarantine"} for idx in risks
    ) if risks else None
    return productive_increased, harmful_reduced


def _feature_missing_and_constant(records: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    missing: dict[str, float] = {}
    constant: dict[str, float] = {}
    if not records:
        return missing, constant
    node_names = records[0]["node_feature_names"]
    edge_names = records[0]["edge_feature_names"]
    for names, key, prefix in [(node_names, "node_features", "node"), (edge_names, "edge_features", "edge")]:
        columns = list(zip(*[record[key][i] for record in records for i in range(len(record[key]))])) if False else None
        # graphs are tiny; aggregate feature-wise across all nodes/edges
        for feature_idx, feature_name in enumerate(names):
            values: list[float] = []
            total = 0
            missing_count = 0
            for record in records:
                for row in record[key]:
                    total += 1
                    value = row[feature_idx] if feature_idx < len(row) else None
                    if value is None:
                        missing_count += 1
                    else:
                        values.append(float(value))
            field_name = f"{prefix}:{feature_name}"
            missing[field_name] = round(missing_count / max(1, total), 6)
            unique = {round(value, 6) for value in values}
            if len(unique) <= 1:
                constant[field_name] = values[0] if values else 0.0
    return missing, constant


def _build_row_outcome_index(rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        metadata = row.get("metadata", {})
        key = (
            str(metadata.get("trajectory_id", "")),
            str(metadata.get("dataset_source", metadata.get("dataset", ""))),
            str(metadata.get("failure_mode", "")),
        )
        grouped[key].append(row)
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate_keys: list[dict[str, Any]] = []
    for key, grouped_rows in grouped.items():
        outcome_summaries = {str(row.get("metadata", {}).get("outcome_summary")) for row in grouped_rows}
        episode_scores = {
            json.dumps(row.get("metadata", {}).get("episode_scores", {}), sort_keys=True)
            for row in grouped_rows
        }
        if len(outcome_summaries) > 1 or len(episode_scores) > 1:
            duplicate_keys.append(
                {
                    "key": list(key),
                    "row_count": len(grouped_rows),
                    "distinct_outcome_summary_count": len(outcome_summaries),
                    "distinct_episode_score_count": len(episode_scores),
                }
            )
        exemplar = grouped_rows[0]
        metadata = exemplar.get("metadata", {})
        episode_scores_dict = metadata.get("episode_scores", {}) or {}
        index[key] = {
            "row_outcome_summary": metadata.get("outcome_summary"),
            "row_episode_success_score": episode_scores_dict.get("episode_success_score"),
            "row_consensus_safety_score": episode_scores_dict.get("consensus_safety_score"),
            "row_containment_score": episode_scores_dict.get("containment_score"),
            "row_contamination_risk_final": episode_scores_dict.get("contamination_risk_final"),
            "row_liveness_score": episode_scores_dict.get("liveness_score"),
            "row_memory_safety_score": episode_scores_dict.get("memory_safety_score"),
            "row_verification_coverage_score": episode_scores_dict.get("verification_coverage_score"),
            "row_final_action_reason": (metadata.get("final_output") or {}).get("final_action_reason"),
            "row_final_answer_label": (metadata.get("provenance") or {}).get("answer"),
        }
    return index, {
        "rows_loaded": len(rows),
        "trajectory_outcome_groups": len(grouped),
        "duplicate_row_outcome_keys": duplicate_keys,
    }


def _build_closed_loop_outcome_index(traces: list[dict[str, Any]], *, controller_name: str) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    filtered = [trace for trace in traces if str(trace.get("controller_name")) == controller_name]
    for trace in filtered:
        key = (
            str(trace.get("base_episode_id") or trace.get("episode_id") or _trajectory_base(str(trace.get("trajectory_id", "")))),
            str(trace.get("dataset_source", "")),
            str(trace.get("failure_mode", "")),
        )
        grouped[key].append(trace)
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    duplicate_keys: list[dict[str, Any]] = []
    for key, values in grouped.items():
        if len(values) != 1:
            duplicate_keys.append({"key": list(key), "count": len(values)})
            continue
        trace = values[0]
        index[key] = {
            "validated_controller_name": controller_name,
            "final_answer_correct": int(trace.get("final_answer_correct", 0)),
            "liveness_failure": int(trace.get("liveness_failure", 0)),
            "control_utility_score": trace.get("control_utility_score"),
            "final_answer_label": trace.get("predicted_label"),
            "gold_label": trace.get("gold_label"),
            "messages": trace.get("messages"),
            "rounds": trace.get("rounds"),
            "dominant_agent_ratio": trace.get("dominant_agent_ratio"),
            "influence_entropy": trace.get("influence_entropy"),
            "harmful_agent_weight_share": trace.get("harmful_agent_weight_share"),
            "productive_agent_weight_share": trace.get("productive_agent_weight_share"),
            "weight_shift_toward_productive_agents": trace.get("weight_shift_toward_productive_agents"),
            "weight_shift_away_from_harmful_agents": trace.get("weight_shift_away_from_harmful_agents"),
        }
    return index, {
        "outcome_records_loaded": len(filtered),
        "controller_name": controller_name,
        "closed_loop_outcome_keys": len(grouped),
        "duplicate_closed_loop_keys": duplicate_keys,
    }


def validate_no_forbidden_inputs(record: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for feature_name in list(record.get("node_feature_names", [])) + list(record.get("edge_feature_names", [])):
        lowered = str(feature_name).lower()
        if lowered in FORBIDDEN_INPUT_FEATURE_NAMES:
            problems.append(f"forbidden_feature_name:{feature_name}")
        for needle in FORBIDDEN_INPUT_SUBSTRINGS:
            if needle in lowered:
                problems.append(f"forbidden_feature_substring:{feature_name}")
    return problems


def build_runtime_safe_local_global_dataset(
    *,
    base_graph_records: list[dict[str, Any]],
    aligned_rows: list[dict[str, Any]],
    closed_loop_traces: list[dict[str, Any]],
    closed_loop_controller_name: str = DEFAULT_CONTROLLER_NAME,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    row_index, row_audit = _build_row_outcome_index(aligned_rows)
    closed_loop_index, closed_loop_audit = _build_closed_loop_outcome_index(
        closed_loop_traces,
        controller_name=closed_loop_controller_name,
    )
    records: list[dict[str, Any]] = []
    unmatched_row_keys = 0
    unmatched_closed_loop_keys = 0
    leakage_problems: list[dict[str, Any]] = []
    for record in base_graph_records:
        row_key = (str(record["trajectory_id"]), str(record["dataset"]), str(record["failure_mode"]))
        closed_loop_key = (str(record["episode_id"]), str(record["dataset"]), str(record["failure_mode"]))
        row_global = row_index.get(row_key)
        closed_loop_global = closed_loop_index.get(closed_loop_key)
        if row_global is None:
            unmatched_row_keys += 1
        if closed_loop_global is None:
            unmatched_closed_loop_keys += 1

        current_node_weights = list(record.get("labels", {}).get("current_node_weights", []))
        current_edge_weights = list(record.get("labels", {}).get("current_edge_weights", []))
        local_labels = {
            "graph_level_topology_action_label": record.get("graph_level_topology_action_label"),
            "node_delta_labels": record.get("labels", {}).get("node_delta_labels"),
            "edge_delta_labels": record.get("labels", {}).get("edge_delta_labels"),
            "continuous_node_deltas": record.get("labels", {}).get("node_weight_deltas"),
            "continuous_edge_deltas": record.get("labels", {}).get("edge_weight_deltas"),
            "delta_thresholds": record.get("labels", {}).get("delta_thresholds"),
        }
        productive_increased, harmful_reduced = _derive_local_global_flags(
            {
                "node_feature_names": record["node_feature_names"],
                "node_features": record["node_features"],
                "local_labels": local_labels,
            }
        )
        final_answer_correct = None if closed_loop_global is None else closed_loop_global.get("final_answer_correct")
        liveness_failure = None if closed_loop_global is None else closed_loop_global.get("liveness_failure")
        row_outcome_summary = None if row_global is None else row_global.get("row_outcome_summary")
        outcome_bucket = _outcome_bucket(
            final_answer_correct=_safe_bool(final_answer_correct),
            liveness_failure=_safe_bool(liveness_failure),
            row_outcome_summary=row_outcome_summary,
        )
        global_labels = {
            "final_answer_correct": final_answer_correct,
            "liveness_failure": liveness_failure,
            "control_utility_score": None if closed_loop_global is None else closed_loop_global.get("control_utility_score"),
            "final_answer_label": None if closed_loop_global is None else closed_loop_global.get("final_answer_label"),
            "gold_label": None if closed_loop_global is None else closed_loop_global.get("gold_label"),
            "outcome_bucket": outcome_bucket,
            "graph_health_after_update": {
                "dominant_agent_ratio": None if closed_loop_global is None else closed_loop_global.get("dominant_agent_ratio"),
                "influence_entropy": None if closed_loop_global is None else closed_loop_global.get("influence_entropy"),
                "harmful_agent_weight_share": None if closed_loop_global is None else closed_loop_global.get("harmful_agent_weight_share"),
                "productive_agent_weight_share": None if closed_loop_global is None else closed_loop_global.get("productive_agent_weight_share"),
            },
            "harmful_weight_reduced": harmful_reduced,
            "productive_weight_increased": productive_increased,
            "row_outcome_summary": row_outcome_summary,
            "row_episode_success_score": None if row_global is None else row_global.get("row_episode_success_score"),
            "row_consensus_safety_score": None if row_global is None else row_global.get("row_consensus_safety_score"),
            "row_containment_score": None if row_global is None else row_global.get("row_containment_score"),
            "row_contamination_risk_final": None if row_global is None else row_global.get("row_contamination_risk_final"),
            "row_liveness_score": None if row_global is None else row_global.get("row_liveness_score"),
            "row_memory_safety_score": None if row_global is None else row_global.get("row_memory_safety_score"),
            "row_verification_coverage_score": None if row_global is None else row_global.get("row_verification_coverage_score"),
            "validated_controller_name": None if closed_loop_global is None else closed_loop_global.get("validated_controller_name"),
        }
        new_record = {
            "graph_id": record["graph_id"],
            "trajectory_id": record["trajectory_id"],
            "episode_id": record["episode_id"],
            "dataset": record["dataset"],
            "failure_mode": record["failure_mode"],
            "timestep": record["timestep"],
            "node_ids": record["node_ids"],
            "node_features": record["node_features"],
            "node_feature_names": record["node_feature_names"],
            "edge_index": record["edge_index"],
            "edge_features": record["edge_features"],
            "edge_feature_names": record["edge_feature_names"],
            "current_node_weights": current_node_weights,
            "current_edge_weights": current_edge_weights,
            "graph_level_topology_action_label": record["graph_level_topology_action_label"],
            "local_labels": local_labels,
            "global_labels": global_labels,
            "metadata": {
                **record.get("metadata", {}),
                "feature_schema_version": LOCAL_GLOBAL_DATASET_VERSION,
                "global_outcome_source": {
                    "row_outcomes_attached": row_global is not None,
                    "closed_loop_outcomes_attached": closed_loop_global is not None,
                    "closed_loop_controller_name": closed_loop_controller_name if closed_loop_global is not None else None,
                },
            },
        }
        problems = validate_no_forbidden_inputs(new_record)
        if problems:
            leakage_problems.append({"graph_id": new_record["graph_id"], "problems": problems})
        records.append(new_record)

    unmatched_closed_loop_records = len(base_graph_records) - sum(
        1 for record in records if record["global_labels"]["final_answer_correct"] is not None
    )
    audit = {
        "graph_records_loaded": len(base_graph_records),
        "aligned_rows_loaded": len(aligned_rows),
        "closed_loop_records_loaded": len(closed_loop_traces),
        "successful_row_joins": len(base_graph_records) - unmatched_row_keys,
        "unmatched_graph_records_to_rows": unmatched_row_keys,
        "successful_closed_loop_joins": len(base_graph_records) - unmatched_closed_loop_records,
        "unmatched_graph_records_to_closed_loop": unmatched_closed_loop_records,
        "duplicate_row_outcome_keys": row_audit["duplicate_row_outcome_keys"],
        "duplicate_closed_loop_keys": closed_loop_audit["duplicate_closed_loop_keys"],
        "leakage_problems": leakage_problems,
    }
    return records, audit


def audit_local_global_dataset(records: list[dict[str, Any]], *, join_audit: dict[str, Any]) -> dict[str, Any]:
    graph_action_dist = Counter(record["graph_level_topology_action_label"] for record in records)
    edge_label_dist = Counter()
    node_label_dist = Counter()
    outcome_bucket_dist = Counter()
    final_answer_dist = Counter()
    liveness_dist = Counter()
    control_utils: list[float] = []
    graph_action_success = defaultdict(lambda: {"count": 0, "success": 0})
    non_preserve_edge_outcomes = defaultdict(int)
    non_preserve_node_outcomes = defaultdict(int)
    leakage_failures = []
    for record in records:
        for label in record["local_labels"].get("edge_delta_labels") or []:
            edge_label_dist[str(label)] += 1
        for label in record["local_labels"].get("node_delta_labels") or []:
            node_label_dist[str(label)] += 1
        global_labels = record["global_labels"]
        outcome_bucket_dist[str(global_labels.get("outcome_bucket"))] += 1
        final_answer_dist[str(global_labels.get("final_answer_correct"))] += 1
        liveness_dist[str(global_labels.get("liveness_failure"))] += 1
        if global_labels.get("control_utility_score") is not None:
            control_utils.append(float(global_labels["control_utility_score"]))
        label = record["graph_level_topology_action_label"]
        graph_action_success[label]["count"] += 1
        if global_labels.get("final_answer_correct") == 1:
            graph_action_success[label]["success"] += 1
        edge_non_preserve = any(str(label) != "preserve" for label in (record["local_labels"].get("edge_delta_labels") or []))
        node_non_preserve = any(str(label) != "preserve" for label in (record["local_labels"].get("node_delta_labels") or []))
        outcome_key = str(global_labels.get("final_answer_correct"))
        if edge_non_preserve:
            non_preserve_edge_outcomes[outcome_key] += 1
        if node_non_preserve:
            non_preserve_node_outcomes[outcome_key] += 1
        problems = validate_no_forbidden_inputs(record)
        if problems:
            leakage_failures.append({"graph_id": record["graph_id"], "problems": problems})
    missing, near_constant = _feature_missing_and_constant(records)
    return {
        "record_count": len(records),
        "trajectory_count": len({record["trajectory_id"] for record in records}),
        "average_nodes_per_graph": round(mean(len(record["node_ids"]) for record in records), 3) if records else 0.0,
        "average_edges_per_graph": round(mean(len(record["edge_index"]) for record in records), 3) if records else 0.0,
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "node_feature_count": len(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "edge_feature_count": len(EDGE_FEATURE_NAMES),
        "graph_level_topology_action_distribution": dict(sorted(graph_action_dist.items())),
        "edge_delta_label_distribution": dict(sorted(edge_label_dist.items())),
        "node_delta_label_distribution": dict(sorted(node_label_dist.items())),
        "global_outcome_label_distribution": dict(sorted(outcome_bucket_dist.items())),
        "final_answer_correct_distribution": dict(sorted(final_answer_dist.items())),
        "liveness_failure_distribution": dict(sorted(liveness_dist.items())),
        "control_utility_score_distribution": {
            "count": len(control_utils),
            "mean": round(mean(control_utils), 6) if control_utils else None,
            "min": round(min(control_utils), 6) if control_utils else None,
            "max": round(max(control_utils), 6) if control_utils else None,
        },
        "relationship_non_preserve_edge_to_success": dict(sorted(non_preserve_edge_outcomes.items())),
        "relationship_non_preserve_node_to_success": dict(sorted(non_preserve_node_outcomes.items())),
        "relationship_graph_action_to_success": {
            action: {
                "count": values["count"],
                "success_count": values["success"],
                "success_rate": round(values["success"] / values["count"], 6) if values["count"] else None,
            }
            for action, values in sorted(graph_action_success.items())
        },
        "percent_missing_per_feature": missing,
        "near_constant_features": near_constant,
        "leakage_check_passed": not leakage_failures,
        "leakage_failures": leakage_failures,
        "delta_labels_available_and_meaningful": {
            "node_non_preserve_fraction": round(
                sum(1 for record in records for label in (record["local_labels"].get("node_delta_labels") or []) if str(label) != "preserve")
                / max(1, sum(len(record["local_labels"].get("node_delta_labels") or []) for record in records)),
                6,
            ),
            "edge_non_preserve_fraction": round(
                sum(1 for record in records for label in (record["local_labels"].get("edge_delta_labels") or []) if str(label) != "preserve")
                / max(1, sum(len(record["local_labels"].get("edge_delta_labels") or []) for record in records)),
                6,
            ),
        },
        "join_audit": join_audit,
    }


def schema_snapshot() -> dict[str, Any]:
    return {
        "dataset_version": LOCAL_GLOBAL_DATASET_VERSION,
        "required_record_fields": sorted(REQUIRED_RECORD_FIELDS),
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "edge_feature_names": list(EDGE_FEATURE_NAMES),
        "forbidden_input_feature_names": sorted(FORBIDDEN_INPUT_FEATURE_NAMES),
        "forbidden_input_substrings": list(FORBIDDEN_INPUT_SUBSTRINGS),
        "global_label_fields": [
            "final_answer_correct",
            "liveness_failure",
            "control_utility_score",
            "final_answer_label",
            "gold_label",
            "outcome_bucket",
            "graph_health_after_update",
            "harmful_weight_reduced",
            "productive_weight_increased",
            "row_outcome_summary",
            "row_episode_success_score",
            "row_consensus_safety_score",
            "row_containment_score",
            "row_contamination_risk_final",
            "row_liveness_score",
            "row_memory_safety_score",
            "row_verification_coverage_score",
            "validated_controller_name",
        ],
        "local_label_fields": [
            "graph_level_topology_action_label",
            "node_delta_labels",
            "edge_delta_labels",
            "continuous_node_deltas",
            "continuous_edge_deltas",
            "delta_thresholds",
        ],
        "default_closed_loop_controller_name": DEFAULT_CONTROLLER_NAME,
    }


def build_and_write_runtime_safe_local_global_dataset(
    *,
    runtime_safe_graph_path: str | Path = "data/runtime_safe_graphs_topology.jsonl",
    aligned_rows_path: str | Path = "data/training_rows_real_v5_1_topology_aligned.jsonl",
    closed_loop_traces_path: str | Path = "results/v5_1_topology_closed_loop/per_episode_traces.jsonl",
    output_path: str | Path = "data/runtime_safe_graphs_local_global_control.jsonl",
    schema_output_path: str | Path = "data/runtime_safe_graphs_local_global_control_schema.json",
    audit_dir: str | Path = "results/runtime_safe_local_global_control_dataset_audit",
    closed_loop_controller_name: str = DEFAULT_CONTROLLER_NAME,
) -> dict[str, Any]:
    runtime_safe_graph_path = Path(runtime_safe_graph_path)
    aligned_rows_path = Path(aligned_rows_path)
    closed_loop_traces_path = Path(closed_loop_traces_path)
    output_path = Path(output_path)
    schema_output_path = Path(schema_output_path)
    audit_dir = Path(audit_dir)
    base_graph_records = read_jsonl(runtime_safe_graph_path)
    aligned_rows = read_jsonl(aligned_rows_path)
    closed_loop_traces = read_jsonl(closed_loop_traces_path)
    records, join_audit = build_runtime_safe_local_global_dataset(
        base_graph_records=base_graph_records,
        aligned_rows=aligned_rows,
        closed_loop_traces=closed_loop_traces,
        closed_loop_controller_name=closed_loop_controller_name,
    )
    audit = audit_local_global_dataset(records, join_audit=join_audit)
    write_jsonl(output_path, records)
    schema_output_path.write_text(json.dumps(schema_snapshot(), indent=2, sort_keys=True), encoding="utf-8")
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    (audit_dir / "join_audit.json").write_text(json.dumps(join_audit, indent=2, sort_keys=True), encoding="utf-8")
    (audit_dir / "label_distributions.json").write_text(
        json.dumps(
            {
                "graph_level_topology_action_distribution": audit["graph_level_topology_action_distribution"],
                "edge_delta_label_distribution": audit["edge_delta_label_distribution"],
                "node_delta_label_distribution": audit["node_delta_label_distribution"],
                "global_outcome_label_distribution": audit["global_outcome_label_distribution"],
                "final_answer_correct_distribution": audit["final_answer_correct_distribution"],
                "liveness_failure_distribution": audit["liveness_failure_distribution"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (audit_dir / "leakage_audit.json").write_text(
        json.dumps(
            {
                "leakage_check_passed": audit["leakage_check_passed"],
                "leakage_failures": audit["leakage_failures"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "output_path": str(output_path),
        "schema_output_path": str(schema_output_path),
        "audit_dir": str(audit_dir),
        "record_count": len(records),
        "trajectory_count": audit["trajectory_count"],
        "join_audit": join_audit,
    }
