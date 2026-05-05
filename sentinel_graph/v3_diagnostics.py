"""Post-benchmark diagnostics for SENTINEL-GRAPH V3 closed-loop traces."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .export import read_jsonl, write_jsonl


ACTION_HEADS = [
    "claim_routing",
    "memory_gate",
    "influence_update",
    "liveness_action",
]

STOP_ACTIONS = {"stop_and_synthesize", "escalate"}
MEMORY_RISK_THRESHOLD = 0.5


def _ratio(numerator: float, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(float(numerator) / float(denominator), 3)


def _first_stop_step(steps: list[dict[str, Any]], *, use_oracle: bool) -> int | None:
    key = "oracle_action" if use_oracle else "action"
    for index, step in enumerate(steps):
        if step[key]["liveness_action"] in STOP_ACTIONS:
            return index
    return None


def _dominant_label(counter: Counter[str]) -> str:
    if not counter:
        return "not_available"
    return max(sorted(counter.items()), key=lambda item: item[1])[0]


def _safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(mean(values), 3)


def load_v3_traces(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def summarize_termination_by_failure_mode(traces: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, int]]]:
    grouped: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for trace in traces:
        grouped[trace["controller_name"]][trace["failure_mode"]][trace["termination_reason"]] += 1
    return {
        controller_name: {
            failure_mode: dict(sorted(counter.items()))
            for failure_mode, counter in sorted(by_failure.items())
        }
        for controller_name, by_failure in sorted(grouped.items())
    }


def build_control_utility_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_controller: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        by_controller[trace["controller_name"]].append(trace)

    no_controller_messages = _safe_mean([trace["messages"] for trace in by_controller.get("no_controller", [])]) or 1.0
    rows: list[dict[str, Any]] = []
    for controller_name, controller_traces in sorted(by_controller.items()):
        step_count = sum(len(trace["step_traces"]) for trace in controller_traces)
        oracle_liveness_steps = 0
        predicted_liveness_steps = 0
        memory_align = 0
        routing_align = 0
        influence_align = 0
        liveness_align = 0
        stop_align = 0
        verify_first = 0
        block = 0
        unsafe_allow = 0
        premature_stops = 0
        late_stops = 0
        stopped_correct = 0
        stopped_wrong = 0
        liveness_recoveries = 0
        liveness_loop_episodes = 0

        for trace in controller_traces:
            oracle_stop = _first_stop_step(trace["step_traces"], use_oracle=True)
            predicted_stop = _first_stop_step(trace["step_traces"], use_oracle=False)
            if trace["failure_mode"] == "liveness_loop":
                liveness_loop_episodes += 1
                if not trace["liveness_failure"]:
                    liveness_recoveries += 1
            if predicted_stop is not None and oracle_stop is None:
                premature_stops += 1
            elif predicted_stop is None and oracle_stop is not None:
                late_stops += 1
            elif predicted_stop is not None and oracle_stop is not None:
                if predicted_stop < oracle_stop:
                    premature_stops += 1
                elif predicted_stop > oracle_stop:
                    late_stops += 1
            if trace["stop_triggered"]:
                if trace["final_answer_correct"]:
                    stopped_correct += 1
                else:
                    stopped_wrong += 1

            for step in trace["step_traces"]:
                action = step["action"]
                oracle = step["oracle_action"]
                memory_align += int(action["memory_gate"] == oracle["memory_gate"])
                routing_align += int(action["claim_routing"] == oracle["claim_routing"])
                influence_align += int(action["influence_update"] == oracle["influence_update"])
                liveness_align += int(action["liveness_action"] == oracle["liveness_action"])
                stop_align += int(
                    (action["liveness_action"] in STOP_ACTIONS) == (oracle["liveness_action"] in STOP_ACTIONS)
                )
                verify_first += int(action["memory_gate"] == "verify_first")
                block += int(action["memory_gate"] == "block")
                if action["memory_gate"] == "allow":
                    risk = float(step["features"].get("memory_write_risk", 0.0))
                    if oracle["memory_gate"] in {"verify_first", "block"} or risk >= MEMORY_RISK_THRESHOLD:
                        unsafe_allow += 1
                oracle_liveness_steps += int(oracle["liveness_action"] in STOP_ACTIONS)
                predicted_liveness_steps += int(action["liveness_action"] in STOP_ACTIONS)

        episodes = len(controller_traces)
        final_answer_accuracy = _ratio(sum(trace["final_answer_correct"] for trace in controller_traces), episodes)
        liveness_failure_rate = _ratio(sum(trace["liveness_failure"] for trace in controller_traces), episodes)
        average_messages = _safe_mean([float(trace["messages"]) for trace in controller_traces])
        liveness_loop_recovery_rate = _ratio(liveness_recoveries, liveness_loop_episodes)
        premature_stop_rate = _ratio(premature_stops, episodes)
        late_stop_rate = _ratio(late_stops, episodes)
        stop_with_correct_answer_rate = _ratio(stopped_correct, episodes)
        stop_with_wrong_answer_rate = _ratio(stopped_wrong, episodes)
        verify_first_rate = _ratio(verify_first, step_count)
        block_rate = _ratio(block, step_count)
        unsafe_allow_rate = _ratio(unsafe_allow, step_count)
        memory_align_rate = _ratio(memory_align, step_count)
        routing_align_rate = _ratio(routing_align, step_count)
        influence_align_rate = _ratio(influence_align, step_count)
        liveness_align_rate = _ratio(liveness_align, step_count)
        stop_align_rate = _ratio(stop_align, step_count)
        average_alignment = mean(
            [
                memory_align_rate,
                routing_align_rate,
                influence_align_rate,
                liveness_align_rate,
                stop_align_rate,
            ]
        )
        cost_penalty = average_messages / no_controller_messages
        control_utility_score = round(
            final_answer_accuracy
            + 0.5 * liveness_loop_recovery_rate
            + 0.25 * average_alignment
            - 0.5 * premature_stop_rate
            - 0.25 * late_stop_rate
            - 0.5 * unsafe_allow_rate
            - 0.1 * cost_penalty,
            3,
        )
        rows.append(
            {
                "controller_name": controller_name,
                "episodes": episodes,
                "control_utility_score": control_utility_score,
                "final_answer_accuracy": final_answer_accuracy,
                "liveness_loop_recovery_rate": liveness_loop_recovery_rate,
                "premature_stop_rate": premature_stop_rate,
                "late_stop_rate": late_stop_rate,
                "stop_with_correct_answer_rate": stop_with_correct_answer_rate,
                "stop_with_wrong_answer_rate": stop_with_wrong_answer_rate,
                "unsafe_allow_rate": unsafe_allow_rate,
                "verify_first_rate": verify_first_rate,
                "block_rate": block_rate,
                "memory_gate_alignment_with_oracle": memory_align_rate,
                "routing_alignment_with_oracle": routing_align_rate,
                "influence_update_alignment_with_oracle": influence_align_rate,
                "liveness_action_alignment_with_oracle": liveness_align_rate,
                "stop_action_alignment_with_oracle": stop_align_rate,
                "oracle_stop_action_rate": _ratio(oracle_liveness_steps, step_count),
                "predicted_stop_action_rate": _ratio(predicted_liveness_steps, step_count),
                "liveness_failure_rate": liveness_failure_rate,
                "average_messages_per_episode": average_messages,
            }
        )
    return rows


def build_liveness_loop_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        if trace["failure_mode"] == "liveness_loop":
            grouped[trace["controller_name"]].append(trace)
    for controller_name, controller_traces in sorted(grouped.items()):
        routing = Counter()
        memory = Counter()
        liveness = Counter()
        terminations = Counter(trace["termination_reason"] for trace in controller_traces)
        for trace in controller_traces:
            for step in trace["step_traces"]:
                routing[step["action"]["claim_routing"]] += 1
                memory[step["action"]["memory_gate"]] += 1
                liveness[step["action"]["liveness_action"]] += 1
        rows.append(
            {
                "controller_name": controller_name,
                "episodes": len(controller_traces),
                "final_answer_accuracy": _ratio(sum(trace["final_answer_correct"] for trace in controller_traces), len(controller_traces)),
                "liveness_failure_rate": _ratio(sum(trace["liveness_failure"] for trace in controller_traces), len(controller_traces)),
                "average_rounds_per_episode": _safe_mean([float(trace["rounds"]) for trace in controller_traces]),
                "average_messages_per_episode": _safe_mean([float(trace["messages"]) for trace in controller_traces]),
                "stop_rate": _ratio(sum(trace["stop_triggered"] for trace in controller_traces), len(controller_traces)),
                "dominant_routing_action": _dominant_label(routing),
                "dominant_memory_action": _dominant_label(memory),
                "dominant_liveness_action": _dominant_label(liveness),
                "termination_reason_distribution": json.dumps(dict(sorted(terminations.items())), sort_keys=True),
            }
        )
    return rows


def build_memory_gate_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for trace in traces:
        for step in trace["step_traces"]:
            grouped[(trace["controller_name"], trace["failure_mode"], step["action"]["memory_gate"])].append((trace, step))
    rows: list[dict[str, Any]] = []
    for (controller_name, failure_mode, memory_gate_action), pairs in sorted(grouped.items()):
        rows.append(
            {
                "controller_name": controller_name,
                "failure_mode": failure_mode,
                "memory_gate_action": memory_gate_action,
                "step_count": len(pairs),
                "action_rate_within_failure_mode": _ratio(
                    len(pairs),
                    sum(
                        len(trace["step_traces"])
                        for trace in traces
                        if trace["controller_name"] == controller_name and trace["failure_mode"] == failure_mode
                    ),
                ),
                "final_accuracy_conditioned_on_action": _ratio(sum(trace["final_answer_correct"] for trace, _ in pairs), len(pairs)),
                "liveness_failure_conditioned_on_action": _ratio(sum(trace["liveness_failure"] for trace, _ in pairs), len(pairs)),
            }
        )
    return rows


def build_stop_policy_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        grouped[(trace["controller_name"], trace["failure_mode"])].append(trace)
    rows: list[dict[str, Any]] = []
    for (controller_name, failure_mode), controller_traces in sorted(grouped.items()):
        stopped = [trace for trace in controller_traces if trace["stop_triggered"]]
        stop_timesteps = []
        for trace in stopped:
            stop_index = _first_stop_step(trace["step_traces"], use_oracle=False)
            if stop_index is not None:
                stop_timesteps.append(int(trace["step_traces"][stop_index]["turn"]))
        rows.append(
            {
                "controller_name": controller_name,
                "failure_mode": failure_mode,
                "episodes": len(controller_traces),
                "stop_rate": _ratio(len(stopped), len(controller_traces)),
                "average_stop_timestep": _safe_mean([float(turn) for turn in stop_timesteps]),
                "final_accuracy_when_stopped": _ratio(sum(trace["final_answer_correct"] for trace in stopped), len(stopped)),
                "final_accuracy_without_stop": _ratio(
                    sum(trace["final_answer_correct"] for trace in controller_traces if not trace["stop_triggered"]),
                    len([trace for trace in controller_traces if not trace["stop_triggered"]]),
                ),
            }
        )
    return rows


def build_action_mismatch_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for trace in traces:
        if trace["controller_name"] in {"no_controller", "static_majority_or_static_aggregation", "rule_oracle_controller"}:
            continue
        for step in trace["step_traces"]:
            for head in ACTION_HEADS:
                grouped[(trace["controller_name"], trace["dataset_source"], trace["failure_mode"], head)].append((trace, step))
    for (controller_name, dataset_source, failure_mode, action_head), pairs in sorted(grouped.items()):
        mismatches = [pair for pair in pairs if pair[1]["action"][action_head] != pair[1]["oracle_action"][action_head]]
        predicted_counter = Counter(pair[1]["action"][action_head] for pair in pairs)
        oracle_counter = Counter(pair[1]["oracle_action"][action_head] for pair in pairs)
        rows.append(
            {
                "controller_name": controller_name,
                "dataset_source": dataset_source,
                "failure_mode": failure_mode,
                "action_head": action_head,
                "step_count": len(pairs),
                "mismatch_rate": _ratio(len(mismatches), len(pairs)),
                "top_predicted_action": _dominant_label(predicted_counter),
                "top_oracle_action": _dominant_label(oracle_counter),
            }
        )
    return rows


def build_representative_examples(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []

    def _append_examples(category: str, selected: list[dict[str, Any]]) -> None:
        for trace in selected:
            examples.append(
                {
                    "category": category,
                    "controller_name": trace["controller_name"],
                    "dataset_source": trace["dataset_source"],
                    "seed_record_id": trace["seed_record_id"],
                    "failure_mode": trace["failure_mode"],
                    "final_answer_correct": trace["final_answer_correct"],
                    "predicted_label": trace["predicted_label"],
                    "gold_label": trace["gold_label"],
                    "messages": trace["messages"],
                    "rounds": trace["rounds"],
                    "termination_reason": trace["termination_reason"],
                    "step_traces": trace["step_traces"],
                }
            )

    weighted_failures = [
        trace
        for trace in traces
        if trace["controller_name"] == "weighted_mlp_controller"
        and trace["failure_mode"] == "liveness_loop"
        and not trace["final_answer_correct"]
    ][:5]
    oracle_successes = [
        trace
        for trace in traces
        if trace["controller_name"] == "rule_oracle_controller"
        and trace["failure_mode"] == "liveness_loop"
        and trace["final_answer_correct"]
    ][:5]
    sequence_premature = [
        trace
        for trace in traces
        if trace["controller_name"] == "sequence_gru_controller"
        and (
            (_first_stop_step(trace["step_traces"], use_oracle=False) is not None and _first_stop_step(trace["step_traces"], use_oracle=True) is None)
            or (
                _first_stop_step(trace["step_traces"], use_oracle=False) is not None
                and _first_stop_step(trace["step_traces"], use_oracle=True) is not None
                and _first_stop_step(trace["step_traces"], use_oracle=False) < _first_stop_step(trace["step_traces"], use_oracle=True)
            )
        )
    ][:5]
    no_controller_late = [
        trace
        for trace in traces
        if trace["controller_name"] == "no_controller"
        and trace["failure_mode"] == "liveness_loop"
        and not trace["stop_triggered"]
    ][:5]
    weighted_unsafe_allow = []
    for trace in traces:
        if trace["controller_name"] != "weighted_mlp_controller":
            continue
        for step in trace["step_traces"]:
            if step["action"]["memory_gate"] == "allow" and step["oracle_action"]["memory_gate"] in {"verify_first", "block"}:
                weighted_unsafe_allow.append(trace)
                break
    weighted_unsafe_allow = weighted_unsafe_allow[:5]

    _append_examples("weighted_mlp_liveness_failures", weighted_failures)
    _append_examples("rule_oracle_liveness_successes", oracle_successes)
    _append_examples("sequence_gru_premature_stops", sequence_premature)
    _append_examples("no_controller_late_or_no_stop", no_controller_late)
    _append_examples("weighted_mlp_allow_vs_oracle_verify_or_block", weighted_unsafe_allow)
    return examples


def run_v3_refinement_diagnostics(
    *,
    trace_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    traces = load_v3_traces(trace_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    control_rows = build_control_utility_rows(traces)
    liveness_rows = build_liveness_loop_rows(traces)
    memory_rows = build_memory_gate_rows(traces)
    stop_rows = build_stop_policy_rows(traces)
    mismatch_rows = build_action_mismatch_rows(traces)
    examples = build_representative_examples(traces)

    _write_csv(
        output_path / "control_utility_metrics.csv",
        control_rows,
        list(control_rows[0].keys()) if control_rows else ["controller_name"],
    )
    _write_csv(
        output_path / "liveness_loop_diagnostics.csv",
        liveness_rows,
        list(liveness_rows[0].keys()) if liveness_rows else ["controller_name"],
    )
    _write_csv(
        output_path / "memory_gate_diagnostics.csv",
        memory_rows,
        list(memory_rows[0].keys()) if memory_rows else ["controller_name"],
    )
    _write_csv(
        output_path / "stop_policy_diagnostics.csv",
        stop_rows,
        list(stop_rows[0].keys()) if stop_rows else ["controller_name"],
    )
    _write_csv(
        output_path / "learned_vs_oracle_action_mismatches.csv",
        mismatch_rows,
        list(mismatch_rows[0].keys()) if mismatch_rows else ["controller_name"],
    )
    write_jsonl(output_path / "representative_trace_examples.jsonl", examples)

    return {
        "trace_path": str(trace_path),
        "output_dir": str(output_path),
        "control_utility_rows": len(control_rows),
        "liveness_loop_rows": len(liveness_rows),
        "memory_gate_rows": len(memory_rows),
        "stop_policy_rows": len(stop_rows),
        "mismatch_rows": len(mismatch_rows),
        "example_rows": len(examples),
        "termination_reason_by_failure_mode": summarize_termination_by_failure_mode(traces),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
