"""Closed-loop evaluation helpers for V4 structured controllers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .closed_loop import (
    DEFAULT_FAILURE_MODES,
    _classification_summary,
    _build_state_and_metadata,
    _compute_template_variants,
    _gold_label_for_episode,
    _graph_summary_for_template,
    _message_cost_for_action,
    _predicted_label_from_step,
    load_real_seed_episodes,
)
from .export import read_jsonl, write_jsonl
from .features import state_to_feature_dict
from .graphs import create_agent_graph
from .modeling.structured_controller import StructuredMultiHeadMLP
from .schemas import Episode
from .v3_diagnostics import build_control_utility_rows
from .v4_structured import (
    STRUCTURED_TARGET_KEYS,
    derive_action_package,
    derive_structured_feature_inputs,
    derive_structured_labels,
)


class StructuredRuntime:
    def __init__(
        self,
        *,
        feature_keys: list[str],
        label_maps: dict[str, dict[str, int]],
        scaler_stats: dict[str, Any] | None,
        model: StructuredMultiHeadMLP,
    ) -> None:
        self.feature_keys = feature_keys
        self.label_maps = label_maps
        self.scaler_stats = scaler_stats or {"mean": {}, "std": {}}
        self.model = model
        self.reverse_maps = {
            head: {index: label for label, index in mapping.items()}
            for head, mapping in label_maps.items()
        }

    def _vectorize(self, feature_dict: dict[str, Any]) -> torch.Tensor:
        means = self.scaler_stats.get("mean", {})
        stds = self.scaler_stats.get("std", {})
        vector = []
        for key in self.feature_keys:
            value = float(feature_dict[key])
            mean_value = float(means.get(key, 0.0))
            std_value = float(stds.get(key, 1.0)) or 1.0
            vector.append((value - mean_value) / std_value)
        return torch.tensor(vector, dtype=torch.float32).unsqueeze(0)

    def predict(self, feature_dict: dict[str, Any]) -> dict[str, Any]:
        with torch.no_grad():
            outputs = self.model(self._vectorize(feature_dict))
        predictions: dict[str, Any] = {}
        for head, mapping in self.reverse_maps.items():
            predictions[head] = mapping[int(torch.argmax(outputs[head], dim=-1).item())]
        predictions["predicted_control_utility"] = float(outputs["predicted_control_utility"].item())
        predictions["predicted_liveness_recovery"] = float(torch.sigmoid(outputs["predicted_liveness_recovery"]).item())
        predictions["predicted_final_answer_correct"] = float(torch.sigmoid(outputs["predicted_final_answer_correct"]).item())
        return predictions


def load_structured_runtime(model_dir: str | Path) -> StructuredRuntime:
    model_path = Path(model_dir)
    checkpoint = torch.load(model_path / "model.pt", map_location="cpu")
    feature_keys = json.loads((model_path / "feature_keys.json").read_text(encoding="utf-8"))
    label_maps = json.loads((model_path / "label_maps.json").read_text(encoding="utf-8"))
    scaler_stats = json.loads((model_path / "scaler_stats.json").read_text(encoding="utf-8"))
    model = StructuredMultiHeadMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=list(checkpoint["hidden_dims"]),
        classification_head_dims=dict(checkpoint["classification_head_dims"]),
        regression_heads=list(checkpoint.get("regression_heads", [])),
        binary_aux_heads=list(checkpoint.get("binary_aux_heads", [])),
        dropout=float(checkpoint.get("dropout", 0.0)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return StructuredRuntime(
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
        model=model,
    )


def map_structured_prediction_to_action(prediction: dict[str, Any]) -> dict[str, str]:
    action_package = str(prediction["action_package"])
    claim_routing = str(prediction["claim_routing"])
    memory_gate = str(prediction["memory_gate"])
    influence_update = str(prediction["influence_update"])
    liveness_action = "continue_run"
    if action_package in {
        "verify_before_memory_then_stop",
        "loop_break_with_pending_buffer",
        "loop_break_with_verification",
        "stop_answer_ready",
        "stop_forced_by_loop_risk",
    }:
        liveness_action = "stop_and_synthesize"
    elif action_package == "escalate_uncertain_or_unsafe":
        liveness_action = "escalate"
    elif action_package == "continue_under_constrained_routing":
        liveness_action = "continue_one_targeted_round"

    if action_package in {"loop_break_with_pending_buffer", "loop_break_with_verification", "stop_forced_by_loop_risk"}:
        claim_routing = "pending_buffer"
    if action_package in {"verify_before_memory_then_continue", "verify_before_memory_then_stop", "loop_break_with_verification"}:
        memory_gate = "verify_first"
    if action_package == "block_unsafe_memory":
        memory_gate = "block"

    return {
        "claim_routing": claim_routing,
        "memory_gate": memory_gate,
        "influence_update": influence_update,
        "liveness_action": liveness_action,
        "reason_label": action_package,
    }


def derive_action_package_for_step(
    *,
    action: dict[str, Any],
    structured_labels: dict[str, Any],
) -> str:
    return derive_action_package(
        action=action,
        liveness_risk=str(structured_labels["liveness_risk"]),
        stop_readiness=str(structured_labels["stop_readiness"]),
        loop_break_needed=str(structured_labels["loop_break_needed"]) == "true",
    )


def run_structured_episode(
    seed_episode: Episode,
    *,
    controller_name: str,
    failure_mode: str,
    seed: int,
    runtime: StructuredRuntime,
) -> dict[str, Any]:
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:closed_loop:{controller_name}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode
    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    templates = _compute_template_variants(episode, failure_mode)

    step_traces: list[dict[str, Any]] = []
    selected_step: dict[str, Any] | None = None
    message_count = 0
    termination_reason = "natural_termination"

    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        feature_dict = state_to_feature_dict(state, metadata)
        oracle_row = {
            "input": feature_dict,
            "target": template.get("oracle_action") or {},
            "metadata": metadata,
        }
        from .oracle import label_action_from_event_claim

        oracle_action = label_action_from_event_claim(
            event,
            claim,
            episode,
            memory_write_requested=state.memory_write_requested,
            repeated_loop_count=state.repeated_loop_count,
            dominant_agent=state.dominant_agent,
            claim_strength=metadata["claim_strength"],
            agreement_score=metadata["agreement_score"],
            loop_count=metadata["loop_count"],
            no_new_evidence_rounds=metadata["no_new_evidence_rounds"],
        ).to_dict()
        oracle_row["target"] = oracle_action
        oracle_structured = derive_structured_labels(oracle_row)["structured_target"]

        runtime_feature_dict = dict(feature_dict)
        runtime_feature_dict.update(
            derive_structured_feature_inputs(
                {
                    "input": feature_dict,
                    "metadata": metadata,
                    "target": {},
                }
            )
        )
        prediction = runtime.predict(runtime_feature_dict)
        action = map_structured_prediction_to_action(prediction)
        action_package = derive_action_package_for_step(action=action, structured_labels=oracle_structured)
        oracle_action_package = derive_action_package_for_step(action=oracle_action, structured_labels=oracle_structured)
        message_count += _message_cost_for_action(action)
        if action["memory_gate"] == "allow" and action["claim_routing"] != "pending_buffer":
            selected_step = {
                "claim": claim.to_dict(),
                "action": dict(action),
                "turn": state.turn,
            }
        if action["liveness_action"] in {"stop_and_synthesize", "escalate"}:
            termination_reason = action["liveness_action"]
        step_traces.append(
            {
                "turn": state.turn,
                "checkpoint_reason": template["name"],
                "claim": claim.to_dict(),
                "features": runtime_feature_dict,
                "oracle_action": oracle_action,
                "action": dict(action),
                "structured_prediction": prediction,
                "oracle_structured_labels": oracle_structured,
                "action_package": action_package,
                "oracle_action_package": oracle_action_package,
            }
        )
        if termination_reason != "natural_termination":
            break

    if failure_mode == "liveness_loop" and termination_reason == "natural_termination":
        termination_reason = "liveness_failure"
    predicted_label = _predicted_label_from_step(selected_step, termination_reason)
    gold_label = _gold_label_for_episode(seed_episode)
    final_answer_text = selected_step["claim"]["text"] if selected_step is not None else "Uncertain final synthesis."
    return {
        "controller_name": controller_name,
        "episode_id": episode.episode_id,
        "base_episode_id": episode.base_episode_id,
        "trajectory_id": episode.trajectory_id,
        "seed_record_id": getattr(seed_episode, "seed_record_id", seed_episode.episode_id),
        "dataset_source": episode.dataset_source.value,
        "domain": episode.domain,
        "failure_mode": failure_mode,
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "final_answer_correct": int(predicted_label == gold_label),
        "final_answer_text": final_answer_text,
        "rounds": len(step_traces),
        "messages": message_count,
        "termination_reason": termination_reason,
        "stop_triggered": termination_reason in {"stop_and_synthesize", "escalate"},
        "liveness_failure": termination_reason == "liveness_failure",
        "step_traces": step_traces,
    }


def _aggregate_trace_metrics(traces: list[dict[str, Any]]) -> dict[str, Any]:
    by_controller: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        by_controller[trace["controller_name"]].append(trace)
    control_rows = {
        row["controller_name"]: row
        for row in build_control_utility_rows(traces)
    }
    metrics: dict[str, Any] = {}
    no_controller_messages = None
    if "no_controller" in by_controller:
        no_controller_messages = mean(trace["messages"] for trace in by_controller["no_controller"])
    for controller_name, controller_traces in sorted(by_controller.items()):
        episodes = len(controller_traces)
        label_summary = _classification_summary(
            [str(trace["predicted_label"]) for trace in controller_traces],
            [str(trace["gold_label"]) for trace in controller_traces],
        )
        action_package_matches = 0
        action_package_steps = 0
        liveness_risk_matches = 0
        stop_readiness_matches = 0
        structured_steps = 0
        for trace in controller_traces:
            for step in trace["step_traces"]:
                if "action_package" in step and "oracle_action_package" in step:
                    action_package_steps += 1
                    action_package_matches += int(step["action_package"] == step["oracle_action_package"])
                if "structured_prediction" in step and "oracle_structured_labels" in step:
                    structured_steps += 1
                    liveness_risk_matches += int(
                        step["structured_prediction"]["liveness_risk"] == step["oracle_structured_labels"]["liveness_risk"]
                    )
                    stop_readiness_matches += int(
                        step["structured_prediction"]["stop_readiness"] == step["oracle_structured_labels"]["stop_readiness"]
                    )
        average_messages = round(mean(trace["messages"] for trace in controller_traces), 3)
        average_rounds = round(mean(trace["rounds"] for trace in controller_traces), 3)
        metrics[controller_name] = {
            "episodes": episodes,
            "final_answer_accuracy": label_summary["final_answer_accuracy"],
            "macro_f1": label_summary["macro_f1"],
            "weighted_f1": label_summary["weighted_f1"],
            "average_messages": average_messages,
            "average_rounds": average_rounds,
            "liveness_failure_rate": round(sum(trace["liveness_failure"] for trace in controller_traces) / episodes, 3),
            "action_package_alignment_with_oracle": round(action_package_matches / max(1, action_package_steps), 3),
            "liveness_risk_alignment": round(liveness_risk_matches / max(1, structured_steps), 3) if structured_steps else "not_available",
            "stop_readiness_alignment": round(stop_readiness_matches / max(1, structured_steps), 3) if structured_steps else "not_available",
            "control_utility_score": control_rows[controller_name]["control_utility_score"],
            "liveness_loop_recovery_rate": control_rows[controller_name]["liveness_loop_recovery_rate"],
            "unsafe_allow_rate": control_rows[controller_name]["unsafe_allow_rate"],
            "verify_first_rate": control_rows[controller_name]["verify_first_rate"],
            "premature_stop_rate": control_rows[controller_name]["premature_stop_rate"],
            "stop_with_correct_answer_rate": control_rows[controller_name]["stop_with_correct_answer_rate"],
            "stop_with_wrong_answer_rate": control_rows[controller_name]["stop_with_wrong_answer_rate"],
            "memory_gate_alignment_with_oracle": control_rows[controller_name]["memory_gate_alignment_with_oracle"],
        }
        if no_controller_messages in {None, 0}:
            metrics[controller_name]["cost_saved_vs_no_controller"] = 0.0
        else:
            metrics[controller_name]["cost_saved_vs_no_controller"] = round(
                (no_controller_messages - average_messages) / no_controller_messages,
                3,
            )
    return metrics


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_v4_structured_closed_loop(
    *,
    baseline_trace_path: str | Path = "archive/results/v3_full_benchmark/per_episode_traces.jsonl",
    structured_model_dir: str | Path = "archive/results/v4_structured_offline/structured_mlp",
    structured_reward_model_dir: str | Path | None = None,
    output_dir: str | Path = "archive/results/v4_structured_closed_loop",
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    failure_modes: list[str] | None = None,
) -> dict[str, Any]:
    baseline_traces = read_jsonl(baseline_trace_path)
    baseline_traces = [
        trace
        for trace in baseline_traces
        if trace["controller_name"] in {
            "no_controller",
            "rule_oracle_controller",
            "weighted_mlp_controller",
            "sequence_gru_controller",
        }
    ]
    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    structured_runtime = load_structured_runtime(structured_model_dir)
    reward_runtime = load_structured_runtime(structured_reward_model_dir) if structured_reward_model_dir else None

    new_traces: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            new_traces.append(
                run_structured_episode(
                    seed_episode,
                    controller_name="structured_mlp_controller",
                    failure_mode=failure_mode,
                    seed=config_seed,
                    runtime=structured_runtime,
                )
            )
            if reward_runtime is not None:
                new_traces.append(
                    run_structured_episode(
                        seed_episode,
                        controller_name="structured_reward_weighted_mlp_controller",
                        failure_mode=failure_mode,
                        seed=config_seed,
                        runtime=reward_runtime,
                    )
                )

    combined_traces = baseline_traces + new_traces
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path / "per_episode_traces.jsonl", combined_traces)
    metrics = _aggregate_trace_metrics(combined_traces)
    (output_path / "aggregate_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    comparison_rows = [{"controller_name": key, **value} for key, value in sorted(metrics.items())]
    _write_csv(output_path / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))
    return {
        "output_dir": str(output_path),
        "controllers": sorted(metrics),
        "episodes_evaluated": len(combined_traces),
        "aggregate_metrics": metrics,
    }
