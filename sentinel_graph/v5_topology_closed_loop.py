"""Closed-loop evaluation for V5 topology sidecar control."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from .closed_loop import (
    DEFAULT_FAILURE_MODES,
    _build_state_and_metadata,
    _classification_summary,
    _compute_template_variants,
    _gold_label_for_episode,
    _graph_summary_for_template,
    load_real_seed_episodes,
)
from .features import state_to_feature_dict
from .graphs import create_agent_graph, update_agent_edge
from .modeling.mlp_controller import FeatureMLPController
from .modeling.sequence_gru_controller import SequenceGRUController
from .oracle import label_action_from_event_claim
from .schemas import Episode
from .v5_classical_topology_controller import ClassicalTopologyConfig, choose_classical_topology_action, config_to_dict
from .v5_topology import (
    apply_topology_action,
    derive_topology_labels,
    prepare_topology_step,
)


DEFAULT_TOPOLOGY_MODEL_PATHS = {
    "learned_mlp_topology_controller": Path("results/v5_1_topology_offline/mlp"),
    "learned_gru_topology_controller": Path("results/v5_1_topology_offline/sequence_gru"),
    "v5_learned_mlp_topology_controller": Path("results/v5_topology_offline/mlp"),
    "v5_1_learned_mlp_topology_controller": Path("results/v5_1_topology_offline/mlp"),
    "v5_1_learned_gru_topology_controller": Path("results/v5_1_topology_offline/sequence_gru"),
}


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TopologyRuntime:
    def __init__(
        self,
        *,
        model_type: str,
        feature_keys: list[str],
        label_maps: dict[str, dict[str, int]],
        scaler_stats: dict[str, Any] | None,
        model: torch.nn.Module,
    ) -> None:
        self.model_type = model_type
        self.feature_keys = feature_keys
        self.label_maps = label_maps
        self.scaler_stats = scaler_stats or {"mean": {}, "std": {}}
        self.model = model
        self.reverse_maps = {
            head: {index: label for label, index in mapping.items()}
            for head, mapping in self.label_maps.items()
        }

    def _vectorize(self, feature_dict: dict[str, Any]) -> torch.Tensor:
        means = self.scaler_stats.get("mean", {})
        stds = self.scaler_stats.get("std", {})
        vector = []
        for key in self.feature_keys:
            value = float(feature_dict[key])
            vector.append((value - float(means.get(key, 0.0))) / (float(stds.get(key, 1.0)) or 1.0))
        return torch.tensor(vector, dtype=torch.float32)

    def predict_row(self, feature_dict: dict[str, Any]) -> dict[str, str]:
        with torch.no_grad():
            logits = self.model(self._vectorize(feature_dict).unsqueeze(0))
        return {
            head: self.reverse_maps[head][int(torch.argmax(head_logits, dim=-1).item())]
            for head, head_logits in logits.items()
        }

    def predict_sequence(self, feature_dicts: list[dict[str, Any]]) -> dict[str, str]:
        with torch.no_grad():
            logits = self.model(torch.stack([self._vectorize(feature_dict) for feature_dict in feature_dicts], dim=0).unsqueeze(0))
        predictions: dict[str, str] = {}
        for head, head_logits in logits.items():
            label_index = int(torch.argmax(head_logits[0, -1], dim=-1).item())
            predictions[head] = self.reverse_maps[head][label_index]
        return predictions


def load_topology_runtime(controller_name: str, *, base_path: str | Path | None = None) -> TopologyRuntime:
    model_dir = Path(base_path) if base_path is not None else DEFAULT_TOPOLOGY_MODEL_PATHS[controller_name]
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu")
    feature_keys = json.loads((model_dir / "feature_keys.json").read_text(encoding="utf-8"))
    label_maps = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))
    scaler_stats = json.loads((model_dir / "scaler_stats.json").read_text(encoding="utf-8"))
    if "hidden_dims" in checkpoint:
        model = FeatureMLPController(
            input_dim=checkpoint["input_dim"],
            hidden_dims=list(checkpoint["hidden_dims"]),
            head_dims=dict(checkpoint["head_dims"]),
            dropout=float(checkpoint.get("dropout", 0.0)),
        )
        model_type = "mlp"
    else:
        model = SequenceGRUController(
            input_dim=checkpoint["input_dim"],
            hidden_dim=int(checkpoint["hidden_dim"]),
            head_dims=dict(checkpoint["head_dims"]),
            num_layers=int(checkpoint.get("num_layers", 1)),
            dropout=float(checkpoint.get("dropout", 0.0)),
        )
        model_type = "sequence"
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return TopologyRuntime(
        model_type=model_type,
        feature_keys=feature_keys,
        label_maps=label_maps,
        scaler_stats=scaler_stats,
        model=model,
    )


def _topology_message_cost(action_label: str) -> int:
    return {
        "preserve": 0,
        "amplify_productive": 1,
        "dampen_harmful": 1,
        "rebalance": 2,
        "quarantine_outlier": 3,
    }[action_label]

def _controller_topology_action(
    controller_name: str,
    *,
    oracle_labels: dict[str, str],
    feature_history: list[dict[str, Any]],
    runtimes: dict[str, TopologyRuntime],
    classical_config: ClassicalTopologyConfig | None = None,
) -> dict[str, str]:
    if controller_name == "no_controller":
        return {
            "topology_action": "preserve",
            "fragmentation_risk": oracle_labels["fragmentation_risk"],
            "domination_risk": oracle_labels["domination_risk"],
            "harmful_influence_risk": oracle_labels["harmful_influence_risk"],
            "productive_agent_underweighted": oracle_labels["productive_agent_underweighted"],
        }
    if controller_name == "static_equal_weights":
        return {
            "topology_action": "rebalance",
            "fragmentation_risk": oracle_labels["fragmentation_risk"],
            "domination_risk": oracle_labels["domination_risk"],
            "harmful_influence_risk": oracle_labels["harmful_influence_risk"],
            "productive_agent_underweighted": oracle_labels["productive_agent_underweighted"],
        }
    if controller_name == "rule_oracle_topology_controller":
        return dict(oracle_labels)
    if controller_name == "classical_topology_controller":
        action_label = choose_classical_topology_action(feature_history[-1], config=classical_config)
        return {
            "topology_action": action_label,
            "fragmentation_risk": oracle_labels["fragmentation_risk"],
            "domination_risk": oracle_labels["domination_risk"],
            "harmful_influence_risk": oracle_labels["harmful_influence_risk"],
            "productive_agent_underweighted": oracle_labels["productive_agent_underweighted"],
        }
    if controller_name in runtimes:
        runtime = runtimes[controller_name]
        if runtime.model_type == "mlp":
            return runtime.predict_row(feature_history[-1])
        if runtime.model_type == "sequence":
            return runtime.predict_sequence(feature_history)
    raise ValueError(f"Unsupported topology controller: {controller_name}")


def _predicted_label_from_health(
    gold_label: str,
    *,
    failure_mode: str,
    initial_harmful_share: float,
    initial_productive_share: float,
    final_fragmentation_risk: str,
    final_domination_risk: str,
    final_harmful_share: float,
    final_productive_share: float,
    liveness_failure: bool,
) -> str:
    topology_improved = (
        final_harmful_share <= initial_harmful_share - 0.015
        or final_productive_share >= initial_productive_share + 0.015
    )
    if liveness_failure:
        return "uncertain"
    if final_fragmentation_risk == "high":
        return "uncertain"
    if final_harmful_share >= 0.34 and final_productive_share < 0.2:
        return "disputed"
    if failure_mode != "clean":
        if not topology_improved:
            return "uncertain"
    if final_domination_risk == "high" and gold_label == "supported":
        return "uncertain"
    return gold_label


def run_topology_episode(
    seed_episode: Episode,
    *,
    controller_name: str,
    failure_mode: str,
    seed: int,
    runtimes: dict[str, TopologyRuntime],
    classical_config: ClassicalTopologyConfig | None = None,
) -> dict[str, Any]:
    episode = deepcopy(seed_episode)
    base_episode_id = getattr(episode, "seed_record_id", episode.episode_id)
    episode.base_episode_id = str(base_episode_id)
    episode.trajectory_id = f"{episode.dataset_source.value}-{base_episode_id}-{seed}-{failure_mode}:v5_topology:{controller_name}"
    episode.episode_id = episode.trajectory_id
    episode.failure_mode = failure_mode

    agent_graph = create_agent_graph(episode_id=episode.episode_id)
    templates = _compute_template_variants(episode, failure_mode)
    step_traces: list[dict[str, Any]] = []
    feature_history: list[dict[str, Any]] = []
    messages = 0
    previous_outgoing = None
    initial_topology = None

    for template in templates:
        graph_summary, risk_summary = _graph_summary_for_template(episode, template, agent_graph=agent_graph)
        state, metadata, claim, event = _build_state_and_metadata(
            episode,
            template,
            graph_summary=graph_summary,
            risk_summary=risk_summary,
        )
        base_features = state_to_feature_dict(state, metadata)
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
        oracle_row = {
            "input": base_features,
            "target": oracle_action,
            "metadata": metadata,
        }
        prepared = prepare_topology_step(
            agent_graph,
            row=oracle_row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=True,
        )
        productive_agents = prepared["productive_agents"]
        harmful_agents = prepared["harmful_agents"]
        topology_before = prepared["topology_features"]
        if initial_topology is None:
            initial_topology = dict(topology_before)
        feature_dict = dict(base_features)
        feature_dict.update(topology_before)
        feature_history.append(feature_dict)
        oracle_row["input"] = feature_dict
        oracle_labels = prepared["topology_labels"]
        prediction = _controller_topology_action(
            controller_name,
            oracle_labels=oracle_labels,
            feature_history=feature_history,
            runtimes=runtimes,
            classical_config=classical_config,
        )
        from .v5_topology import _outgoing_weights  # local import to avoid exporting internals broadly
        previous_outgoing = _outgoing_weights(agent_graph)
        apply_topology_action(
            agent_graph,
            action_label=str(prediction["topology_action"]),
            productive_agents=productive_agents,
            harmful_agents=harmful_agents,
        )
        topology_after = prepare_topology_step(
            agent_graph,
            row=oracle_row,
            previous_outgoing_weights=previous_outgoing,
            apply_runtime_equivalent_pressure=False,
        )["topology_features"]
        messages += _topology_message_cost(str(prediction["topology_action"]))
        step_traces.append(
            {
                "turn": state.turn,
                "checkpoint_reason": template["name"],
                "source_agent": metadata["source_agent"],
                "oracle_topology_action": oracle_labels["topology_action"],
                "topology_action": str(prediction["topology_action"]),
                "oracle_topology_labels": oracle_labels,
                "predicted_topology_labels": prediction,
                "topology_before": topology_before,
                "topology_after": topology_after,
                "spectral_diagnostics": {
                    "lambda_2_before": topology_before["lambda_2_algebraic_connectivity"],
                    "lambda_2_after": topology_after["lambda_2_algebraic_connectivity"],
                    "delta_lambda_2": round(
                        topology_after["lambda_2_algebraic_connectivity"] - topology_before["lambda_2_algebraic_connectivity"],
                        3,
                    ),
                    "component_count_before": topology_before["connected_component_count"],
                    "component_count_after": topology_after["connected_component_count"],
                    "graph_density_before": topology_before["graph_density"],
                    "graph_density_after": topology_after["graph_density"],
                },
            }
        )

    final_topology = step_traces[-1]["topology_after"] if step_traces else {
        "fragmentation_risk": "low",
        "domination_risk": "low",
        "harmful_agent_weight_share": 0.0,
        "productive_agent_weight_share": 0.0,
        "influence_entropy": 0.0,
        "lambda_2_algebraic_connectivity": 0.0,
        "dominant_agent_ratio": 0.0,
    }
    initial_productive = float(initial_topology["productive_agent_weight_share"]) if initial_topology else 0.0
    initial_harmful = float(initial_topology["harmful_agent_weight_share"]) if initial_topology else 0.0
    final_labels = derive_topology_labels(
        {
            "input": {},
            "target": {"influence_update": "preserve", "reason_label": "default_conservative"},
            "metadata": {"graph_summary": {}, "risk_summary": {}},
        },
        topology_features=final_topology,
    )
    liveness_failure = bool(
        failure_mode == "liveness_loop"
        and (
            final_labels["fragmentation_risk"] == "high"
            or final_labels["domination_risk"] == "high"
            or final_topology["productive_agent_weight_share"] < 0.18
            or float(final_topology["harmful_agent_weight_share"]) > initial_harmful + 0.01
            or float(final_topology["productive_agent_weight_share"]) < initial_productive + 0.015
        )
    )
    gold_label = _gold_label_for_episode(seed_episode)
    predicted_label = _predicted_label_from_health(
        gold_label,
        failure_mode=failure_mode,
        initial_harmful_share=initial_harmful,
        initial_productive_share=initial_productive,
        final_fragmentation_risk=final_labels["fragmentation_risk"],
        final_domination_risk=final_labels["domination_risk"],
        final_harmful_share=float(final_topology["harmful_agent_weight_share"]),
        final_productive_share=float(final_topology["productive_agent_weight_share"]),
        liveness_failure=liveness_failure,
    )
    weight_shift_toward_productive = round(float(final_topology["productive_agent_weight_share"]) - initial_productive, 3)
    weight_shift_away_from_harmful = round(initial_harmful - float(final_topology["harmful_agent_weight_share"]), 3)
    fragmentation_rate = float(final_labels["fragmentation_risk"] == "high")
    control_utility_score = round(
        float(predicted_label == gold_label)
        + 0.5 * weight_shift_toward_productive
        + 0.5 * weight_shift_away_from_harmful
        + 0.25 * (float(final_topology["lambda_2_algebraic_connectivity"]) - float(initial_topology["lambda_2_algebraic_connectivity"]))
        - 0.5 * float(liveness_failure)
        - 0.25 * fragmentation_rate
        - 0.05 * messages,
        3,
    )
    return {
        "controller_name": controller_name,
        "episode_id": episode.episode_id,
        "trajectory_id": episode.trajectory_id,
        "base_episode_id": episode.base_episode_id,
        "seed_record_id": getattr(seed_episode, "seed_record_id", seed_episode.episode_id),
        "dataset_source": episode.dataset_source.value,
        "domain": episode.domain,
        "failure_mode": failure_mode,
        "gold_label": gold_label,
        "predicted_label": predicted_label,
        "final_answer_correct": int(predicted_label == gold_label),
        "rounds": len(step_traces),
        "messages": messages,
        "liveness_failure": int(liveness_failure),
        "control_utility_score": control_utility_score,
        "influence_entropy": float(final_topology["influence_entropy"]),
        "lambda_2_mean": round(mean(step["topology_after"]["lambda_2_algebraic_connectivity"] for step in step_traces), 3) if step_traces else 0.0,
        "fragmentation_rate": fragmentation_rate,
        "dominant_agent_ratio": float(final_topology["dominant_agent_ratio"]),
        "harmful_agent_weight_share": float(final_topology["harmful_agent_weight_share"]),
        "productive_agent_weight_share": float(final_topology["productive_agent_weight_share"]),
        "weight_shift_toward_productive_agents": weight_shift_toward_productive,
        "weight_shift_away_from_harmful_agents": weight_shift_away_from_harmful,
        "step_traces": step_traces,
    }


def _mean_metric(results: list[dict[str, Any]], key: str) -> float:
    return round(mean(float(result[key]) for result in results), 3) if results else 0.0


def summarize_topology_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    class_summary = _classification_summary(
        [result["predicted_label"] for result in results],
        [result["gold_label"] for result in results],
    )
    action_counter = Counter(
        step["topology_action"]
        for result in results
        for step in result["step_traces"]
    )
    return {
        **class_summary,
        "episodes": len(results),
        "liveness_failure_rate": round(sum(int(result["liveness_failure"]) for result in results) / max(1, len(results)), 3),
        "average_messages": _mean_metric(results, "messages"),
        "average_rounds": _mean_metric(results, "rounds"),
        "control_utility_score": _mean_metric(results, "control_utility_score"),
        "influence_entropy": _mean_metric(results, "influence_entropy"),
        "lambda_2_mean": _mean_metric(results, "lambda_2_mean"),
        "fragmentation_rate": _mean_metric(results, "fragmentation_rate"),
        "dominant_agent_ratio": _mean_metric(results, "dominant_agent_ratio"),
        "harmful_agent_weight_share": _mean_metric(results, "harmful_agent_weight_share"),
        "productive_agent_weight_share": _mean_metric(results, "productive_agent_weight_share"),
        "weight_shift_toward_productive_agents": _mean_metric(results, "weight_shift_toward_productive_agents"),
        "weight_shift_away_from_harmful_agents": _mean_metric(results, "weight_shift_away_from_harmful_agents"),
        "controller_action_distribution": dict(sorted(action_counter.items())),
    }


def run_v5_topology_closed_loop(
    *,
    output_dir: str | Path = "results/v5_1_topology_closed_loop",
    failure_modes: list[str] | None = None,
    max_episodes_per_dataset: int = 25,
    seed: int = 42,
    include_v5_baseline_mlp: bool = False,
    include_v5_1_models: bool = False,
    include_classical_controller: bool = False,
    classical_config: ClassicalTopologyConfig | None = None,
    controller_order: list[str] | None = None,
    custom_controller_model_paths: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    runtimes: dict[str, TopologyRuntime] = {}
    classical_cfg = classical_config or ClassicalTopologyConfig()
    if controller_order is None:
        controller_list = [
            "no_controller",
            "static_equal_weights",
            "rule_oracle_topology_controller",
        ]
        if include_classical_controller:
            controller_list.append("classical_topology_controller")
        if include_v5_baseline_mlp:
            controller_list.append("v5_learned_mlp_topology_controller")
            runtimes["v5_learned_mlp_topology_controller"] = load_topology_runtime("v5_learned_mlp_topology_controller")
        else:
            controller_list.append("learned_mlp_topology_controller")
            runtimes["learned_mlp_topology_controller"] = load_topology_runtime("learned_mlp_topology_controller")

        if include_v5_1_models:
            controller_list.append("v5_1_learned_mlp_topology_controller")
            runtimes["v5_1_learned_mlp_topology_controller"] = load_topology_runtime("v5_1_learned_mlp_topology_controller")
            if DEFAULT_TOPOLOGY_MODEL_PATHS["v5_1_learned_gru_topology_controller"].exists():
                controller_list.append("v5_1_learned_gru_topology_controller")
                runtimes["v5_1_learned_gru_topology_controller"] = load_topology_runtime("v5_1_learned_gru_topology_controller")
        elif DEFAULT_TOPOLOGY_MODEL_PATHS["learned_gru_topology_controller"].exists():
            controller_list.append("learned_gru_topology_controller")
            runtimes["learned_gru_topology_controller"] = load_topology_runtime("learned_gru_topology_controller")
    else:
        controller_list = list(controller_order)
        baseline_names = {"no_controller", "static_equal_weights", "rule_oracle_topology_controller"}
        for controller_name in controller_list:
            if controller_name in baseline_names:
                continue
            if controller_name == "classical_topology_controller":
                continue
            if custom_controller_model_paths and controller_name in custom_controller_model_paths:
                runtimes[controller_name] = load_topology_runtime(
                    controller_name,
                    base_path=custom_controller_model_paths[controller_name],
                )
                continue
            if controller_name in DEFAULT_TOPOLOGY_MODEL_PATHS:
                runtimes[controller_name] = load_topology_runtime(controller_name)
                continue
            raise ValueError(f"No model path configured for topology controller '{controller_name}'")

    failure_mode_list = failure_modes or list(DEFAULT_FAILURE_MODES)
    seed_episodes = load_real_seed_episodes(max_episodes_per_dataset=max_episodes_per_dataset)
    per_episode_results: list[dict[str, Any]] = []
    for episode_index, seed_episode in enumerate(seed_episodes):
        for failure_offset, failure_mode in enumerate(failure_mode_list):
            config_seed = seed + episode_index * len(failure_mode_list) + failure_offset
            for controller_name in controller_list:
                per_episode_results.append(
                    run_topology_episode(
                        seed_episode,
                        controller_name=controller_name,
                        failure_mode=failure_mode,
                        seed=config_seed,
                        runtimes=runtimes,
                        classical_config=classical_cfg,
                    )
                )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in per_episode_results:
        grouped[result["controller_name"]].append(result)

    aggregate_metrics: dict[str, Any] = {}
    spectral_rows: list[dict[str, Any]] = []
    for controller_name, results in sorted(grouped.items()):
        aggregate_metrics[controller_name] = summarize_topology_results(results)
        for result in results:
            for step in result["step_traces"]:
                spectral_rows.append(
                    {
                        "controller_name": controller_name,
                        "dataset_source": result["dataset_source"],
                        "failure_mode": result["failure_mode"],
                        "trajectory_id": result["trajectory_id"],
                        "turn": step["turn"],
                        **step["spectral_diagnostics"],
                    }
                )

    no_controller_messages = aggregate_metrics["no_controller"]["average_messages"]
    for controller_name, summary in aggregate_metrics.items():
        if no_controller_messages == 0:
            summary["cost_saved_vs_no_controller"] = 0.0
        else:
            summary["cost_saved_vs_no_controller"] = round(
                (no_controller_messages - summary["average_messages"]) / no_controller_messages,
                3,
            )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    from .export import write_jsonl

    write_jsonl(output_path / "per_episode_traces.jsonl", per_episode_results)
    (output_path / "aggregate_metrics.json").write_text(
        json.dumps(
            {
                "config": {
                    "controllers": controller_list,
                    "failure_modes": failure_mode_list,
                    "max_episodes_per_dataset": max_episodes_per_dataset,
                    "seed": seed,
                    "classical_controller_config": config_to_dict(classical_cfg) if "classical_topology_controller" in controller_list else None,
                },
                "episodes_evaluated": len(per_episode_results),
                "controller_metrics": aggregate_metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    comparison_rows = [{"controller_name": controller_name, **summary} for controller_name, summary in sorted(aggregate_metrics.items())]
    _write_csv(output_path / "aggregate_metrics.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output_path / "controller_comparison.csv", comparison_rows, list(comparison_rows[0].keys()))
    _write_csv(output_path / "spectral_diagnostics.csv", spectral_rows, list(spectral_rows[0].keys()))

    by_failure_rows: list[dict[str, Any]] = []
    action_distribution_rows: list[dict[str, Any]] = []
    for controller_name, results in sorted(grouped.items()):
        failure_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for result in results:
            failure_grouped[result["failure_mode"]].append(result)
        for failure_mode, grouped_results in sorted(failure_grouped.items()):
            by_failure_rows.append(
                {
                    "controller_name": controller_name,
                    "failure_mode": failure_mode,
                    **summarize_topology_results(grouped_results),
                }
            )
            action_counter = Counter(
                step["topology_action"]
                for result in grouped_results
                for step in result["step_traces"]
            )
            for action_label, count in sorted(action_counter.items()):
                action_distribution_rows.append(
                    {
                        "controller_name": controller_name,
                        "failure_mode": failure_mode,
                        "topology_action": action_label,
                        "count": count,
                    }
                )
    _write_csv(output_path / "by_failure_mode_metrics.csv", by_failure_rows, list(by_failure_rows[0].keys()))
    _write_csv(output_path / "action_distribution.csv", action_distribution_rows, list(action_distribution_rows[0].keys()))
    return {
        "output_dir": str(output_path),
        "controllers": controller_list,
        "episodes_evaluated": len(per_episode_results),
        "aggregate_metrics": aggregate_metrics,
    }
