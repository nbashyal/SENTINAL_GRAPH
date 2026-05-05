# SENTINEL-GRAPH V5 Topology Control Plan

## Why V5

V3 showed that learned sidecar control changes closed-loop behavior, but the original outcome metric was too coarse and the controller action space was too broad.

V4 then tested a large structured diagnosis and action-package formulation. That made the supervision richer, but it also made the first refinement too ambitious. The controller had to learn memory semantics, stop semantics, loop handling, and outcome prediction all at once.

V5 narrows the problem intentionally:

Can a learned sidecar maintain healthy multi-agent communication topology by amplifying productive agents, damping harmful agents, and avoiding domination or fragmentation?

## Why Topology Control Is Natural Here

SENTINEL-GRAPH already models an agent communication graph with weighted influence edges. That makes topology health a direct graph-control problem:

- productive agents should retain enough influence to correct the process
- harmful or low-quality agents should not dominate the graph
- the graph should remain connected enough for recovery, not collapse into isolated or over-centralized behavior

This is a more focused question than broad intervention packages, and it fits the graph-first design of the project.

## V5 Action Space

V5 only predicts topology-control actions:

- `preserve`
- `amplify_productive`
- `dampen_harmful`
- `rebalance`
- `quarantine_outlier`

V5 explicitly does not predict:

- memory gating
- stop readiness
- verify-before-memory
- broad bundled action packages
- outcome heads

Those are intentionally deferred so the controller can focus on influence modulation only.

## V5 Features

Topology features include:

- `graph_density`
- `connected_component_count`
- `lambda_2_algebraic_connectivity`
- `influence_entropy`
- `max_agent_weight`
- `dominant_agent_ratio`
- `harmful_agent_weight_share`
- `productive_agent_weight_share`
- `critic_agent_weight_share`
- `disagreement_edge_count`
- `agreement_edge_count`
- `support_edge_count`
- `contradiction_edge_count`
- `influence_weight_variance`
- `weight_change_since_last_round`
- `repeated_source_influence`
- `evidence_supported_agent_ratio`

Diagnostic targets include:

- `fragmentation_risk`
- `domination_risk`
- `harmful_influence_risk`
- `productive_agent_underweighted`

## Modeling Scope

V5 trains simple CPU-friendly controllers:

- weighted MLP topology controller
- sequence-GRU topology controller

No PyTorch Geometric is used in V5.
No reinforcement learning is used in V5.
No spectral regularization is used in V5.

## Closed-Loop Scope

The V5 closed-loop runner modifies only agent influence and communication weights. The simulator continues through the same task templates, but the sidecar action changes graph weights and therefore changes topology-health diagnostics over the rollout.

Baseline controllers:

- `no_controller`
- `static_equal_weights`
- `rule_oracle_topology_controller`
- `learned_mlp_topology_controller`
- `learned_gru_topology_controller`

## Topology-Health Metrics

Offline:

- accuracy
- macro-F1
- weighted-F1
- per-class F1
- confusion matrices

Closed loop:

- `final_answer_accuracy`
- `liveness_failure_rate`
- `average_messages`
- `control_utility_score`
- `influence_entropy`
- `lambda_2_mean`
- `fragmentation_rate`
- `dominant_agent_ratio`
- `harmful_agent_weight_share`
- `productive_agent_weight_share`
- `weight_shift_toward_productive_agents`
- `weight_shift_away_from_harmful_agents`

Spectral diagnostics are included for analysis only:

- `lambda_2` before and after action
- `delta_lambda_2`
- component counts before and after
- density before and after

## Why PyG, RL, and Spectral Regularization Are Deferred

The main question in V5 is not whether a richer model class can help. The main question is whether the narrower graph-control problem is better aligned with what a learned sidecar can actually learn and improve.

So V5 intentionally defers:

- graph-native PyG encoders
- reinforcement learning
- spectral regularization

If V5 shows a clean signal, those become follow-on questions. If V5 stays unstable, the next step should remain label and simulator refinement rather than architectural escalation.
