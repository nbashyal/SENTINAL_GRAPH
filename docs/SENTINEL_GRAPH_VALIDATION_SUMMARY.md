# SENTINEL-GRAPH Validation Summary

This repository is now organized around the validated **V5.1 topology-control** direction.

Broad V1-V4 history is preserved under [archive/](../archive/README.md). The active scientific claim is narrower:

**A learned sidecar can improve multi-agent behavior by controlling influence topology, even when it does not directly own memory policy or stopping policy.**

## Active Artifact Set

Main retained artifacts:

- [data/training_rows_real_v5_1_topology_aligned.jsonl](/Users/nirmalbashyal/SENTINEL-GRAPH/data/training_rows_real_v5_1_topology_aligned.jsonl)
- [results/v5_1_topology_offline](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_offline)
- [results/v5_1_topology_closed_loop](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_1_topology_closed_loop)
- [docs/SENTINEL_GRAPH_V5_TOPOLOGY_RESULTS.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_V5_TOPOLOGY_RESULTS.md)
- [docs/SENTINEL_GRAPH_V5_1_VALIDATION_REPORT.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_V5_1_VALIDATION_REPORT.md)

Archived broad-phase artifacts:

- [archive/docs](/Users/nirmalbashyal/SENTINEL-GRAPH/archive/docs)
- [archive/results](/Users/nirmalbashyal/SENTINEL-GRAPH/archive/results)

## V5 Summary

V5 established the narrow topology-control signal:

- learned MLP topology controller: `0.633` final-answer accuracy
- rule-oracle topology controller: `0.580`
- no-controller: `0.333`
- static equal weights: `0.333`

That was the first clear learned-controller win after the broader V3 and V4 explorations.

## V5.1 Alignment Summary

V5.1 fixed the one important caveat in V5:

- offline V5 rows had been built without the runtime failure-pressure perturbations
- runtime V5 features had been computed after those perturbations

V5.1 resolves that mismatch by routing both offline row generation and runtime featurization through the same shared topology-step path in [sentinel_graph/v5_topology.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology.py).

No direct leakage was found from:

- oracle topology labels
- gold final answers
- final outcomes
- controller identity
- future timesteps

## V5.1 Results

Offline:

- V5.1 MLP: `0.636` mean accuracy, `0.533` mean macro-F1
- V5.1 GRU: `0.613` mean accuracy, `0.568` mean macro-F1

Closed loop:

- `v5_1_learned_mlp_topology_controller`: `0.597`
- `rule_oracle_topology_controller`: `0.580`
- `v5_1_learned_gru_topology_controller`: `0.477`
- `no_controller`: `0.333`
- `static_equal_weights`: `0.333`

## Scientific Judgment

What is supported:

- the topology-only formulation is substantially better aligned than the earlier broad structured-control formulation
- the learned topology MLP clearly beats the non-intervening baselines
- after train/runtime alignment, the learned topology MLP still slightly beats the current conservative topology oracle
- `dampen_harmful` remains the most important beneficial learned behavior

What is not yet supported:

- that topology-only control solves `liveness_loop`
- that the GRU is the stronger online topology controller
- that the current oracle and action semantics are final

## Current Thesis

The current repo supports a focused and defensible claim:

**Influence-topology sidecar control is a viable learned-control problem for multi-agent scientific synthesis, but loop recovery still appears to require additional routing or stopping semantics beyond topology modulation alone.**

## Next-Step Recommendation

Stay on the topology-control line:

1. refine topology-action semantics around harmful-agent damping
2. improve loop-specific supervision
3. keep the V5.1 aligned feature path as the baseline

Only after that should the project revisit:

4. PyG feasibility
5. richer spectral diagnostics
6. reward-weighted or policy-style training

## V5.2 Graph Feature Ablation

V5.2 is a paper-oriented diagnostic pass over the aligned V5.1 topology controller.

Purpose:

- test whether the learned controller really benefits from graph/topology information
- distinguish graph-relational signal from non-graph shortcut signal

Headline result:

- the full V5.1 feature set reproduces the validated closed-loop result: `0.597`
- `non_graph_baseline_only` remains nearly as strong at `0.593`
- `graph_topology_only` collapses to `0.170`
- removing `edge_relation_features` drops closed-loop accuracy to `0.397`
- removing `graph_connectivity_features` improves closed-loop accuracy to `0.690`
- removing `influence_weight_features` improves closed-loop accuracy to `0.663`

Interpretation:

- some graph information matters, but not all graph information matters equally
- the clearest useful graph signal is local edge-relation structure
- the current controller is not winning primarily because of coarse global topology-health summaries
- non-graph pressure/task-state features remain very strong

Paper implication:

- V5.2 supports a narrower and more defensible topology thesis
- it does **not** justify jumping to PyG yet
- the next likely step is feature/label refinement and graph-feature pruning, not immediate graph-native modeling

Unchanged limitation:

- `liveness_loop` remains unresolved for every ablation mask

## V5.3 Group-Regularized MLP

V5.3 is a small refinement pass over the aligned V5.1 topology MLP.

Purpose:

- test whether ablation-informed feature selection improves the controller
- test whether group-aware dropout reduces dependence on noisy feature groups

Artifacts:

- [results/v5_3_group_regularized_mlp/offline/offline_summary.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/offline/offline_summary.csv)
- [results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_3_group_regularized_mlp/closed_loop/controller_comparison.csv)
- [docs/SENTINEL_GRAPH_V5_3_GROUP_REGULARIZED_MLP.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_V5_3_GROUP_REGULARIZED_MLP.md)

Headline result:

- V5.3 ablation-informed MLP improves offline:
  - `0.674` mean accuracy
  - `0.593` mean macro-F1
- but regresses in closed loop:
  - `0.487` final-answer accuracy
- V5.3 group-dropout MLP is more stable online:
  - `0.557` final-answer accuracy
- but it still does not beat the validated V5.1 MLP:
  - `v5_1_learned_mlp_topology_controller = 0.597`

Interpretation:

- V5.3 does not replace V5.1 as the paper headline model
- the ablation-informed subset appears to overcorrect and becomes too
  conservative online
- group dropout is a reasonable robustness idea, but in this pass it does not
  improve the main closed-loop result
- edge-relation features remain important, but preserving the right
  `dampen_harmful` intervention behavior matters more than offline macro-F1

Paper implication:

- V5.3 is best treated as a refinement attempt, not a new mainline result
- the stronger paper claim remains the validated V5.1 aligned topology MLP

## Classical Topology Baseline

For paper comparison, the repository now also includes a simple deterministic
`classical_topology_controller` built from transparent threshold rules over the
same runtime-available topology features.

Artifacts:

- [results/v5_classical_topology_baseline](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_classical_topology_baseline)
- [docs/SENTINEL_GRAPH_CLASSICAL_TOPOLOGY_BASELINE.md](/Users/nirmalbashyal/SENTINEL-GRAPH/docs/SENTINEL_GRAPH_CLASSICAL_TOPOLOGY_BASELINE.md)

Headline result:

- `classical_topology_controller = 0.333`
- `v5_1_learned_mlp_topology_controller = 0.597`
- `rule_oracle_topology_controller = 0.580`
- `no_controller = 0.333`
- `static_equal_weights = 0.333`

Interpretation:

- the classical controller is a useful transparent baseline, but it does not
  beat the non-intervening baselines on final-answer accuracy
- the learned MLP clearly outperforms this simple hand-designed graph-control
  policy
- the classical controller helps mainly on `clean` and `memory_poisoning`, but
  remains brittle on `citation_laundering`, `contamination_overclaim`,
  `false_consensus`, and `liveness_loop`
- `liveness_loop` remains unresolved for every topology-only controller,
  including the classical baseline

Paper implication:

- the topology-control result is not just "any reasonable graph rule helps"
- the learned controller appears to capture intervention structure that the
  simple classical threshold policy misses
