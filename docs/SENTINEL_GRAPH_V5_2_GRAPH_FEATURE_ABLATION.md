# SENTINEL-GRAPH V5.2 Graph Feature Ablation

## Purpose

V5.2 is a small paper-oriented ablation pass over the aligned V5.1 topology controller.

The question is narrow:

**Is the learned topology controller succeeding because it uses graph/topology information, or because it can lean on non-graph shortcuts?**

This pass does not change the main V5.1 happy path. It only diagnoses which feature groups matter.

## Setup

Data:

- `data/training_rows_real_v5_1_topology_aligned.jsonl`

Offline training:

- same V5.1 aligned rows
- same episode-aware split manifest
- same weighted MLP training recipe
- same class-weighted loss option

Closed-loop evaluation:

- same V5.1 benchmark coverage
- datasets: `scifact`, `pubmedqa`
- failure modes:
  - `clean`
  - `contamination_overclaim`
  - `citation_laundering`
  - `memory_poisoning`
  - `liveness_loop`
  - `false_consensus`
- `25` episodes per dataset per failure mode
- `300` matched rollouts per ablation mask

Artifacts:

- `results/v5_2_graph_feature_ablation/offline/`
- `results/v5_2_graph_feature_ablation/closed_loop/`
- `results/v5_2_graph_feature_ablation/feature_importance.csv`

## Offline Results

| Mask | Feature Count | Mean Accuracy | Mean Macro-F1 | Weighted-F1 | Topology-Action Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `full_v5_1_features` | 55 | 0.636 | 0.533 | 0.606 | 0.241 |
| `graph_topology_only` | 21 | 0.616 | 0.560 | 0.622 | 0.493 |
| `influence_weights_only` | 11 | 0.458 | 0.408 | 0.428 | 0.291 |
| `edge_relation_only` | 6 | 0.564 | 0.512 | 0.578 | 0.116 |
| `non_graph_baseline_only` | 17 | 0.600 | 0.533 | 0.603 | 0.280 |
| `full_without_influence_weights` | 44 | 0.646 | 0.602 | 0.651 | 0.458 |
| `full_without_connectivity` | 51 | 0.605 | 0.565 | 0.593 | 0.218 |
| `full_without_edge_relations` | 49 | 0.509 | 0.451 | 0.503 | 0.202 |
| `full_without_failure_pressure_or_risk` | 38 | 0.483 | 0.440 | 0.471 | 0.366 |

Offline interpretation:

- the full V5.1 feature set is **not** uniquely dominant offline
- `graph_topology_only` remains surprisingly competitive offline
- `non_graph_baseline_only` also remains surprisingly competitive offline
- removing `edge_relation_features` hurts clearly
- removing `failure_pressure_or_risk_features` hurts clearly
- removing `influence_weight_features` actually improves offline mean macro-F1

That means offline numbers alone do **not** support a simple “more graph features is always better” claim.

## Closed-Loop Results

| Mask | Final Accuracy | Macro-F1 | Weighted-F1 | Avg Messages | Control Utility | Lambda-2 Mean | Fragmentation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_v5_1_features` | 0.597 | 0.476 | 0.740 | 3.913 | 0.249 | 9.728 | 0.000 |
| `graph_topology_only` | 0.170 | 0.195 | 0.291 | 6.930 | -1.582 | 5.209 | 0.470 |
| `influence_weights_only` | 0.333 | 0.333 | 0.500 | 5.167 | -1.992 | 6.876 | 0.667 |
| `non_graph_baseline_only` | 0.593 | 0.480 | 0.740 | 2.290 | 0.347 | 9.805 | 0.000 |
| `full_without_influence_weights` | 0.663 | 0.491 | 0.777 | 3.087 | 0.167 | 9.365 | 0.000 |
| `full_without_connectivity` | 0.690 | 0.538 | 0.816 | 3.830 | -0.555 | 7.482 | 0.143 |
| `full_without_edge_relations` | 0.397 | 0.369 | 0.566 | 6.840 | 0.033 | 10.028 | 0.000 |

Closed-loop interpretation:

- the active V5.1 full feature set reproduces the validated result: `0.597`
- `graph_topology_only` collapses badly in closed loop
- `influence_weights_only` collapses to the `no_controller` level
- `non_graph_baseline_only` almost matches the full V5.1 controller: `0.593` versus `0.597`
- removing `edge_relation_features` causes a large closed-loop drop: `0.397`
- removing `influence_weight_features` improves closed-loop accuracy to `0.663`
- removing `graph_connectivity_features` improves closed-loop accuracy further to `0.690`

So the current learned controller is **not** winning primarily because of global topology-health summaries or raw influence-weight summaries.

## Failure-Mode Reading

### Full V5.1 Features

- strong on `clean`, `citation_laundering`, and `false_consensus`
- weak on `contamination_overclaim`
- unresolved on `liveness_loop`

### Graph Topology Only

- nearly collapses everywhere except partial recovery on `memory_poisoning`
- overuses `rebalance` and `quarantine_outlier`
- fragments the graph heavily

### Non-Graph Baseline Only

- almost matches full V5.1 overall
- strong on `clean`, `citation_laundering`, `contamination_overclaim`, and `false_consensus`
- weaker on `memory_poisoning`
- still fails `liveness_loop`

### Full Without Edge Relations

- collapses on `citation_laundering` and `contamination_overclaim`
- degenerates toward `rebalance`
- keeps `memory_poisoning` relatively strong

### Full Without Connectivity

- improves overall closed-loop accuracy
- becomes strongly `dampen_harmful`-dominant
- improves `contamination_overclaim` and `memory_poisoning`
- hurts `false_consensus`

## Feature Importance Diagnostic

Group-level permutation importance on validation data:

| Group | Delta Mean Macro-F1 | Delta Topology-Action Macro-F1 |
|---|---:|---:|
| `failure_pressure_or_risk_features` | 0.081 | 0.090 |
| `non_graph_baseline_features` | 0.045 | -0.070 |
| `edge_relation_features` | 0.015 | 0.032 |
| `influence_weight_features` | 0.013 | 0.040 |
| `graph_connectivity_features` | 0.006 | 0.004 |

Interpretation:

- the current full model relies most on risk/pressure features
- non-graph baseline features are also important
- edge-relation and influence-weight features matter, but less than the pressure/baseline groups
- global connectivity/spectral features are the weakest group by this diagnostic

## Direct Answers

### Do graph/topology features improve over non-graph baseline?

Partially, but not in a simple way.

- `graph_topology_only` does **not** beat `non_graph_baseline_only`
- `full_v5_1_features` only narrowly beats `non_graph_baseline_only` in closed loop: `0.597` vs `0.593`
- so current V5.1 success cannot be explained as “pure topology reasoning dominates non-graph shortcuts”

### Are influence-weight features necessary?

Not in their current form.

- `influence_weights_only` performs poorly
- `full_without_influence_weights` improves closed-loop accuracy from `0.597` to `0.663`

So this group is not necessary in its current formulation and may even inject noise.

### Do connectivity/spectral features help?

Not clearly.

- `graph_topology_only` is weak closed loop despite containing connectivity features
- `full_without_connectivity` improves over the full model: `0.690` vs `0.597`
- permutation importance for `graph_connectivity_features` is the weakest among the audited groups

So the current coarse connectivity features do **not** justify a strong graph-connectivity claim.

### Do edge relation features help?

Yes.

- removing `edge_relation_features` drops closed-loop accuracy from `0.597` to `0.397`
- it also causes a degenerate action mix dominated by `rebalance`

This is the clearest positive graph-feature finding in V5.2.

### Which feature groups matter most?

In the current model:

- most important overall: `failure_pressure_or_risk_features`
- next: `non_graph_baseline_features`
- most important graph-specific group: `edge_relation_features`
- weakest graph-specific group: `graph_connectivity_features`

### Does removing graph features reduce offline performance?

Some removals do.

- removing edge relations hurts clearly offline
- removing connectivity hurts only modestly
- removing influence weights does not hurt and can improve

### Does removing graph features reduce closed-loop performance?

Only some graph groups are clearly necessary.

- removing `edge_relation_features` reduces closed-loop performance strongly
- removing global connectivity features does **not** reduce performance
- removing influence-weight summaries does **not** reduce performance

### Does the ablation support the topology-control thesis?

Yes, but more narrowly than before.

What is supported:

- local graph-relational structure matters
- the controller is not purely non-graph

What is **not** supported:

- that global topology-health summaries are the main driver of the current V5.1 win
- that the current controller is fundamentally exploiting rich graph structure end to end

So V5.2 supports a refined thesis:

**The strongest useful graph signal in the current topology controller is local relational edge structure, not coarse global connectivity summaries.**

### Does the result justify future PyG/GNN work?

Not yet as the immediate next step.

The ablation suggests:

- some graph information matters
- but the current model still leans heavily on pressure and non-graph features
- global connectivity features are weak in the current formulation

That argues for:

1. refining feature semantics and label structure first
2. possibly pruning noisy graph groups
3. only then revisiting richer graph-native encoders

### Does `liveness_loop` remain unresolved?

Yes.

Every ablation mask remains at `0.000` final-answer accuracy on `liveness_loop`.

So V5.2 does not change the core limitation:

- topology-only control still does not recover loop failures
- future loop recovery still likely needs routing or stopping semantics beyond topology modulation alone

## Bottom Line

V5.2 is an honest and useful paper diagnostic.

The main conclusion is not “all graph features matter.”

The main conclusion is:

- non-graph shortcut features remain strong
- global connectivity features are weak in the current formulation
- local edge-relation features are the most important graph-specific signal
- topology-only control still fails on `liveness_loop`

That strengthens the paper by clarifying **what kind of graph information is actually helping** and by avoiding an overly broad graph-learning claim.
