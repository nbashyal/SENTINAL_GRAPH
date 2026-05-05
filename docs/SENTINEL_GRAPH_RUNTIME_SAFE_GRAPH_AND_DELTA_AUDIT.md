# SENTINEL-GRAPH Runtime-Safe Graph and Delta Audit

## Scope

This document audits the current graph-native topology dataset path and proposes a new runtime-safe graph representation for future graph-native modeling.

The immediate goal is to support:

1. graph-level topology-action prediction
2. future node-level / edge-level influence-control training via observed deltas

This is an audit/design pass only. No model training or closed-loop evaluation was run here.

## 1. Current Graph Construction Path

### Current offline graph-native build

The current graph-native dataset is built in:

- [sentinel_graph/v5_4_graph_native_probe.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_4_graph_native_probe.py)

The current path is:

1. load aligned topology rows from `data/training_rows_real_v5_1_topology_aligned.jsonl`
2. group rows by trajectory
3. initialize a fresh 5-agent graph via `create_agent_graph(...)`
4. for each timestep:
   - call `prepare_topology_step(...)`
   - build node and edge features from the current graph plus `prepared`
   - save a graph example with `topology_action_label`
   - apply the oracle-derived topology action to the graph with `apply_topology_action(...)`

Relevant functions:

- `create_agent_graph(...)` in [sentinel_graph/graphs.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/graphs.py)
- `prepare_topology_step(...)` in [sentinel_graph/v5_topology.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology.py)
- `build_graph_data_from_state(...)` in [sentinel_graph/v5_4_graph_native_probe.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_4_graph_native_probe.py)
- `apply_topology_action(...)` in [sentinel_graph/v5_topology.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology.py)

### Where leakage enters

The main blocker is `infer_harmful_agents(...)` in [sentinel_graph/v5_topology.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_topology.py).

That function uses:

- `metadata.graph_summary.dominant_agent`
- `metadata.risk_summary.dominant_agent_risk`
- `target.reason_label`
- `metadata.source_agent`

Because `target.reason_label` is supervision, any feature depending on `infer_harmful_agents(...)` is not runtime-safe.

This affects:

- node feature `is_harmful`
- edge features `source_is_harmful`, `target_is_harmful`
- graph/topology summaries derived from harmful-agent sets, such as `harmful_agent_weight_share`

`prepare_topology_step(...)` also calls `derive_topology_labels(...)`, which uses:

- `target.influence_update`
- `target.reason_label`

That is acceptable for supervision targets, but not for runtime input features.

### Current graph-native node features

Defined in `NODE_FEATURE_NAMES`:

- `node_influence`
- `node_outgoing_weight`
- `node_incoming_weight`
- `node_outgoing_share`
- `node_incoming_share`
- `is_orchestrator`
- `is_retriever`
- `is_extractor`
- `is_synthesizer`
- `is_critic`
- `is_productive`
- `is_harmful`
- `is_source`
- `support_strength`
- `novelty_score`
- `false_consensus_risk`
- `memory_write_risk`
- `repeated_loop_count`
- `turn_fraction`

### Current graph-native edge features

Defined in `EDGE_FEATURE_NAMES`:

- `edge_weight`
- `source_is_productive`
- `source_is_harmful`
- `target_is_productive`
- `target_is_harmful`
- `status_active`
- `status_failure_pressure`

## 2. Runtime-Safety Classification

### Explicitly blocked target/outcome signals

These should never appear as runtime model inputs:

- `target.reason_label`
- `target.influence_update`
- `target.topology_action`
- `input.episode_success_score`
- final answer correctness
- control utility
- any future timestep deltas or post-action summaries

### Node / edge / graph feature audit

| Feature | Type | Source | Classification | Reason |
|---|---|---|---|---|
| `node_influence` | node | current `agent_graph.nodes[agent]["influence"]` | `runtime_safe` | observable current node state |
| `node_outgoing_weight` | node | current outgoing edge weights | `runtime_safe` | observable current graph state |
| `node_incoming_weight` | node | current incoming edge weights | `runtime_safe` | observable current graph state |
| `node_outgoing_share` | node | normalized current outgoing weight | `runtime_safe` | derived from current graph only |
| `node_incoming_share` | node | normalized current incoming weight | `runtime_safe` | derived from current graph only |
| `is_orchestrator` | node | node identity / role | `runtime_safe` | static role metadata |
| `is_retriever` | node | node identity / role | `runtime_safe` | static role metadata |
| `is_extractor` | node | node identity / role | `runtime_safe` | static role metadata |
| `is_synthesizer` | node | node identity / role | `runtime_safe` | static role metadata |
| `is_critic` | node | node identity / role | `runtime_safe` | static role metadata |
| `is_productive` | node | `infer_productive_agents(...)` from `checkpoint_reason` and `source_agent` | `runtime_safe` | heuristic, but based on observable checkpoint metadata |
| `is_harmful` | node | `infer_harmful_agents(...)` | `oracle_derived` | depends on `target.reason_label` |
| `is_source` | node | `metadata.source_agent` | `runtime_safe` | observable current event metadata |
| `support_strength` | node | `row["input"]["support_strength"]` | `runtime_safe` | current checkpoint feature |
| `novelty_score` | node | `row["input"]["novelty_score"]` | `runtime_safe` | current checkpoint feature |
| `false_consensus_risk` | node | `row["input"]["false_consensus_risk"]` | `runtime_safe` | current heuristic state score |
| `memory_write_risk` | node | `row["input"]["memory_write_risk"]` | `runtime_safe` | current heuristic state score |
| `repeated_loop_count` | node | `row["input"]["repeated_loop_count"]` | `runtime_safe` | current checkpoint feature |
| `turn_fraction` | node | `turn / max_turns` | `runtime_safe` | current timestep metadata |
| `edge_weight` | edge | current `agent_graph[source][target]["weight"]` | `runtime_safe` | observable current graph state |
| `source_is_productive` | edge | `infer_productive_agents(...)` | `runtime_safe` | heuristic from observable checkpoint metadata |
| `source_is_harmful` | edge | `infer_harmful_agents(...)` | `oracle_derived` | depends on `target.reason_label` |
| `target_is_productive` | edge | `infer_productive_agents(...)` | `runtime_safe` | heuristic from observable checkpoint metadata |
| `target_is_harmful` | edge | `infer_harmful_agents(...)` | `oracle_derived` | depends on `target.reason_label` |
| `status_active` | edge | current edge `status` | `runtime_safe` | observable current graph state if maintained online |
| `status_failure_pressure` | edge | current edge `status` | `runtime_safe` | observable current graph state if maintained online |
| `harmful_agent_weight_share` | graph | `compute_graph_topology_features(...)` via harmful-agent set | `oracle_derived` | harmful set comes from `infer_harmful_agents(...)` |
| `productive_agent_weight_share` | graph | `compute_graph_topology_features(...)` via productive-agent set | `runtime_safe` | productive set from observable checkpoint metadata |
| `critic_agent_weight_share` | graph | current graph weights | `runtime_safe` | derived from current graph only |
| `graph_density` | graph | current active graph | `runtime_safe` | derived from current graph only |
| `connected_component_count` | graph | current active graph | `runtime_safe` | derived from current graph only |
| `lambda_2_algebraic_connectivity` | graph | current graph spectral summary | `runtime_safe` | derived from current graph only |
| `influence_entropy` | graph | current outgoing weights | `runtime_safe` | derived from current graph only |
| `dominant_agent_ratio` | graph | current outgoing weights | `runtime_safe` | derived from current graph only |
| `max_agent_weight` | graph | current node influences | `runtime_safe` | derived from current graph only |
| `disagreement_edge_count` | graph | thresholded current edge weights | `ambiguous` | currently derived from weight thresholds, not explicit observable message relations |
| `agreement_edge_count` | graph | thresholded current edge weights | `ambiguous` | currently derived from weight thresholds, not explicit observable message relations |
| `support_edge_count` | graph | `metadata.graph_summary.evidence_count` | `runtime_safe` | current graph summary metadata |
| `contradiction_edge_count` | graph | `graph_summary.disputed_claim_count` + current contradiction score | `runtime_safe` | current checkpoint metadata |
| `influence_weight_variance` | graph | current outgoing weights | `runtime_safe` | derived from current graph only |
| `weight_change_since_last_round` | graph | current vs previous outgoing weights | `runtime_safe` | derived from observed past and current graph states |
| `repeated_source_influence` | graph | current source outgoing / average outgoing | `runtime_safe` | derived from current graph and source agent metadata |
| `evidence_supported_agent_ratio` | graph | support score * productive share | `runtime_safe` | current observable scores plus productive-set heuristic |
| `topology_false_consensus_risk` | graph | `risk_summary.false_consensus_risk` or input fallback | `runtime_safe` | current risk summary |
| `topology_memory_write_risk` | graph | `risk_summary.memory_write_risk` or input fallback | `runtime_safe` | current risk summary |
| `topology_high_risk_agent_count` | graph | `risk_summary.high_risk_agent_count` or input fallback | `runtime_safe` | current risk summary |
| `episode_success_score` | flat feature | `metadata.episode_scores` | `outcome_derived` | post-hoc outcome summary |

### Key safety judgment

The current graph-native dataset is **not runtime-safe** because the graph object encodes oracle-derived harmful-agent identity at feature-construction time.

The main leakage path is:

`prepare_topology_step(...)` -> `infer_harmful_agents(...)` -> `target.reason_label`

## 3. Proposed Runtime-Safe Graph Schema

The new graph schema should use only information observable at controller decision time.

### Node features

Recommended node features:

- `agent_role_one_hot`
- `current_influence_weight`
- `previous_influence_weight`
- `observed_influence_delta`
- `current_outgoing_weight_sum`
- `current_incoming_weight_sum`
- `current_outgoing_share`
- `current_incoming_share`
- `message_count_current_round`
- `message_length_proxy`
- `confidence_score`
- `evidence_support_score_current`
- `contradiction_score_current`
- `agreement_count_current`
- `disagreement_count_current`
- `support_count_current`
- `contradiction_count_current`
- `source_reuse_count_current`
- `citation_reuse_count_current`
- `repeated_claim_count_current`
- `new_evidence_flag`
- `round_index`
- `turn_fraction`
- optional `message_embedding_placeholder`

### Edge features

Recommended edge features:

- `current_edge_weight`
- `previous_edge_weight`
- `observed_edge_delta`
- `relation_agreement`
- `relation_disagreement`
- `relation_support`
- `relation_contradiction`
- `relation_influence`
- `relation_citation_reuse`
- `relation_confidence`
- `source_overlap`
- `citation_reuse_indicator`
- `message_similarity_placeholder`
- `evidence_overlap_placeholder`
- `temporal_edge_persistence`

### Graph metadata

Recommended graph metadata:

- `graph_id`
- `trajectory_id`
- `episode_id`
- `dataset`
- `timestep`
- `round_index`
- `failure_mode`
- `global_topology_action_label`

Important note:

- `failure_mode` may be preserved as metadata for analysis or controlled ablations.
- It should not be used as a graph model input by default unless intentionally treated as experimental side-information.

### Explicitly exclude from runtime graph features

- `reason_label`
- `influence_update`
- `topology_action`
- `episode_success_score`
- final answer correctness
- final outcome summaries
- control utility
- any feature computed from future states

## 4. Can the Current Logs Support Delta Training?

### What exists now

The simulator already maintains mutable graph state:

- node influence weights `w_i(t)` via `agent_graph.nodes[agent]["influence"]`
- edge weights `a_ij(t)` via `agent_graph[source][target]["weight"]`

The topology controller update path is explicit:

- `apply_failure_mode_pressure(...)` modifies the graph before feature extraction when enabled
- `apply_topology_action(...)` modifies node and edge weights after the action is selected

This means the replay pipeline can, in principle, snapshot:

- pre-action node weights
- post-action node weights
- pre-action edge weights
- post-action edge weights

### What is directly available in current saved artifacts

From the saved aligned JSONL alone:

- current flat summaries are available
- full per-node pre/post weights are **not** saved explicitly
- full per-edge pre/post weights are **not** saved explicitly

From the replay code:

- pre/post node and edge states can be reconstructed during dataset rebuild
- but they are not currently emitted as first-class labels

### Feasibility judgment

#### Node-level labels

Feasible with a dataset rebuild: **yes**

Possible labels from observed node weight deltas:

- `amplify` if `Δw_i(t) > epsilon`
- `dampen` if `Δw_i(t) < -epsilon`
- `preserve` if `|Δw_i(t)| <= epsilon`
- `quarantine` if `w_i(t+1)` is near zero or its outgoing weights are effectively isolated

#### Edge-level labels

Feasible with a dataset rebuild: **yes**

Possible labels:

- `increase` if `Δa_ij(t) > epsilon`
- `decrease` if `Δa_ij(t) < -epsilon`
- `preserve` if `|Δa_ij(t)| <= epsilon`

#### Continuous delta regression

Feasible with a dataset rebuild: **yes, but only partially attractive**

Reason:

- the simulator applies mostly discrete or quantized updates such as `+0.2`, `-0.3`, `0.01`
- so continuous regression is technically possible, but much of the target structure is piecewise and action-coded rather than naturally smooth

### Expected class imbalance

Expected imbalance is high:

- graph-level `preserve` is common
- node-level `preserve` will likely dominate even more strongly
- edge-level `preserve` will dominate very strongly because many edges are unchanged at each step
- `quarantine` will remain a rare class

### Are deltas meaningful?

Yes, but with an important caveat:

- they are meaningful because the simulator explicitly shifts influence and edge weights
- they may be low-entropy if many steps leave most nodes or edges untouched
- edge-level delta training will likely require careful loss weighting or sampling

## 5. Recommended Next Dataset Format

Recommended canonical format:

- `data/runtime_safe_graphs_topology.jsonl`

Recommended optional cached tensor format:

- `data/runtime_safe_graphs_topology.pt`

Recommendation:

- use JSONL as the canonical inspectable artifact
- optionally compile a `.pt` cache for training speed

Each graph record should contain:

- `graph_id`
- `trajectory_id`
- `episode_id`
- `dataset`
- `timestep`
- `node_features`
- `node_feature_names`
- `edge_index`
- `edge_features`
- `edge_feature_names`
- `graph_level_action_label`
- optional `node_delta_labels`
- optional `edge_delta_labels`
- optional `continuous_node_deltas`
- optional `continuous_edge_deltas`

Suggested additional debugging fields:

- `pre_action_node_weights`
- `post_action_node_weights`
- `pre_action_edge_weights`
- `post_action_edge_weights`
- `feature_schema_version`
- `runtime_safe_build_version`

## 6. Recommended Next Model Architecture

### A. Runtime-safe graph-level GAT

Task:

- `G_t -> global topology action`

Inputs:

- runtime-safe node features
- runtime-safe edge features
- current graph structure

Outputs:

- `preserve`
- `amplify_productive`
- `dampen_harmful`
- `rebalance`
- `quarantine_outlier`

Loss:

- class-weighted cross entropy

Feasibility with current data:

- **yes**, after rebuilding the graph dataset with runtime-safe features

Simulator changes needed:

- no major simulator change
- dataset builder must stop using oracle-derived harmful-agent tags

### B. Node-control GAT

Task:

- `G_t -> per-node actions`

Outputs:

- `preserve`
- `amplify`
- `dampen`
- `quarantine`

Loss:

- node-level class-weighted cross entropy

Feasibility with current data:

- **yes**, if pre/post node influences are emitted during replay

Simulator changes needed:

- dataset builder must save node-level pre/post weights or node deltas

### C. Edge-control GAT

Task:

- `G_t -> per-edge actions`

Outputs:

- `decrease`
- `preserve`
- `increase`

Loss:

- edge-level class-weighted cross entropy

Feasibility with current data:

- **yes**, if pre/post edge weights are emitted during replay

Simulator changes needed:

- dataset builder must save edge-level pre/post weights or edge deltas

### D. Delta regression model

Task:

- `G_t -> continuous node / edge deltas`

Outputs:

- `Δw_i(t)`
- `Δa_ij(t)`

Loss:

- masked MSE / Huber

Feasibility with current data:

- **technically yes**

Practical judgment:

- lower priority than discrete node/edge control because current simulator deltas are hand-coded and quantized

Simulator changes needed:

- dataset builder must emit continuous pre/post values explicitly

## 7. Recommended Next Implementation Step

Recommended next step:

1. build a new runtime-safe graph dataset builder that never calls `infer_harmful_agents(...)` for feature construction
2. keep graph-level topology-action supervision first
3. emit pre/post node and edge weights during replay so node-level and edge-level delta labels become available
4. only then revisit graph-native closed-loop models

### Minimum viable runtime-safe graph dataset

The safest immediate path is:

- graph-level topology action target only
- runtime-safe node/edge features only
- no harmful-agent identity features unless redefined from observable heuristics

### What should be changed first

Replace the current graph-native build dependency:

- current: `prepare_topology_step(...)` for both features and labels
- next: separate feature construction from label construction

Recommended split:

- `build_runtime_safe_graph_state(...)`
- `build_graph_supervision_labels(...)`

That separation would let:

- features depend only on observable current graph and checkpoint metadata
- labels depend on oracle actions or replay deltas

## Bottom Line

Current status:

- the existing graph-native dataset is suitable for offline probing only
- it is not honest for runtime graph-native control because it encodes oracle-derived harmful-agent information

Most important blocker:

- `infer_harmful_agents(...)` uses `target.reason_label`

Most important positive finding:

- the simulator state already contains enough mutable graph structure to support a runtime-safe rebuild
- node-level and edge-level delta supervision are both feasible if pre/post graph snapshots are emitted during replay

Recommended next implementation step:

- build `runtime_safe_graphs_topology.*` from observable graph state only, and emit graph-level plus optional node/edge delta labels in the same pass
