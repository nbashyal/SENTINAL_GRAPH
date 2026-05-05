# SENTINEL-GRAPH Runtime-Safe Graph Dataset

## Purpose

This dataset is the new canonical graph-native topology dataset for SENTINEL-GRAPH.

It replaces the old graph-native probe dataset as the preferred future training source for graph-native models because it separates:

- observable decision-time graph inputs
- supervision labels

The old graph-native probe dataset was useful for offline experiments, but it was not runtime-safe because its graph construction path depended on `infer_harmful_agents(...)`, which used `target.reason_label`.

## Why the old graph-native dataset was not runtime-safe

The older graph-native builder replayed trajectories through:

- `prepare_topology_step(...)`
- `infer_harmful_agents(...)`

That path used oracle-side target information:

- `target.reason_label`

As a result, several graph-native features were contaminated, including:

- `is_harmful`
- `source_is_harmful`
- `target_is_harmful`
- `harmful_agent_weight_share`

Those features are not valid runtime inputs for closed-loop controller inference.

## What the new dataset does

The new runtime-safe builder constructs graph records using only observable decision-time inputs.

The dataset is written to:

- `data/runtime_safe_graphs_topology.jsonl`
- `data/runtime_safe_graphs_topology_schema.json`

Audit outputs are written to:

- `results/runtime_safe_graph_dataset_audit/`

## Input / label separation

### Runtime-safe input graph fields

Each graph record includes:

- `graph_id`
- `trajectory_id`
- `episode_id`
- `dataset`
- `failure_mode` as metadata only
- `timestep`
- `node_ids`
- `node_features`
- `node_feature_names`
- `edge_index`
- `edge_features`
- `edge_feature_names`

These input features are built only from observable or replay-safe state such as:

- agent role
- current influence weights
- previous observed weights
- observed deltas from previous round
- support / contradiction / agreement-style checkpoint signals
- evidence count and novelty
- repeated-loop and no-new-evidence indicators
- source reuse and citation reuse heuristics
- edge status and persistence

### Supervision labels

Supervision is kept in separate fields:

- `graph_level_topology_action_label`
- `labels.current_node_weights`
- `labels.next_node_weights`
- `labels.node_weight_deltas`
- `labels.node_delta_labels`
- `labels.current_edge_weights`
- `labels.next_edge_weights`
- `labels.edge_weight_deltas`
- `labels.edge_delta_labels`

These are not part of the input feature vectors.

## Forbidden input sources

The runtime-safe builder explicitly excludes target-side and outcome-side signals from graph inputs.

Forbidden input sources include:

- `target.reason_label`
- `target.influence_update`
- `target.topology_action`
- oracle harmful labels
- final answer correctness
- `episode_success_score`
- control utility
- future timestep state
- any outcome-derived field

## Node and edge delta labels

This dataset also supports future `ΔA_t` training.

### Node-level labels

For each node:

- `amplify` if `Δw_i > epsilon`
- `dampen` if `Δw_i < -epsilon`
- `preserve` if `|Δw_i| <= epsilon`
- `quarantine` if the next node weight is near zero or its post-action outgoing influence is nearly eliminated

### Edge-level labels

For each edge:

- `increase` if `Δa_ij > epsilon`
- `decrease` if `Δa_ij < -epsilon`
- `preserve` otherwise

Current thresholds:

- `node_delta_epsilon = 0.05`
- `edge_delta_epsilon = 0.05`
- `quarantine_node_weight_threshold = 0.06`
- `quarantine_edge_weight_threshold = 0.02`

## What model families this enables

This dataset is intended to support several future graph-native model families:

### 1. Runtime-safe graph-level GAT

Task:

- `G_t -> global topology action`

### 2. Node-control GAT

Task:

- `G_t -> node actions`
- outputs like `preserve / amplify / dampen / quarantine`

### 3. Edge-control GAT

Task:

- `G_t -> edge actions`
- outputs like `increase / preserve / decrease`

### 4. `ΔA_t` regression model

Task:

- `G_t -> continuous node / edge deltas`

## Important note

This dataset is only a runtime-safe graph representation and labeling artifact.

It does not change:

- the validated engineered-feature MLP path
- existing closed-loop defaults
- prior graph-native probe results

Those remain preserved separately.
