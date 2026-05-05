# SENTINEL-GRAPH Local-Global Control Dataset

## Purpose

This dataset is a runtime-safe graph-control dataset designed for the next graph-native phase of SENTINEL-GRAPH.

It is meant to support both:

1. local influence-control supervision
   - node updates
   - edge updates
2. global system-level supervision
   - graph-level topology actions
   - final answer outcome labels where available
   - liveness and utility labels where available

It does **not** modify the validated engineered-feature MLP path and does **not** run any new controller.

## Why this dataset was needed

The earlier runtime-safe `ΔA_t` work showed:

- local edge `ΔA_t` prediction is feasible offline
- calibrated edge-only weighted CE can recover preserve vs non-preserve behavior reasonably well offline
- but conservative closed-loop edge control did not improve task outcomes

That suggests a key gap:

- edge updates are local
- final task success is global

So future graph-native models likely need both:

- local supervision for what to change
- global supervision for whether those changes actually help the system

## Files

Created:

- `data/runtime_safe_graphs_local_global_control.jsonl`
- `data/runtime_safe_graphs_local_global_control_schema.json`
- `results/runtime_safe_local_global_control_dataset_audit/`

Implemented code:

- [sentinel_graph/runtime_safe_local_global_dataset.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_local_global_dataset.py)
- [scripts/build_runtime_safe_local_global_control_dataset.py](/Users/nirmalbashyal/SENTINEL-GRAPH/scripts/build_runtime_safe_local_global_control_dataset.py)
- [tests/test_runtime_safe_local_global_dataset.py](/Users/nirmalbashyal/SENTINEL-GRAPH/tests/test_runtime_safe_local_global_dataset.py)

## Runtime-safe input schema

Each graph record contains observable decision-time inputs only:

- `graph_id`
- `trajectory_id`
- `episode_id`
- `dataset`
- `failure_mode`
- `timestep`
- `node_ids`
- `node_features`
- `node_feature_names`
- `edge_index`
- `edge_features`
- `edge_feature_names`
- `current_node_weights`
- `current_edge_weights`

### Node features

Count: `30`

Examples:

- current and previous influence weights
- observed influence deltas
- incoming/outgoing weight shares
- agent role indicators
- productive/risk candidate indicators
- confidence
- support / contradiction / agreement scores
- false-consensus and memory-write risk scores
- repeated-loop and evidence signals
- source / citation reuse
- timestep features

### Edge features

Count: `19`

Examples:

- current and previous edge weights
- observed edge deltas
- productive/risk candidate endpoint indicators
- relation signals:
  - influence
  - agreement
  - disagreement
  - support
  - contradiction
  - citation reuse
- relation confidence
- source overlap
- temporal persistence
- failure-pressure status

## Local supervision labels

Stored separately from inputs:

- `graph_level_topology_action_label`
- `local_labels.node_delta_labels`
- `local_labels.edge_delta_labels`
- `local_labels.continuous_node_deltas`
- `local_labels.continuous_edge_deltas`
- `local_labels.delta_thresholds`

This preserves compatibility with:

- graph-level topology prediction
- node-level influence update prediction
- edge-level `ΔA_t` prediction
- future continuous delta regression

## Global supervision labels

Stored separately from inputs under `global_labels`.

Included when available:

- `final_answer_correct`
- `liveness_failure`
- `control_utility_score`
- `final_answer_label`
- `gold_label`
- `outcome_bucket`
- `graph_health_after_update`
- `harmful_weight_reduced`
- `productive_weight_increased`

Also included from aligned row metadata for broader coverage:

- `row_outcome_summary`
- `row_episode_success_score`
- `row_consensus_safety_score`
- `row_containment_score`
- `row_contamination_risk_final`
- `row_liveness_score`
- `row_memory_safety_score`
- `row_verification_coverage_score`

These are supervision metadata only. They are **not** copied into node or edge features.

## Leakage audit

The runtime-safe leakage audit passed.

Saved:

- `results/runtime_safe_local_global_control_dataset_audit/leakage_audit.json`

Result:

- forbidden input fields in node/edge features: `none`
- local labels stored separately: `yes`
- global outcome labels stored separately: `yes`
- next weights included as inputs: `no`
- future timestep state included as inputs: `no`

Blocked input categories include:

- `reason_label`
- `influence_update`
- `topology_action`
- `final_answer`
- `control_utility`
- `outcome`
- `episode_success`
- `oracle_*`

## Join audit

Two supervision sources were joined:

1. aligned runtime-safe topology rows
2. validated closed-loop benchmark traces from:
   - `v5_1_learned_mlp_topology_controller`

Saved:

- `results/runtime_safe_local_global_control_dataset_audit/join_audit.json`

### Row-outcome join

- graph records loaded: `11100`
- aligned rows loaded: `11100`
- successful row joins: `11100`
- unmatched graph records to rows: `0`
- duplicate row-outcome keys: `0`

This means all graph records received oracle-style episode outcome metadata from the aligned row source.

### Closed-loop outcome join

- closed-loop records loaded: `1800`
- successful closed-loop joins: `2543`
- unmatched graph records to closed-loop: `8557`
- duplicate closed-loop keys: `0`

Interpretation:

- closed-loop outcome coverage is partial, not full
- this is expected because the validated benchmark only covers a benchmark subset of trajectories
- the local-global dataset therefore mixes:
  - full local supervision
  - full row-level oracle-style outcome metadata
  - partial validated closed-loop outcome labels

That is acceptable for future modeling as long as those label sources are treated explicitly and not conflated.

## Label distributions

Saved:

- `results/runtime_safe_local_global_control_dataset_audit/label_distributions.json`

### Graph-level topology actions

- `preserve`: `4101`
- `rebalance`: `3700`
- `dampen_harmful`: `1719`
- `amplify_productive`: `1449`
- `quarantine_outlier`: `131`

### Edge delta labels

- `preserve`: `185820`
- `decrease`: `22416`
- `increase`: `13764`

Edge non-preserve fraction:

- `0.162973`

### Node delta labels

- `preserve`: `49229`
- `dampen`: `3062`
- `amplify`: `2287`
- `quarantine`: `922`

Node non-preserve fraction:

- `0.112991`

### Global outcome labels

Validated closed-loop labels are partial:

- `final_answer_correct = 1`: `2414`
- `final_answer_correct = 0`: `129`
- `final_answer_correct = None`: `8557`

- `liveness_failure = 0`: `2543`
- `liveness_failure = None`: `8557`

Outcome bucket distribution:

- `success`: `2414`
- `failure`: `129`
- `liveness_failure`: `1146`
- `unknown`: `7411`

The large `unknown` bucket reflects the fact that many records only have row-level outcome metadata and not validated benchmark outcome labels.

## Relationship summaries

The audit also computes:

- relationship between non-preserve edge labels and successful outcomes
- relationship between non-preserve node labels and successful outcomes
- relationship between graph-level actions and successful outcomes

These are saved in:

- `results/runtime_safe_local_global_control_dataset_audit/audit_summary.json`

This makes it possible to test future weighting or auxiliary-task strategies without leaking those outcomes into inputs.

## Why global supervision is needed

The earlier edge-only `ΔA_t` result showed a classic local-to-global gap:

- local update prediction can look good offline
- but a locally plausible edge update does not guarantee better global graph health or final task success

This dataset is meant to close that gap by allowing future models to learn:

- which local changes are plausible
- which local changes correlate with better global outcomes

## Recommended next model

The most natural next architecture is a multi-head runtime-safe graph model:

### Shared encoder

- edge-aware GAT encoder
- runtime-safe node and edge inputs only

### Local heads

- edge update head:
  - `decrease / preserve / increase`
- node update head:
  - `dampen / preserve / amplify / quarantine`

### Graph-level control head

- graph-level topology action head:
  - `preserve`
  - `amplify_productive`
  - `dampen_harmful`
  - `rebalance`
  - `quarantine_outlier`

### Global outcome head

- final answer success head
- liveness failure head
- optional utility regression head

### Why this design

- edge/node heads learn local influence-control structure
- graph-level topology head preserves comparability with the validated topology-action path
- global outcome head makes the representation sensitive to system-level consequences

In principle, a future closed-loop controller could:

- predict local edge/node updates
- estimate whether those updates are globally beneficial
- gate or rescale local interventions using global risk/utility predictions

## Bottom line

This dataset does not claim a new model result.

What it provides is:

- a runtime-safe local-global graph dataset
- clean separation between inputs and supervision
- full local update supervision
- full row-level oracle-style outcome metadata
- partial validated closed-loop outcome supervision

That makes it a suitable next step for future graph-native modeling, especially if the next experiment needs to learn both:

- how to change the graph locally
- when those local changes are likely to help globally
