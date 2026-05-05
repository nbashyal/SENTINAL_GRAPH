# SENTINEL-GRAPH V5.2 Graph Feature Audit

## Purpose

V5.2 audits the feature schema used by the aligned V5.1 topology controller to answer a narrow paper question:

**Is the controller actually benefiting from graph/topology information, or is it mostly succeeding via non-graph shortcuts?**

The audited feature path is the aligned V5.1 path used by:

- `data/training_rows_real_v5_1_topology_aligned.jsonl`
- [scripts/train_v5_topology_mlp.py](../scripts/train_v5_topology_mlp.py)
- [sentinel_graph/v5_topology.py](../sentinel_graph/v5_topology.py)
- [sentinel_graph/v5_topology_closed_loop.py](../sentinel_graph/v5_topology_closed_loop.py)

## Feature Inventory

The aligned V5.1 topology rows contain `55` numeric input features.

Grouped counts:

- `influence_weight_features`: `11`
- `graph_connectivity_features`: `4`
- `edge_relation_features`: `6`
- `failure_pressure_or_risk_features`: `17`
- `non_graph_baseline_features`: `17`
- `uncategorized`: `0`

## Group Definitions

### Influence Weight Features

These describe how influence mass is distributed across agents.

Included:

- `critic_agent_weight_share`
- `dominant_agent_ratio`
- `evidence_supported_agent_ratio`
- `harmful_agent_weight_share`
- `influence_entropy`
- `influence_weight_variance`
- `max_agent_weight`
- `max_outgoing_influence`
- `productive_agent_weight_share`
- `repeated_source_influence`
- `weight_change_since_last_round`

Interpretation:

- these are the most direct “who is dominating and where is influence going?” features
- they are topology-adjacent, but they are still summary statistics rather than raw graph structure

### Graph Connectivity Features

These describe coarse global topology health.

Included:

- `connected_component_count`
- `graph_density`
- `lambda_2_algebraic_connectivity`
- `trusted_core_lambda2`

Interpretation:

- this group is small
- it captures global cohesion/fragmentation signals
- it is the closest group to spectral topology diagnostics

### Edge Relation Features

These describe local relational structure rather than only global graph statistics.

Included:

- `agreement_edge_count`
- `agreement_score`
- `contradiction_edge_count`
- `contradiction_score`
- `disagreement_edge_count`
- `support_edge_count`

Interpretation:

- this group is the cleanest representation of whether the graph is carrying supportive or adversarial local interactions
- it is more “graph-relational” than the inherited simulator summary fields

### Failure Pressure Or Risk Features

These are risk and pressure summaries, including loop pressure and oracle-adjacent risk cues.

Included:

- `disputed`
- `disputed_claim_count`
- `dominant_agent_risk`
- `failure_mode_code`
- `false_consensus_risk`
- `high_risk_agent_count`
- `loop_count`
- `max_agent_risk`
- `max_claim_risk`
- `mean_agent_risk`
- `mean_claim_risk`
- `memory_write_risk`
- `no_new_evidence_rounds`
- `repeated_loop_count`
- `topology_false_consensus_risk`
- `topology_high_risk_agent_count`
- `topology_memory_write_risk`

Interpretation:

- these are not pure graph features
- they encode strong task pressure and simulator risk context
- this group is a plausible source of non-graph shortcut behavior

### Non-Graph Baseline Features

These are inherited simulator and task-state features that do not directly require graph-topology reasoning.

Included:

- `average_evidence_novelty`
- `average_support_score`
- `claim_count`
- `claim_strength`
- `confidence`
- `episode_success_score`
- `event_type_code`
- `evidence_count`
- `max_turns`
- `memory_write_requested`
- `novelty_score`
- `pending_memory_writes`
- `source_agent_code`
- `support_strength`
- `token_cost_proxy`
- `turn`
- `unverified_claim_count`

Interpretation:

- this group is the main “non-graph baseline” used in the V5.2 ablation
- it is not trivial or weak; it still carries substantial task-state information

## Honesty Notes

### The V5.1 feature set is not graph-pure

That is intentional and important to state clearly.

The aligned V5.1 controller consumes:

- direct topology summaries
- local relation counts
- pressure and risk summaries
- inherited non-graph task-state features

So V5.2 is a real ablation of a mixed feature set, not of a graph-only model.

### Connectivity features are relatively weak as a group

There are only four connectivity/spectral features:

- `graph_density`
- `connected_component_count`
- `lambda_2_algebraic_connectivity`
- `trusted_core_lambda2`

That means the “connectivity” ablation is informative, but it is not a comprehensive graph-structure encoding.

### No dataset indicator is present as an explicit feature

The non-graph baseline does **not** include a dedicated dataset one-hot feature.

However, it still includes strong task-state and failure-pressure features, so it can still support shortcut-like behavior.

## Bottom Line

V5.2 is testing a meaningful question because the V5.1 aligned controller uses a genuinely mixed feature set:

- some features are clearly topological
- some are clearly non-graph
- some are hybrid pressure summaries

That is why the V5.2 ablation can say something useful about the topology-control thesis instead of only reproducing the same signal under a different name.
