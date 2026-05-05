# SENTINEL-GRAPH V5.4 Graph-Native Audit

This document audits whether the aligned topology rows can be reconstructed as graph objects for an isolated graph-native probe.

- `torch_geometric_available`: `False`
- `usable_graph_states`: `11100`
- `average_nodes_per_graph`: `5`
- `average_edges_per_graph`: `20`

## Node Feature Names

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

## Edge Feature Names

- `edge_weight`
- `source_is_productive`
- `source_is_harmful`
- `target_is_productive`
- `target_is_harmful`
- `status_active`
- `status_failure_pressure`

## Missing Graph Fields


## Probe Limitations

- Only the agent influence graph is reconstructed in this probe.
- Claim-memory graph nodes are not included in the graph-native classifier.
- Edge types are currently limited to communication edges with simple status indicators.
- Global outcome fields are intentionally excluded from graph features.
