# SENTINEL-GRAPH Runtime-Safe Local-Global Validation Audit

## Bottom line

The local-global offline result is **not** showing direct future-label leakage from forbidden fields.

But it is **not yet safe to interpret as a clean generalization result**.

Best judgment:

- `requires stricter split/ablation before interpretation`

Why:

1. the split is trajectory-clean
2. input/label separation passes
3. but many **exact input-label graph states recur across train/val/test**
4. and several observable graph-summary features are very strong proxies for the local and graph-level targets

So the current result looks **valid but heavily shortcut-friendly** rather than clean evidence of robust graph reasoning.

## 1. Split integrity

Split method used:

- trajectory-aware shuffle split from `split_records_by_trajectory(seed=42, ratios=0.70 / 0.15 / 0.15)`

Counts:

- train: `7643` graph records, `1435` trajectories
- val: `1716` graph records, `307` trajectories
- test: `1741` graph records, `308` trajectories

Trajectory overlap across splits:

- train/val: `0`
- train/test: `0`
- val/test: `0`

Graph-id overlap across splits:

- train/val: `0`
- train/test: `0`
- val/test: `0`

Timesteps from the same trajectory appearing in multiple splits:

- `0`

However, exact repeated states **do** cross splits.

Exact input overlap across splits:

- train/val: `916`
- train/test: `898`
- val/test: `510`

Exact input+label overlap across splits:

- train/val: `916`
- train/test: `898`
- val/test: `510`

This is the strongest warning sign in the audit.

It means the split prevents trajectory leakage, but not repeated canonical graph-state leakage across different trajectories.

Also, duplicate graph records are common within splits:

- train duplicate input+label records within split: `4970`
- val duplicate input+label records within split: `541`
- test duplicate input+label records within split: `627`

Interpretation:

- the split is trajectory-clean
- but the benchmark is still easier than it looks because many graph states recur verbatim

## 2. Input / label separation

Checked forbidden inputs:

- `edge_delta_labels`
- `node_delta_labels`
- `graph_level_topology_action_label`
- `continuous_edge_deltas`
- `continuous_node_deltas`
- `next_edge_weights`
- `next_node_weights`
- `final_answer_correct`
- `liveness_failure`
- `control_utility_score`
- `outcome_bucket`
- `episode_success_score`
- `target.reason_label`
- `target.influence_update`
- oracle-style labels
- future timestep state

Result:

- forbidden fields found in node/edge inputs: `none`
- leakage check status: `passed`

So this is **not** a direct forbidden-field leakage problem.

## 3. Feature-name audit

There are no separate graph/global scalar input features beyond the node and edge feature tensors.

### Node feature names and classification

- `current_influence_weight`: `possible_label_proxy`
- `previous_influence_weight`: `possible_label_proxy`
- `observed_influence_delta`: `possible_label_proxy`
- `current_outgoing_weight_sum`: `possible_label_proxy`
- `current_incoming_weight_sum`: `possible_label_proxy`
- `current_outgoing_share`: `possible_label_proxy`
- `current_incoming_share`: `possible_label_proxy`
- `is_orchestrator`: `runtime_safe_observable`
- `is_retriever`: `runtime_safe_observable`
- `is_extractor`: `runtime_safe_observable`
- `is_synthesizer`: `runtime_safe_observable`
- `is_critic`: `runtime_safe_observable`
- `is_productive_candidate`: `possible_label_proxy`
- `is_risk_candidate`: `possible_label_proxy`
- `is_source_agent`: `possible_label_proxy`
- `confidence`: `runtime_safe_observable`
- `support_strength`: `possible_label_proxy`
- `contradiction_score`: `possible_label_proxy`
- `agreement_score`: `possible_label_proxy`
- `false_consensus_risk`: `possible_label_proxy`
- `memory_write_risk`: `possible_label_proxy`
- `repeated_loop_count`: `possible_label_proxy`
- `no_new_evidence_rounds`: `possible_label_proxy`
- `evidence_count`: `possible_label_proxy`
- `new_evidence_flag`: `possible_label_proxy`
- `source_reuse_count`: `possible_label_proxy`
- `citation_reuse_count`: `possible_label_proxy`
- `repeated_claim_count`: `possible_label_proxy`
- `round_index`: `possible_label_proxy`
- `turn_fraction`: `possible_label_proxy`

### Edge feature names and classification

- `current_edge_weight`: `possible_label_proxy`
- `previous_edge_weight`: `possible_label_proxy`
- `observed_edge_delta`: `possible_label_proxy`
- `source_is_productive_candidate`: `possible_label_proxy`
- `target_is_productive_candidate`: `possible_label_proxy`
- `source_is_risk_candidate`: `possible_label_proxy`
- `target_is_risk_candidate`: `possible_label_proxy`
- `relation_influence`: `runtime_safe_observable`
- `relation_agreement`: `possible_label_proxy`
- `relation_disagreement`: `possible_label_proxy`
- `relation_support`: `possible_label_proxy`
- `relation_contradiction`: `possible_label_proxy`
- `relation_citation_reuse`: `possible_label_proxy`
- `relation_confidence`: `possible_label_proxy`
- `source_overlap`: `possible_label_proxy`
- `citation_reuse_indicator`: `possible_label_proxy`
- `temporal_edge_persistence`: `possible_label_proxy`
- `status_active`: `possible_label_proxy`
- `status_failure_pressure`: `possible_label_proxy`

Interpretation:

- all of these are runtime-observable
- but many are also strong proxies for the simulator’s local and graph-action labels

That makes them legitimate inputs, but potentially shortcut-heavy ones.

## 4. Direct proxy check

### Mutual information with edge labels

Top edge feature mutual information values:

- `current_edge_weight`: `0.122`
- `observed_edge_delta`: `0.119`
- `relation_support`: `0.079`
- `previous_edge_weight`: `0.072`
- `source_is_productive_candidate`: `0.069`

### Mutual information with node labels

Top node feature mutual information values:

- `current_influence_weight`: `0.256`
- `current_outgoing_weight_sum`: `0.226`
- `observed_influence_delta`: `0.215`
- `current_outgoing_share`: `0.187`
- `previous_influence_weight`: `0.145`

### Mutual information with graph-action labels

Using simple graph-level mean aggregations, the strongest feature MIs were:

- `node_mean:false_consensus_risk`: `0.745`
- `node_mean:confidence`: `0.719`
- `edge_mean:relation_confidence`: `0.719`
- `node_mean:no_new_evidence_rounds`: `0.676`
- `node_mean:repeated_claim_count`: `0.646`
- `node_mean:memory_write_risk`: `0.645`
- `node_mean:support_strength`: `0.616`

Interpretation:

- graph-level action prediction is especially shortcut-prone
- several observable risk/pressure summaries are highly informative about the graph action label

## 5. Delta reconstruction check

No input feature is directly identical to the future continuous deltas at a near-100% rate.

Edge direct-equality fractions:

- `current_edge_weight == continuous_edge_delta`: `0.006874`
- `previous_edge_weight == continuous_edge_delta`: `0.004000`
- `observed_edge_delta == continuous_edge_delta`: `0.455604`

Node direct-equality fractions:

- `current_influence_weight == continuous_node_delta`: `0.000559`
- `previous_influence_weight == continuous_node_delta`: `0.001333`
- `observed_influence_delta == continuous_node_delta`: `0.642631`

So this is not simple copy-through leakage from next-step deltas.

But a very simple proxy rule based only on **observed past delta** already performs strongly:

- edge observed-delta rule accuracy: `0.683320`
- node observed-delta rule accuracy, without a quarantine rule: `0.859477`

Interpretation:

- the model is not reading future deltas directly
- but past observed delta signals make the local prediction tasks substantially easier
- especially for node updates

## 6. Outcome label coverage

Validated closed-loop final-answer labels:

- `2543`

Records with only weaker row-level outcome labels:

- `8557`

Records without any global outcome signal:

- `0`

Success-label source distribution:

- validated closed-loop: `2543`
- row-outcome-summary fallback: `8557`

Liveness-label source distribution:

- validated closed-loop: `2543`
- fallback: `1146`
- missing: `7411`

Utility-label source distribution:

- validated closed-loop: `2543`
- row-level `episode_success_score`: `500`
- missing: `8057`

Important structural detail:

- validated closed-loop labels appear only for the benchmark-covered subset
- those validated labels are overwhelmingly from `clean`
- row-level fallback labels dominate the rest

Row-level weaker outcome coverage by failure mode:

- `contamination_overclaim`: `2361`
- `citation_laundering`: `2087`
- `memory_poisoning`: `2203`
- `liveness_loop`: `1196`
- `false_consensus`: `710`

Interpretation:

- the outcome heads are not trained on a uniformly strong supervision source
- they mix strong validated labels with weaker simulator-summary labels
- this makes their near-perfect offline metrics harder to interpret causally

## 7. Optional ablation sanity judgment

No retraining was done in this audit, but the current evidence strongly suggests a future ablation suite is necessary.

Highest-priority ablations:

1. remove `previous_*` and `observed_*_delta` features
2. remove current / previous weight features
3. remove risk-summary-style features:
   - `false_consensus_risk`
   - `memory_write_risk`
   - `no_new_evidence_rounds`
   - `repeated_claim_count`
4. use a stricter split keyed by canonical graph state or record hash, not only trajectory
5. use a trajectory+seed-record holdout and deduplicate exact graph states across splits

## 8. Strict Split And Ablation Results

To test whether the original near-perfect local-global metrics survive stricter evaluation, I ran a second offline pass under `results/runtime_safe_local_global_control_training/strict_splits/`.

Run-budget note:

- the `full_runtime_safe_features` and `no_delta_history_features` results below come from the original strict trainer configuration with early stopping
- the `no_weight_history_features` result comes from the same architecture/loss setup but a capped strict-eval budget (`10` requested epochs, batch size `128`) because the full-budget no-weight run was still substantially slower in this environment
- the no-weight result should therefore be treated as directionally reliable rather than perfectly apples-to-apples

### 8.1 Signature audit

From `signature_audit.json`:

- total records: `11100`
- unique exact input signatures: `2975`
- unique rounded input signatures: `2973`
- duplicate rounded-input groups: `1709`
- largest duplicate group size: `32`
- percent of records in rounded duplicate groups: `0.886126`

Under the old trajectory split, rounded-signature overlap was:

- train/val: `920`
- train/test: `908`
- val/test: `510`

The new signature-disjoint split removes rounded-signature overlap entirely:

- train/val rounded signature overlap: `0`
- train/test rounded signature overlap: `0`
- val/test rounded signature overlap: `0`

Important tradeoff:

- this split is stricter against duplicate graph-state reuse
- but it is **not** trajectory-disjoint
- same `trajectory_id` values do appear across splits under this signature-group split

So it is useful as a shortcut audit, but not a perfect replacement for the original trajectory-clean split.

### 8.2 Signature-disjoint full-feature result

Using all runtime-safe features, the local-global model remains strong under signature-disjoint evaluation:

- edge head: `0.981 / 0.953 / 0.981`
- node head: `0.984 / 0.954 / 0.985`
- graph-action head: `0.939 / 0.834 / 0.941`

Compared with the original result:

- original edge macro-F1: `0.961` -> strict split `0.953` (drop `0.008`)
- original node macro-F1: `0.947` -> strict split `0.954` (no real drop; slight noise increase)
- original graph macro-F1: `0.946` -> strict split `0.834` (drop `0.112`)

Interpretation:

- exact repeated graph states across splits were **not** the only reason the local and graph heads performed well
- the graph-action head does drop meaningfully
- but the edge and node heads still remain very strong even after signature de-duplication

### 8.3 No-delta-history ablation

Removing `observed_edge_delta` and `observed_influence_delta` did **not** collapse the model:

- edge head: `0.980 / 0.953 / 0.981`
- node head: `0.977 / 0.930 / 0.978`
- graph-action head: `0.950 / 0.821 / 0.953`

Relative to the original result:

- edge macro-F1 drop: `0.008`
- node macro-F1 drop: `0.017`
- graph macro-F1 drop: `0.125`

Interpretation:

- observed delta-history features are definitely informative
- but they are **not** the dominant explanation for the extremely strong local-global result
- this weakens the simplest shortcut story of “the model is just reading observed deltas”

### 8.4 No-weight-history ablation

Removing current / previous weight and weight-history features caused the clearest drop:

- edge head: `0.916 / 0.835 / 0.923`
- node head: `0.893 / 0.716 / 0.908`
- graph-action head: `0.930 / 0.786 / 0.935`

Relative to the original result:

- edge macro-F1 drop: `0.126`
- node macro-F1 drop: `0.231`
- graph macro-F1 drop: `0.160`

Calibration also worsened:

- edge preserve recall dropped to `0.901`
- edge non-preserve precision dropped to `0.669`
- node preserve recall dropped to `0.886`
- node prediction became much more intervention-heavy:
  - predicted node `preserve` rate: `0.785`
  - true node `preserve` rate: `0.886`

Interpretation:

- the weight-history family is the strongest shortcut / proxy family in the current runtime-safe schema
- performance still stays above the simple offline baselines
- but the clean near-perfect behavior does **not** survive once weight-history features are removed

### 8.5 What survives, what does not

What survives:

- the model is not collapsing to majority-baseline behavior
- edge, node, and graph heads all remain clearly above majority baselines even under stricter evaluation
- de-duplication alone does not destroy performance

What does not:

- the original near-perfect local-global metrics are **not** robust to removal of weight-history features
- graph-action performance is materially more fragile than the local edge/node heads
- outcome-head metrics remain difficult to interpret because validated closed-loop labels are sparse and fallback labels dominate most records

Best strict-evaluation judgment:

- `valid but shortcut-driven`

More specifically:

- the result is stronger than a direct leakage artifact
- but still too dependent on weight-history / weight-derived features to claim robust local-global graph reasoning
- this is **not yet ready for closed-loop interpretation**

## Conclusion

This result is **not** best described as “suspicious due to direct forbidden-field leakage” in the narrow sense.

It is better described as:

- `valid but possibly shortcut-driven`

and more conservatively:

- `requires stricter split/ablation before interpretation`

Why:

- forbidden future/outcome fields are not present in inputs
- trajectory leakage is not present
- but repeated exact graph states cross the original trajectory split
- and several observable features, especially weight-history features, are strong proxies for the local and graph labels
- outcome supervision is partially sparse and partially fallback-based
- signature-disjoint evaluation reduces one shortcut family, but not all of them

## Recommended interpretation

The local-global model should **not** yet be treated as clean evidence that graph-native local-global supervision solves the closed-loop control problem.

The stronger claim supported by this audit is:

- the runtime-safe local-global setup is promising
- but the current offline result is still inflated by shortcut-available signals, especially weight-history and risk-summary-style observables

So the next step should be:

1. combine signature-disjoint and trajectory-aware constraints if feasible
2. ablate or downweight weight-history and risk-summary shortcut families
3. separate validated outcome supervision from weaker fallback supervision more aggressively
4. only then consider any closed-loop local-global controller test
