# SENTINEL-GRAPH V5.4 Hybrid GAT Diagnostic

This note inspects the isolated offline-only hybrid edge-aware GAT plus engineered-features probe. It does not change the validated topology MLP path.

## 1. Implemented Architecture

The implemented model is [HybridGATGraphClassifier](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_4_hybrid_gat.py).

Graph branch:

- Hidden dimension: `64`
- Attention heads: `4`
- Number of GAT layers: `2`
- Edge features affect:
  - attention score: `yes`
  - message value directly: `no`
    - message values come from `W_v h_src`
    - edge features are only injected through the attention logits via `W_e e_ij`
- Residual connections: `yes`
- LayerNorm: `yes`
- ReLU: `yes`
- Dropout: `yes`

Edge-aware attention layer details:

- For each edge `src -> dst`, the layer computes:
  - projected target query `W_q h_dst`
  - projected source key `W_k h_src`
  - projected edge feature `W_e e_ij`
- Attention score is a learned linear form over the concatenated tuple, followed by `LeakyReLU`.
- Incoming-edge softmax is implemented manually per destination node in pure PyTorch.

Pooling:

- Extreme-aware pooling is implemented exactly as requested:
  - mean pooled node embedding
  - max pooled node embedding
  - node embedding with highest harmful score
  - node embedding with highest productive score
  - node embedding with highest outlier score
  - max harmful score
  - max productive score
  - max outlier score

Engineered-feature branch:

- Input dimension: `54`
- Branch shape:
  - `Linear(54 -> 64)`
  - `ReLU`
  - `Dropout(0.1)`
  - `Linear(64 -> 64)`
  - `ReLU`

Fusion:

- Fusion type in the reported run: `gated`
- Gates:
  - `graph_gate = sigmoid(Linear(graph_embedding || engineered_embedding -> 1))`
  - `engineered_gate = sigmoid(Linear(graph_embedding || engineered_embedding -> 1))`
- Fused representation:
  - `concat(graph_gate * graph_embedding, engineered_gate * engineered_embedding)`

Classifier:

- Graph embedding dimension:
  - `hidden_dim * 5 + 3 = 64 * 5 + 3 = 323`
- Engineered embedding dimension: `64`
- Fused dimension: `323 + 64 = 387`
- Classifier shape:
  - `Linear(387 -> 128)`
  - `ReLU`
  - `Dropout(0.1)`
  - `Linear(128 -> 5)`

## 2. Training Settings

From [model_config.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/model_config.json):

- Epochs: `5`
- Batch size: `64`
- Learning rate: `0.001`
- Weight decay: `0.0001`
- Dropout: `0.1`
- Class-weighted loss: `on`
- Focal loss: `off`
- Balanced sampler: `off`
- Early stopping: `off`
  - best checkpoint selection is still used via highest validation macro-F1 across epochs

## 3. Fusion Diagnostics

From [fusion_diagnostics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/fusion_diagnostics.json):

- Train average graph gate: `0.8367`
- Train average engineered gate: `0.7248`
- Validation average graph gate: `0.8365`
- Validation average engineered gate: `0.7260`
- Test average graph gate: `0.8362`
- Test average engineered gate: `0.7249`

Per-action gate values are not saved in the current artifacts.

Interpretation:

- One branch does not collapse to zero.
- The graph branch is weighted more heavily than the engineered branch on average.
- So the hybrid is not simply ignoring the graph embedding.
- But these are scalar gate averages only; they do not prove that the graph branch is contributing the most useful discriminative signal.

## 4. Feature Join Audit

From [feature_join_audit.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/feature_join_audit.json):

- Total graph objects loaded: `11100`
- Total aligned rows loaded: `11100`
- Successful joins: `11100`
- Unmatched graph objects: `0`
- Unmatched rows: `0`
- Final training examples after join: `11100`
- Match rate vs graphs: `1.0`
- Match rate vs rows: `1.0`
- Occurrence tie-break applied: `yes`
- Duplicate key groups existed: `yes`
- Mismatched duplicate group sizes: `0`

The join is therefore complete, but not one-to-one on the base key. The implementation resolves this by using deterministic occurrence order inside each duplicated `trajectory_id + timestep + dataset + failure_mode` group.

Engineered feature count:

- `54`

Engineered features used:

- `agreement_edge_count`
- `agreement_score`
- `average_evidence_novelty`
- `average_support_score`
- `claim_count`
- `claim_strength`
- `confidence`
- `connected_component_count`
- `contradiction_edge_count`
- `contradiction_score`
- `critic_agent_weight_share`
- `disagreement_edge_count`
- `disputed`
- `disputed_claim_count`
- `dominant_agent_ratio`
- `dominant_agent_risk`
- `event_type_code`
- `evidence_count`
- `evidence_supported_agent_ratio`
- `failure_mode_code`
- `false_consensus_risk`
- `graph_density`
- `harmful_agent_weight_share`
- `high_risk_agent_count`
- `influence_entropy`
- `influence_weight_variance`
- `lambda_2_algebraic_connectivity`
- `loop_count`
- `max_agent_risk`
- `max_agent_weight`
- `max_claim_risk`
- `max_outgoing_influence`
- `max_turns`
- `mean_agent_risk`
- `mean_claim_risk`
- `memory_write_requested`
- `memory_write_risk`
- `no_new_evidence_rounds`
- `novelty_score`
- `pending_memory_writes`
- `productive_agent_weight_share`
- `repeated_loop_count`
- `repeated_source_influence`
- `source_agent_code`
- `support_edge_count`
- `support_strength`
- `token_cost_proxy`
- `topology_false_consensus_risk`
- `topology_high_risk_agent_count`
- `topology_memory_write_risk`
- `trusted_core_lambda2`
- `turn`
- `unverified_claim_count`
- `weight_change_since_last_round`

Filtered / leakage-blocked features:

- Explicitly blocked:
  - `episode_success_score`
- Also blocked by substring rules if present:
  - any feature containing `final_answer`
  - any feature containing `control_utility`
  - any feature containing `outcome`
  - any feature containing `oracle_`
  - any feature containing `target_`

Does the engineered vector match the validated MLP feature vector?

- Largely `yes`
- It is derived from the same aligned `row["input"]` dictionary and `full_v5_1_features` mask path.
- The main intentional difference is the explicit removal of outcome-like or obviously leakage-prone features, most concretely `episode_success_score`.

## 5. Why the Hybrid Still Does Not Approach the Engineered-Feature MLP

Observed offline comparison:

- Hybrid GAT:
  - accuracy: `0.538`
  - macro-F1: `0.444`
  - weighted-F1: `0.543`
- Custom GAT:
  - accuracy: `0.532`
  - macro-F1: `0.444`
  - weighted-F1: `0.539`
- Engineered-feature MLP:
  - accuracy: `0.636`
  - macro-F1: `0.533`
  - weighted-F1: `0.606`

Most likely reasons:

1. Weak graph branch relative to the feature-engineered baseline

- The custom GAT branch itself is still below the MLP by a large margin.
- The hybrid only improves slightly over graph-only GAT.
- That suggests the graph branch is adding some signal, but not enough high-quality signal to close the gap.

2. Engineered branch is not actually the validated MLP model

- The engineered branch is only a small `54 -> 64 -> 64` embedding tower inside a larger hybrid classifier.
- It is not the same standalone multi-head feature MLP that produced the strong offline baseline.
- So even with the same input columns, the hybrid does not inherit the full capacity or inductive bias of the validated MLP path.

3. Undertraining is plausible

- Validation macro-F1 improved every epoch:
  - `0.198 -> 0.305 -> 0.339 -> 0.409 -> 0.447`
- That means the reported 5-epoch run likely had not plateaued yet.
- There is no sign that training had already saturated.

4. Class imbalance still matters

- Class weighting is on, but:
  - `quarantine_outlier` still has extreme rarity
  - the model predicts it `0` times
- So the rare-class failure remains unresolved.

5. Fusion gate collapse is not the main problem

- Gates do not collapse to one branch being near zero.
- Average graph gate is higher than average engineered gate.
- The issue is more likely that the graph branch contributes noisy or only partially useful signal, not that the fusion mechanism is numerically broken.

6. Action-pattern regression vs custom GAT

From [action_distribution.csv](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_hybrid_gat_training/action_distribution.csv):

- Hybrid still over-predicts `preserve`:
  - true test `preserve`: `640`
  - predicted test `preserve`: `755`
- Hybrid under-predicts `dampen_harmful` relative to custom GAT:
  - custom GAT predicted `dampen_harmful`: `389`
  - hybrid predicted `dampen_harmful`: `166`

This suggests the fused model partially drifts back toward safer majority classes, which helps overall accuracy a bit but does not improve macro-F1.

## Bottom Line

- The implemented hybrid is structurally faithful to the intended design:
  - edge-aware attention
  - extreme-aware pooling
  - standardized engineered branch
  - gated fusion
- The join is complete and leakage controls were applied.
- The hybrid does use both branches, and the graph gate is not collapsed.
- But the result remains well below the engineered-feature MLP.

Best interpretation:

- the graph branch adds a small amount of useful offline signal beyond the standalone custom GAT
- it does **not** demonstrate a stronger representation than the engineered-feature MLP
- the main bottlenecks are still graph-branch weakness, class imbalance, and likely undertraining rather than a broken join or obvious leakage issue

The validated engineered-feature MLP should remain the headline model.
