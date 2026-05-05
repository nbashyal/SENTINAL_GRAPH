# SENTINEL-GRAPH V5.4 GNN Diagnostic

This note summarizes the saved **pure-PyTorch** V5.4 offline GNN probe.

It does **not** change the validated topology MLP headline result.

## 1. Exact Architecture

Sources:

- [sentinel_graph/v5_4_torch_gnn.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/v5_4_torch_gnn.py)
- [results/v5_4_graph_native_probe/offline_training/model_config.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_training/model_config.json)

Architecture used:

- Node input dimension: `19`
- Edge feature dimension: `7`
- Number of message-passing layers: `2`
- Hidden dimension: `64`
- Aggregation type: `mean`
  - messages are summed per target node and divided by incoming edge count
- Pooling type: `mean + max`
- Dropout: `0.1`
- Classifier layers:
  - pooled graph embedding size = `128`
  - `Linear(128 -> 64) -> ReLU -> Dropout(0.1) -> Linear(64 -> 5)`
- Edge types/features used in message computation: `yes`
  - message MLP input is `[source_state, target_state, edge_features]`

So this is a small edge-aware message-passing classifier, but not an attention
model and not a PyG-based GNN.

## 2. Train / Validation / Test Metrics

Source:

- [results/v5_4_graph_native_probe/offline_training/metrics.json](/Users/nirmalbashyal/SENTINEL-GRAPH/results/v5_4_graph_native_probe/offline_training/metrics.json)

Saved metrics:

| Split | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Train | 0.511 | 0.368 | 0.482 |
| Validation | 0.515 | 0.373 | 0.483 |
| Test | 0.497 | 0.355 | 0.468 |

Additional test reference:

- Majority baseline accuracy: `0.370`
- Delta over majority baseline: `+0.127`

Reference engineered-feature MLP offline result:

- Accuracy: `0.636`
- Macro-F1: `0.533`
- Weighted-F1: `0.606`

## 3. Underfitting vs Overfitting

This looks like **underfitting or weak feature use**, not classic overfitting.

Why:

- train accuracy is only `0.511`
- test accuracy is `0.497`
- train macro-F1 is only `0.368`
- test macro-F1 is only `0.355`

Train and test are both low and very close, so the model is not memorizing the
train split and then collapsing on test. Instead, it is failing to extract a
strong enough predictive signal from this graph representation.

There is also **partial class collapse toward `preserve`**:

- true test `preserve`: `640`
- predicted test `preserve`: `1304`
- true test `quarantine_outlier`: `19`
- predicted test `quarantine_outlier`: `0`

So the right label is:

- underfitting / weak graph signal use
- with preserve-heavy collapse

## 4. Action Distribution

True train label distribution:

- `amplify_productive`: `989`
- `dampen_harmful`: `1165`
- `preserve`: `2828`
- `quarantine_outlier`: `95`
- `rebalance`: `2566`

Predicted train distribution:

- `amplify_productive`: `874`
- `dampen_harmful`: `203`
- `preserve`: `5723`
- `quarantine_outlier`: `0`
- `rebalance`: `843`

True test label distribution:

- `amplify_productive`: `223`
- `dampen_harmful`: `279`
- `preserve`: `640`
- `quarantine_outlier`: `19`
- `rebalance`: `571`

Predicted test distribution:

- `amplify_productive`: `199`
- `dampen_harmful`: `48`
- `preserve`: `1304`
- `quarantine_outlier`: `0`
- `rebalance`: `181`

Interpretation:

- `preserve` is strongly over-predicted
- `dampen_harmful` is strongly under-predicted
- `rebalance` is also under-predicted
- `quarantine_outlier` is never predicted at all

## 5. Class Weighting

Class-weighted loss used: `yes`

Derived class weights from the train split:

- `preserve`: `0.541`
- `amplify_productive`: `1.546`
- `dampen_harmful`: `1.312`
- `rebalance`: `0.596`
- `quarantine_outlier`: `16.091`

Did `quarantine_outlier` have enough examples?

- Train: `95`
- Test: `19`

That is very sparse, and even with a large class weight the model still predicts
it `0` times. So class weighting alone is not enough to recover that rare
action in this setup.

## Bottom Line

- The pure-PyTorch GNN trains successfully.
- It beats the majority baseline.
- It does **not** approach the validated engineered-feature MLP offline.
- The dominant failure pattern is underfitting plus preserve-heavy class
  collapse.
- This is not strong enough evidence to justify closed-loop GNN control.
- The validated topology MLP should remain the paper headline model.
