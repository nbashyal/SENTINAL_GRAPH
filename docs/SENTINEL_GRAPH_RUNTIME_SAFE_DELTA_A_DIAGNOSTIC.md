# SENTINEL-GRAPH Runtime-Safe ΔA_t Diagnostic

## Scope

This is a diagnostic-only analysis of the isolated offline `ΔA_t` training run in:

- `results/runtime_safe_delta_a_training/`

No retraining, no closed-loop evaluation, and no changes to the validated engineered-feature MLP path were made here.

## 1. Edge True Label Distribution

Labels:

- `decrease`
- `preserve`
- `increase`

### Train

- `decrease`: `15,305` (`10.012%`)
- `preserve`: `128,064` (`83.779%`)
- `increase`: `9,491` (`6.209%`)
- majority class: `preserve`
- non-preserve fraction: `16.221%`

### Validation

- `decrease`: `3,543` (`10.323%`)
- `preserve`: `28,609` (`83.360%`)
- `increase`: `2,168` (`6.317%`)
- majority class: `preserve`
- non-preserve fraction: `16.640%`

### Test

- `decrease`: `3,568` (`10.247%`)
- `preserve`: `29,147` (`83.708%`)
- `increase`: `2,105` (`6.045%`)
- majority class: `preserve`
- non-preserve fraction: `16.292%`

## 2. Edge Predicted Label Distribution

### Train

- `decrease`: `65,282` (`42.707%`)
- `preserve`: `67` (`0.044%`)
- `increase`: `87,511` (`57.249%`)

### Validation

- `decrease`: `14,412` (`41.993%`)
- `preserve`: `15` (`0.044%`)
- `increase`: `19,893` (`57.963%`)

### Test

- `decrease`: `15,470` (`44.429%`)
- `preserve`: `16` (`0.046%`)
- `increase`: `19,334` (`55.526%`)

### Edge distribution comparison

The edge model is not mostly predicting `preserve`. It is doing the opposite:

- true test `preserve`: `83.708%`
- predicted test `preserve`: `0.046%`

So the edge model is strongly overpredicting non-preserve actions.

## 3. Edge Per-Class Metrics

### Test per-class metrics

- `decrease`
  - precision: `0.207`
  - recall: `0.898`
  - F1: `0.336`
  - support: `3,568`
- `preserve`
  - precision: `1.000`
  - recall: `0.000549`
  - F1: `0.001`
  - support: `29,147`
- `increase`
  - precision: `0.075`
  - recall: `0.688`
  - F1: `0.135`
  - support: `2,105`

### Edge summary metrics

- macro-F1: `0.158`
- weighted-F1: `0.044`
- majority baseline accuracy: `0.837`
- non-preserve recall proxy: `0.236`
- `decrease` recall: `0.898`
- `increase` recall: `0.688`

Interpretation:

- the model does recover many non-preserve edges
- but it does so by almost eliminating `preserve`
- this destroys overall calibration and weighted performance

## 4. Node True Label Distribution

Labels:

- `dampen`
- `preserve`
- `amplify`
- `quarantine`

### Train

- `dampen`: `2,070` (`5.417%`)
- `preserve`: `33,955` (`88.853%`)
- `amplify`: `1,540` (`4.030%`)
- `quarantine`: `650` (`1.701%`)
- majority class: `preserve`
- non-preserve fraction: `11.148%`

### Validation

- `dampen`: `509` (`5.932%`)
- `preserve`: `7,567` (`88.194%`)
- `amplify`: `384` (`4.476%`)
- `quarantine`: `120` (`1.399%`)
- majority class: `preserve`
- non-preserve fraction: `11.807%`

### Test

- `dampen`: `483` (`5.549%`)
- `preserve`: `7,707` (`88.535%`)
- `amplify`: `363` (`4.170%`)
- `quarantine`: `152` (`1.746%`)
- majority class: `preserve`
- non-preserve fraction: `11.465%`

## 5. Node Predicted Label Distribution

### Train

- `dampen`: `20,489` (`53.615%`)
- `preserve`: `0` (`0.000%`)
- `amplify`: `16,727` (`43.771%`)
- `quarantine`: `999` (`2.614%`)

### Validation

- `dampen`: `4,527` (`52.762%`)
- `preserve`: `0` (`0.000%`)
- `amplify`: `3,823` (`44.557%`)
- `quarantine`: `230` (`2.681%`)

### Test

- `dampen`: `4,729` (`54.325%`)
- `preserve`: `0` (`0.000%`)
- `amplify`: `3,734` (`42.895%`)
- `quarantine`: `242` (`2.780%`)

### Node distribution comparison

Again, the model is not collapsing toward `preserve`. It is collapsing away from it:

- true test `preserve`: `88.535%`
- predicted test `preserve`: `0.000%`

So the node model also overpredicts non-preserve actions.

## 6. Node Per-Class Metrics

### Test per-class metrics

- `dampen`
  - precision: `0.093`
  - recall: `0.911`
  - F1: `0.169`
  - support: `483`
- `preserve`
  - precision: `0.000`
  - recall: `0.000`
  - F1: `0.000`
  - support: `7,707`
- `amplify`
  - precision: `0.065`
  - recall: `0.669`
  - F1: `0.119`
  - support: `363`
- `quarantine`
  - precision: `0.550`
  - recall: `0.875`
  - F1: `0.675`
  - support: `152`

### Node summary metrics

- macro-F1: `0.241`
- weighted-F1: `0.026`
- majority baseline accuracy: `0.885`
- non-preserve recall proxy: `0.321`
- `dampen` recall: `0.911`
- `amplify` recall: `0.669`
- `quarantine` recall: `0.875`

Interpretation:

- the node model learns rare action types surprisingly well
- but it completely loses `preserve`
- so it is unusable as a calibrated controller in its current form

## 7. Training Configuration

From `model_config.json` and the training script:

- task mode: `multitask`
- focal loss enabled: `yes`
- focal gamma: `2.0`
- class-weighted loss enabled: `yes`
- balanced sampler enabled: `yes`
- `lambda_edge = 1.0`
- `lambda_node = 1.0`
- batch size: `64`
- learning rate: `0.001`
- weight decay: `0.0001`
- hidden dim: `128`
- num heads: `4`
- dropout: `0.1`
- epochs: `12`
- best epoch: `12`
- early stopping: `no`

Learning curve summary:

- validation macro-F1 improved through the end of training
- there is no sign that the run stopped too early
- the issue is not a simple lack of epochs

## 8. Delta Label Thresholds

From [sentinel_graph/runtime_safe_graph_dataset.py](/Users/nirmalbashyal/SENTINEL-GRAPH/sentinel_graph/runtime_safe_graph_dataset.py):

- edge epsilon: `0.05`
- node epsilon: `0.05`
- quarantine node threshold: `next_weight <= 0.06`
- quarantine edge threshold for node labeling: `outgoing_after <= 0.02`

### Edge rule

- `increase` if `Δa_ij > 0.05`
- `decrease` if `Δa_ij < -0.05`
- `preserve` otherwise

### Node rule

- `quarantine` if `next_weight <= 0.06` or post-action outgoing influence is nearly eliminated
- else `amplify` if `Δw_i > 0.05`
- else `dampen` if `Δw_i < -0.05`
- else `preserve`

## 9. Tiny-Delta Analysis

### Edge absolute delta distribution

All edges:

- `zero`: `60.874%`
- `(1e-4,1e-3]`: essentially zero
- `(1e-3,1e-2]`: `3.950%`
- `(1e-2,5e-2]`: `19.356%`
- `>5e-2`: `15.816%`

Non-preserve edges only:

- `(1e-2,5e-2]`: `2.952%`
- `>5e-2`: `97.048%`

### Node absolute delta distribution

All nodes:

- `zero`: `74.906%`
- `(1e-4,1e-3]`: essentially zero
- `(1e-3,1e-2]`: `3.946%`
- `(1e-2,5e-2]`: `11.151%`
- `>5e-2`: `9.950%`

Non-preserve nodes only:

- `zero`: `5.071%`
- `(1e-2,5e-2]`: `6.873%`
- `>5e-2`: `88.056%`

### Near-threshold summary

- edge non-preserve with `|Δ| <= 0.05`: `2.952%`
- node non-preserve with `|Δ| <= 0.05`: `11.944%`
- edge non-preserve with `|Δ| <= 0.06`: `21.681%`
- node non-preserve with `|Δ| <= 0.06`: `16.329%`

Interpretation:

- many deltas are exactly zero overall, which explains the strong preserve majority
- but the non-preserve labels are **not** mostly tiny/noisy threshold artifacts
- most labeled non-preserve edges and nodes are genuinely above threshold magnitude

So tiny deltas are not the main failure mode.

## 10. Likely Failure Mode

### Is the model mostly predicting preserve?

No.

It is doing the opposite.

### Is the model overpredicting non-preserve?

Yes, extremely.

- edge true non-preserve test fraction: `16.292%`
- edge predicted non-preserve test fraction: `99.954%`
- node true non-preserve test fraction: `11.465%`
- node predicted non-preserve test fraction: `100.000%`

### Is class weighting / focal / balanced sampling overcorrecting?

Yes. That is the clearest diagnosis.

The combination of:

- class-weighted loss
- focal loss
- balanced sampler

appears to have overwhelmed the preserve prior.

### Are labels too imbalanced?

Yes.

- edge preserve is about `84%`
- node preserve is about `89%`

That imbalance is real and severe.

### Are many non-preserve labels based on tiny noisy deltas?

No, not primarily.

There is some near-threshold mass, but most non-preserve labels are meaningfully above the epsilon threshold.

### Is edge-level prediction harder than node-level prediction?

Yes, slightly, in aggregate:

- edge macro-F1: `0.158`
- node macro-F1: `0.241`

But both tasks share the same preserve-collapse failure.

### Is multitask loss hurting one task?

Possibly.

Because both heads are trained together with equal weights:

- `lambda_edge = 1.0`
- `lambda_node = 1.0`

it is plausible that the shared encoder is learning an aggressive non-preserve bias that neither head corrects.

This is not proven, but it is a reasonable next hypothesis.

## 11. Recommended Next Step

The most justified next steps are:

### A. Binary preserve vs non-preserve first

Strongly recommended.

The current failure is mostly calibration of the dominant preserve class.

### B. Two-stage classifier

Recommended.

1. stage 1: `preserve` vs `non-preserve`
2. stage 2: conditional subtype
   - edge: `decrease` vs `increase`
   - node: `dampen` vs `amplify` vs `quarantine`

### C. Continuous delta regression

Lower priority than the two-stage classifier.

The labels are not mostly tiny-noise, so the main problem does not look like threshold discretization alone.

### D. Larger epsilon thresholds

Worth a controlled ablation, but not the first fix.

Threshold noise is not the dominant problem in the current run.

### E. Separate edge-only and node-only models

Recommended.

This is a strong next experiment because it removes multitask interference as a confound.

### F. Calibrated thresholding at inference

Also recommended.

A preserve-biased threshold or prior correction is likely necessary before any future closed-loop delta controller.

## Bottom Line

The offline `ΔA_t` formulation is still structurally valid.

What failed here is not the runtime-safe dataset itself. The main failure is training calibration:

- preserve dominates the true labels
- the model almost never predicts preserve
- the current loss + sampler stack overcorrects toward rare actions

So the next iteration should focus on:

1. preserve-vs-non-preserve calibration
2. separate node-only and edge-only training
3. staged classification before any closed-loop delta controller is attempted

## Calibration Sweep Follow-Up

A follow-up calibration sweep was run under:

- `results/runtime_safe_delta_a_training/calibrated_runs/`

Key finding:

- the main overcorrection was fixable without changing the dataset
- the best settings were simple weighted cross entropy without focal loss and without balanced sampling

### Best edge-only model

- run: `edge_only_weighted_ce`
- test accuracy: `0.757`
- macro-F1: `0.587`
- weighted-F1: `0.789`
- preserve recall: `0.772`
- non-preserve recall: `0.811`
- predicted preserve rate: `0.677`
- true preserve rate: `0.837`

This is not perfectly calibrated, but it is dramatically better than the original multitask run.

### Best node-only model

- run: `node_only_weighted_ce`
- test accuracy: `0.647`
- macro-F1: `0.475`
- weighted-F1: `0.722`
- preserve recall: `0.638`
- non-preserve recall: `0.914`
- predicted preserve rate: `0.574`
- true preserve rate: `0.885`

This remains less well calibrated than the edge model, but it is clearly preferable to both:

- the all-preserve degenerate baseline
- the weighted-focal overcorrection baseline

### Updated diagnostic conclusion

The original failure diagnosis still holds:

- preserve-heavy labels require careful calibration
- focal loss plus class weighting plus balanced sampling was too aggressive

But the sweep shows a more encouraging result than the first multitask probe:

- single-stage offline `ΔA_t` prediction is viable
- separate edge-only and node-only models are substantially better than the original multitask setup
- two-stage modeling is now optional future refinement rather than an immediate requirement
