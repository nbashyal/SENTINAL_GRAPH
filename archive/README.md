# Archive

This directory preserves broader SENTINEL-GRAPH research history that is no
longer the main public-facing workflow of the repository.

The active public system is the **topology-control path**:

- build aligned topology rows
- train topology MLP and sequence-GRU controllers
- run the closed-loop topology benchmark
- validate the aligned topology-controller result

Internally that path corresponds to the validated V5.1 topology-aligned
checkpoint, but public users do not need the earlier phase naming to reproduce
the main result.

Everything here is retained as research history, not as the default workflow.

## Contents

- [docs/](docs)
  - archived V2, V3, and V4 plans, experiment reports, and broader controller writeups
- [results/](results)
  - archived V2.1, V3, V3 refinement, and V4 result artifacts
- [root/](root)
  - older handoff materials and phase-specific background notes

## Why It Was Archived

The project narrowed after the V3 and V4 findings:

- V3 showed that learned controllers do affect closed-loop behavior, but broad outcome metrics were too coarse.
- V4 showed that a broad structured diagnosis/action/outcome controller was too ambitious as the first refinement.
- V5 and V5.1 showed that a narrower topology-control problem is cleaner, more interpretable, and more reproducible.

So the repository now keeps the topology-control path front and center while
preserving the earlier history for reference.

Those archived experiments motivated the narrowed thesis, but they are not
required to reproduce the final public result.
