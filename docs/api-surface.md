# API Surface (LP2)

## Stable Public Imports

Use package-root imports only for stable interfaces:

- `trackml_reco.load_and_preprocess`
- `trackml_reco.build_layer_trees`
- `trackml_reco.TrackBuilder`
- `trackml_reco.CollaborativeParallelTrackBuilder`
- `trackml_reco.Brancher`
- `trackml_reco.HelixEKFBrancher`
- `trackml_reco.HelixEKFAStarBrancher`
- `trackml_reco.HelixEKFACOBrancher`
- `trackml_reco.HelixEKFPSOBrancher`
- `trackml_reco.HelixEKFSABrancher`
- `trackml_reco.HelixEKFGABrancher`
- `trackml_reco.HelixEKFHungarianBrancher`
- `trackml_reco.compute_metrics`
- `trackml_reco.branch_mse`
- `trackml_reco.branch_hit_stats`
- `trackml_reco.optimize_brancher`

## Internal/Advanced Modules

These are intentionally modularized and may evolve faster:

- `trackml_reco.app.*`
- `trackml_reco.config.*`
- `trackml_reco.optimization.*`
- `trackml_reco.branchers.base|ekf_math|gating|geometry`

## Deprecation Compatibility

- `trackml_reco.main` remains as a compatibility facade.
- `trackml_reco.optimize` remains as a compatibility facade.
- Legacy plotting exports from `trackml_reco` root are lazy/deprecated and should be imported from `trackml_reco.plotting` directly.
