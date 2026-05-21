# Brancher Extension Interface

LP2 formalizes the brancher extension contract.

## Required Interface

A brancher should subclass `Brancher` (`trackml_reco/branchers/brancher.py`) and implement:

- `run(seed_xyz, layers, t, plot_tree=False, *, deny_hits=None) -> (branches, graph)`

Where each returned branch is a dict containing:

- `traj`: ordered list of `np.ndarray` positions
- `hit_ids`: aligned list of hit ids
- `state`: latest EKF state vector
- `cov`: latest EKF covariance
- `score`: scalar branch score (lower is better)

## Refactored Base Components

The base class is now composed from focused modules:

- `trackml_reco/branchers/base.py`: shared state, backend wiring, deny-list setup.
- `trackml_reco/branchers/ekf_math.py`: EKF predict/update + propagation.
- `trackml_reco/branchers/gating.py`: candidate retrieval, gating, top-k, deny penalties.
- `trackml_reco/branchers/geometry.py`: surface solve and local frame helpers.

## New Brancher Starter

Use `trackml_reco/branchers/template_brancher.py` as the baseline for implementing a new brancher.
