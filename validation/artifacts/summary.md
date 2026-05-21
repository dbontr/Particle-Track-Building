# LP4 Validation Summary

- Generated: `2026-04-21 19:53:46Z`
- Scorecard rows: `30`
- Expected-range hit rate: `100.0%`
- Sensitivity pass count: `27/27`
- Stability pass count: `4/4`
- Calibration pass count: `4/4`
- NumPy/Numba consistency: `pass`

## Brancher Scorecards

| method | mean_mse | mean_recall | mean_precision | mean_runtime_s |
| --- | --- | --- | --- | --- |
| ekf | 0.000000 | 100.00 | 100.00 | 0.0020 |
| astar | 0.000000 | 100.00 | 100.00 | 0.0017 |
| aco | 0.000000 | 100.00 | 100.00 | 0.0039 |
| pso | 0.000000 | 100.00 | 100.00 | 0.0070 |
| sa | 0.000000 | 100.00 | 100.00 | 0.0028 |
| hungarian | 0.000000 | 100.00 | 100.00 | 0.0010 |
| ga | 0.000207 | 100.00 | 100.00 | 0.0097 |

## Baseline Comparators

| benchmark | method | status | mse | recall | precision |
| --- | --- | --- | --- | --- | --- |
| easy_dense | random_baseline | ok | 0.002173 | 75.00 | 75.00 |
| easy_dense | nearest_neighbor_baseline | ok | 0.000000 | 100.00 | 100.00 |
| easy_dense | ekf_baseline | ok | 0.000000 | 100.00 | 100.00 |
| medium_noisy | random_baseline | ok | 0.014614 | 60.00 | 60.00 |
| medium_noisy | nearest_neighbor_baseline | ok | 0.000000 | 100.00 | 100.00 |
| medium_noisy | ekf_baseline | ok | 0.000000 | 100.00 | 100.00 |
| sparse_hard | random_baseline | ok | 0.020811 | 50.00 | 50.00 |
| sparse_hard | nearest_neighbor_baseline | ok | 0.000000 | 100.00 | 100.00 |
| sparse_hard | ekf_baseline | ok | 0.000000 | 100.00 | 100.00 |

## Sensitivity Sweep

| noise_sigma | gate_multiplier | layer_sparsity | mse | recall | pass |
| --- | --- | --- | --- | --- | --- |
| 0.0150 | 2.00 | 1.00 | 0.000000 | 100.00 | True |
| 0.0150 | 2.00 | 0.75 | 0.000000 | 100.00 | True |
| 0.0150 | 2.00 | 0.50 | 0.000000 | 100.00 | True |
| 0.0150 | 3.00 | 1.00 | 0.000000 | 100.00 | True |
| 0.0150 | 3.00 | 0.75 | 0.000000 | 100.00 | True |
| 0.0150 | 3.00 | 0.50 | 0.000000 | 100.00 | True |
| 0.0150 | 5.00 | 1.00 | 0.000000 | 100.00 | True |
| 0.0150 | 5.00 | 0.75 | 0.000000 | 100.00 | True |
| 0.0150 | 5.00 | 0.50 | 0.000000 | 100.00 | True |
| 0.0200 | 2.00 | 1.00 | 0.000000 | 100.00 | True |

## Numerical Stability

| check | passed | error |
| --- | --- | --- |
| near_singular | True |  |
| rank_deficient | True |  |
| indefinite | True |  |
| low_noise_brancher_run | True |  |

## Uncertainty Calibration

| q | expected | empirical | abs_error | passed |
| --- | --- | --- | --- | --- |
| 0.50 | 0.500 | 0.506 | 0.0059 | True |
| 0.80 | 0.800 | 0.795 | 0.0052 | True |
| 0.95 | 0.950 | 0.948 | 0.0015 | True |
| 0.99 | 0.990 | 0.990 | 0.0001 | True |

## NumPy vs Numba Consistency

| trials | numba_enabled | max_abs_diff_chi2 | max_abs_diff_gain | passed |
| --- | --- | --- | --- | --- |
| 20 | True | 3.411e-13 | 2.274e-13 | True |
