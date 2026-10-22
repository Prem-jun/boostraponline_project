# Per-chunk bin-based EVT against the pooled POT in use

5 distributions x 3 dimensionalities x 3 variants x 3 aggregators. k = 100, 100 chunks, first 20 excluded, 10 bins, min_fit_n = 5 (lowered from the module default of 30, which the concept can never reach). Seed 99.

One-step-ahead: chunk i is scored against bounds built from chunks < i.

**Width efficiency** is the mean width over the closed-form (1 - alpha_dim) interval. 1.0 is exactly right.


## Width efficiency by variant and aggregator

| Distribution | D | V1-bin-chunk<br>last | V1-bin-chunk<br>max | V1-bin-chunk<br>median | V2-quant-chunk<br>last | V2-quant-chunk<br>max | V2-quant-chunk<br>median | V3-quant-pooled<br>last | V3-quant-pooled<br>max | V3-quant-pooled<br>median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal(0,1) | 1 | 1.002 | 1.201 | 0.975 | 1.059 | 1.374 | 1.046 | 0.989 | 0.989 | 0.989 |
| Normal(0,1) | 5 | 0.815 | 0.974 | 0.814 | 0.954 | 1.852 | 0.937 | 1.008 | 1.008 | 1.008 |
| Normal(0,1) | 34 | 0.683 | 0.918 | 0.663 | 11198.829 | 705527.004 | 0.796 | 0.987 | 0.987 | 0.987 |
| t(4) | 1 | 0.918 | 1.145 | 0.985 | 1.074 | 1.985 | 1.026 | 0.958 | 0.958 | 0.958 |
| t(4) | 5 | 0.611 | 0.743 | 0.606 | 0.961 | 2.771 | 0.871 | 0.992 | 0.992 | 0.992 |
| t(4) | 34 | 0.412 | 2.320 | 0.376 | 4.481 | 48315.810 | 0.592 | 0.987 | 0.987 | 0.987 |
| Gamma(2,1) | 1 | 0.639 | 0.667 | 0.641 | 1.095 | 1.550 | 1.063 | 1.004 | 1.004 | 1.004 |
| Gamma(2,1) | 5 | 0.725 | 0.801 | 0.741 | 0.935 | 1.551 | 0.914 | 1.002 | 1.002 | 1.002 |
| Gamma(2,1) | 34 | 0.561 | 0.607 | 0.564 | 3.361 | 178.027 | 0.762 | 0.983 | 0.983 | 0.983 |
| Uniform(0,1) | 1 | 1.002 | 1.041 | 1.007 | 0.999 | 1.038 | 1.001 | 0.996 | 0.996 | 0.996 |
| Uniform(0,1) | 5 | 0.987 | 1.020 | 0.991 | 0.987 | 1.022 | 0.991 | 0.999 | 0.999 | 0.999 |
| Uniform(0,1) | 34 | 1.000 | 1.446 | 0.987 | 23.651 | 1653.229 | 0.987 | 1.000 | 1.000 | 1.000 |
| Lognormal(0,0.5) | 1 | 0.867 | 0.905 | 0.864 | 1.075 | 1.531 | 1.048 | 0.990 | 0.990 | 0.990 |
| Lognormal(0,0.5) | 5 | 0.710 | 0.788 | 0.691 | 0.947 | 2.676 | 0.909 | 0.998 | 0.998 | 0.998 |
| Lognormal(0,0.5) | 34 | 0.493 | 0.697 | 0.485 | 2740.265 | 174606.645 | 0.703 | 0.963 | 0.963 | 0.963 |

## Fit failure rate (%) -- tails where the GPD could not be fitted

| Distribution | D | V1-bin-chunk | V2-quant-chunk | V3-quant-pooled |
|---|---:|---:|---:|---:|
| Normal(0,1) | 1 | 83.0 | 0.0 | 0.0 |
| Normal(0,1) | 5 | 78.6 | 0.0 | 0.0 |
| Normal(0,1) | 34 | 80.4 | 0.0 | 0.0 |
| t(4) | 1 | 88.5 | 0.0 | 0.0 |
| t(4) | 5 | 90.4 | 0.0 | 0.0 |
| t(4) | 34 | 89.8 | 0.0 | 0.0 |
| Gamma(2,1) | 1 | 49.5 | 0.0 | 0.0 |
| Gamma(2,1) | 5 | 48.9 | 0.0 | 0.0 |
| Gamma(2,1) | 34 | 49.2 | 0.0 | 0.0 |
| Uniform(0,1) | 1 | 1.0 | 0.0 | 0.0 |
| Uniform(0,1) | 5 | 1.1 | 0.0 | 0.0 |
| Uniform(0,1) | 34 | 0.8 | 0.0 | 0.0 |
| Lognormal(0,0.5) | 1 | 50.0 | 0.0 | 0.0 |
| Lognormal(0,0.5) | 5 | 50.1 | 0.0 | 0.0 |
| Lognormal(0,0.5) | 34 | 50.0 | 0.0 | 0.0 |

## The endpoint question: can EVT return a max?

`xi_neg_pct` is the share of per-chunk fits with xi < 0, which is when the GPD has a finite upper endpoint at all. `endpoint_median` is that endpoint. Compare it with the true maximum: where the true maximum is infinite, any finite endpoint is an artefact of finite-sample bias.

| Distribution | D | variant | xi mean | xi sd | xi<0 % | endpoint median | true max |
|---|---:|---|---:|---:|---:|---:|---:|
| Normal(0,1) | 1 | V1-bin-chunk | -1.605 | 0.328 | 20 | 2.091 | ∞ |
| Normal(0,1) | 1 | V2-quant-chunk | -1.100 | 0.965 | 83 | 2.477 | ∞ |
| Normal(0,1) | 5 | V1-bin-chunk | -1.502 | 0.523 | 26 | 2.079 | ∞ |
| Normal(0,1) | 5 | V2-quant-chunk | -1.122 | 0.875 | 86 | 2.442 | ∞ |
| Normal(0,1) | 34 | V1-bin-chunk | -1.439 | 0.395 | 9 | 2.199 | ∞ |
| Normal(0,1) | 34 | V2-quant-chunk | -1.008 | 1.131 | 78 | 2.537 | ∞ |
| t(4) | 1 | V1-bin-chunk | -1.224 | 0.666 | 9 | 2.972 | ∞ |
| t(4) | 1 | V2-quant-chunk | -0.702 | 1.109 | 66 | 4.025 | ∞ |
| t(4) | 5 | V1-bin-chunk | -1.205 | 1.119 | 6 | 3.140 | ∞ |
| t(4) | 5 | V2-quant-chunk | -0.723 | 1.113 | 66 | 3.794 | ∞ |
| t(4) | 34 | V1-bin-chunk | -1.607 | 0.802 | 10 | 2.996 | ∞ |
| t(4) | 34 | V2-quant-chunk | -0.792 | 1.108 | 70 | 3.918 | ∞ |
| Gamma(2,1) | 1 | V1-bin-chunk | -0.064 | 0.000 | 1 | 5.759 | ∞ |
| Gamma(2,1) | 1 | V2-quant-chunk | -1.145 | 0.945 | 85 | 7.151 | ∞ |
| Gamma(2,1) | 5 | V1-bin-chunk | -1.246 | 0.204 | 2 | 5.867 | ∞ |
| Gamma(2,1) | 5 | V2-quant-chunk | -1.050 | 0.924 | 85 | 6.976 | ∞ |
| Gamma(2,1) | 34 | V1-bin-chunk | -1.867 | 0.000 | 1 | 5.008 | ∞ |
| Gamma(2,1) | 34 | V2-quant-chunk | -1.060 | 0.922 | 83 | 6.948 | ∞ |
| Uniform(0,1) | 1 | V1-bin-chunk | -1.516 | 0.489 | 99 | 0.993 | 1.000 |
| Uniform(0,1) | 1 | V2-quant-chunk | -1.858 | 0.626 | 100 | 0.992 | 1.000 |
| Uniform(0,1) | 5 | V1-bin-chunk | -1.496 | 0.416 | 98 | 0.992 | 1.000 |
| Uniform(0,1) | 5 | V2-quant-chunk | -1.633 | 0.649 | 98 | 0.992 | 1.000 |
| Uniform(0,1) | 34 | V1-bin-chunk | -1.470 | 0.467 | 99 | 0.993 | 1.000 |
| Uniform(0,1) | 34 | V2-quant-chunk | -1.704 | 0.392 | 100 | 0.992 | 1.000 |
| Lognormal(0,0.5) | 1 | V1-bin-chunk | -2.121 | 0.000 | 1 | 2.397 | ∞ |
| Lognormal(0,0.5) | 1 | V2-quant-chunk | -0.851 | 1.118 | 75 | 3.367 | ∞ |
| Lognormal(0,0.5) | 5 | V1-bin-chunk | -2.193 | 0.645 | 3 | 2.523 | ∞ |
| Lognormal(0,0.5) | 5 | V2-quant-chunk | -0.927 | 1.002 | 76 | 3.316 | ∞ |
| Lognormal(0,0.5) | 34 | V1-bin-chunk | -1.314 | 0.000 | 1 | 2.612 | ∞ |
| Lognormal(0,0.5) | 34 | V2-quant-chunk | -0.817 | 1.245 | 74 | 3.548 | ∞ |
