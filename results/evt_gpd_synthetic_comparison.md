# EVT-GPD vs RBULT-SPC on synthetic data with a closed-form oracle

5 distributions x 4 dimensionalities x 3 methods. alpha_sys = 0.05, Bonferroni, k = 100, 100 chunks, first 20 excluded from scoring for every arm. Seed 99.

One-step-ahead throughout: each chunk is scored against the limits in force before it arrived.

**Width efficiency** is the mean interval width over the closed-form (1 - alpha_dim) central interval of the generating distribution. **1.0 is exactly right**; above is over-wide, below cannot attain nominal coverage. Unlike Tier 2 this denominator is the true value, not another estimate.


## Width efficiency (1.0 = exactly the oracle interval)

| Distribution | D | EVT-GPD | RBULT-SPC | Full-History Percentile |
|---|---:|---:|---:|---:|
| Normal(0,1) | 1 | 0.967 | 1.079 | 0.990 |
| Normal(0,1) | 5 | 1.009 | 1.094 | 0.998 |
| Normal(0,1) | 10 | 0.999 | 1.062 | 0.995 |
| Normal(0,1) | 34 | 0.987 | 1.044 | 0.979 |
| t(4) | 1 | 0.949 | 1.141 | 0.962 |
| t(4) | 5 | 0.992 | 1.134 | 0.994 |
| t(4) | 10 | 0.988 | 1.152 | 0.978 |
| t(4) | 34 | 0.988 | 1.298 | 0.963 |
| Gamma(2,1) | 1 | 0.950 | 1.239 | 1.007 |
| Gamma(2,1) | 5 | 1.001 | 1.077 | 0.993 |
| Gamma(2,1) | 10 | 1.001 | 1.036 | 0.995 |
| Gamma(2,1) | 34 | 0.981 | 1.040 | 0.979 |
| Uniform(0,1) | 1 | 0.980 | 1.036 | 0.994 |
| Uniform(0,1) | 5 | 0.998 | 1.006 | 0.998 |
| Uniform(0,1) | 10 | 1.000 | 1.003 | 1.000 |
| Uniform(0,1) | 34 | 1.000 | 1.001 | 1.000 |
| Lognormal(0,0.5) | 1 | 0.965 | 0.991 | 0.991 |
| Lognormal(0,0.5) | 5 | 1.000 | 1.028 | 0.984 |
| Lognormal(0,0.5) | 10 | 0.998 | 1.042 | 0.994 |
| Lognormal(0,0.5) | 34 | 0.962 | 1.055 | 0.952 |

## Coverage error (percentage points from nominal)

| Distribution | D | EVT-GPD | RBULT-SPC | Full-History Percentile |
|---|---:|---:|---:|---:|
| Normal(0,1) | 1 | -0.850 | +1.413 | -0.250 |
| Normal(0,1) | 5 | +0.070 | +0.430 | +0.007 |
| Normal(0,1) | 10 | -0.025 | +0.195 | -0.035 |
| Normal(0,1) | 34 | -0.030 | +0.026 | -0.053 |
| t(4) | 1 | -0.438 | +1.800 | -0.237 |
| t(4) | 5 | -0.018 | +0.330 | -0.020 |
| t(4) | 10 | -0.034 | +0.150 | -0.070 |
| t(4) | 34 | -0.021 | +0.055 | -0.040 |
| Gamma(2,1) | 1 | -1.462 | +2.362 | -0.200 |
| Gamma(2,1) | 5 | +0.040 | +0.570 | +0.025 |
| Gamma(2,1) | 10 | -0.041 | +0.174 | -0.064 |
| Gamma(2,1) | 34 | -0.037 | +0.060 | -0.044 |
| Uniform(0,1) | 1 | -1.512 | +3.450 | -0.188 |
| Uniform(0,1) | 5 | -0.182 | +0.655 | -0.160 |
| Uniform(0,1) | 10 | -0.028 | +0.309 | -0.026 |
| Uniform(0,1) | 34 | -0.038 | +0.095 | -0.034 |
| Lognormal(0,0.5) | 1 | -0.912 | +1.387 | -0.250 |
| Lognormal(0,0.5) | 5 | +0.075 | +0.400 | +0.007 |
| Lognormal(0,0.5) | 10 | -0.022 | +0.212 | -0.035 |
| Lognormal(0,0.5) | 34 | -0.031 | +0.052 | -0.053 |

## Joint coverage (%)

| Distribution | D | EVT-GPD | RBULT-SPC | Full-History Percentile |
|---|---:|---:|---:|---:|
| Normal(0,1) | 1 | 94.15 | 96.41 | 94.75 |
| Normal(0,1) | 5 | 95.47 | 97.19 | 95.16 |
| Normal(0,1) | 10 | 94.91 | 97.01 | 94.81 |
| Normal(0,1) | 34 | 94.25 | 96.00 | 93.49 |
| t(4) | 1 | 94.56 | 96.80 | 94.76 |
| t(4) | 5 | 94.97 | 96.69 | 94.96 |
| t(4) | 10 | 94.78 | 96.55 | 94.41 |
| t(4) | 34 | 94.46 | 96.89 | 93.88 |
| Gamma(2,1) | 1 | 93.54 | 97.36 | 94.80 |
| Gamma(2,1) | 5 | 95.29 | 97.89 | 95.20 |
| Gamma(2,1) | 10 | 94.71 | 96.81 | 94.53 |
| Gamma(2,1) | 34 | 93.95 | 97.10 | 93.79 |
| Uniform(0,1) | 1 | 93.49 | 98.45 | 94.81 |
| Uniform(0,1) | 5 | 94.25 | 98.28 | 94.36 |
| Uniform(0,1) | 10 | 94.91 | 98.11 | 94.91 |
| Uniform(0,1) | 34 | 93.91 | 98.22 | 94.04 |
| Lognormal(0,0.5) | 1 | 94.09 | 96.39 | 94.75 |
| Lognormal(0,0.5) | 5 | 95.50 | 97.04 | 95.16 |
| Lognormal(0,0.5) | 10 | 94.94 | 97.14 | 94.81 |
| Lognormal(0,0.5) | 34 | 94.24 | 96.84 | 93.49 |

## State values retained

| Distribution | D | EVT-GPD | RBULT-SPC | Full-History Percentile |
|---|---:|---:|---:|---:|
| Normal(0,1) | 1 | 1,010 | 52 | 10,000 |
| Normal(0,1) | 5 | 4,818 | 223 | 50,000 |
| Normal(0,1) | 10 | 9,702 | 437 | 100,000 |
| Normal(0,1) | 34 | 33,442 | 1,464 | 340,000 |
| t(4) | 1 | 1,010 | 48 | 10,000 |
| t(4) | 5 | 4,988 | 216 | 50,000 |
| t(4) | 10 | 9,804 | 425 | 100,000 |
| t(4) | 34 | 33,395 | 1,430 | 340,000 |
| Gamma(2,1) | 1 | 1,010 | 66 | 10,000 |
| Gamma(2,1) | 5 | 4,903 | 360 | 50,000 |
| Gamma(2,1) | 10 | 9,829 | 711 | 100,000 |
| Gamma(2,1) | 34 | 33,558 | 2,698 | 340,000 |
| Uniform(0,1) | 1 | 1,010 | 62 | 10,000 |
| Uniform(0,1) | 5 | 4,871 | 337 | 50,000 |
| Uniform(0,1) | 10 | 9,790 | 649 | 100,000 |
| Uniform(0,1) | 34 | 33,160 | 2,263 | 340,000 |
| Lognormal(0,0.5) | 1 | 1,010 | 50 | 10,000 |
| Lognormal(0,0.5) | 5 | 4,818 | 286 | 50,000 |
| Lognormal(0,0.5) | 10 | 9,690 | 631 | 100,000 |
| Lognormal(0,0.5) | 34 | 33,442 | 2,474 | 340,000 |

## EVT diagnostics

| Distribution | D | u_quantile | zeta_u | xi (upper) | fallback % |
|---|---:|---:|---:|---:|---:|
| Normal(0,1) | 1 | 0.750 | 0.2555 | -0.156 | 0.0 |
| Normal(0,1) | 5 | 0.950 | 0.0511 | -0.102 | 0.0 |
| Normal(0,1) | 10 | 0.950 | 0.0494 | -0.131 | 0.0 |
| Normal(0,1) | 34 | 0.950 | 0.0504 | -0.147 | 0.0 |
| t(4) | 1 | 0.750 | 0.2416 | +0.026 | 0.0 |
| t(4) | 5 | 0.950 | 0.0505 | +0.187 | 0.0 |
| t(4) | 10 | 0.950 | 0.0491 | +0.194 | 0.0 |
| t(4) | 34 | 0.950 | 0.0506 | +0.181 | 0.0 |
| Gamma(2,1) | 1 | 0.750 | 0.2460 | -0.067 | 50.0 |
| Gamma(2,1) | 5 | 0.950 | 0.0527 | -0.017 | 50.0 |
| Gamma(2,1) | 10 | 0.950 | 0.0508 | -0.011 | 50.0 |
| Gamma(2,1) | 34 | 0.950 | 0.0512 | -0.039 | 48.5 |
| Uniform(0,1) | 1 | 0.750 | 0.2418 | -0.876 | 100.0 |
| Uniform(0,1) | 5 | 0.950 | 0.0519 | -0.984 | 100.0 |
| Uniform(0,1) | 10 | 0.950 | 0.0479 | -1.037 | 100.0 |
| Uniform(0,1) | 34 | 0.950 | 0.0497 | -1.025 | 100.0 |
| Lognormal(0,0.5) | 1 | 0.750 | 0.2547 | +0.053 | 0.0 |
| Lognormal(0,0.5) | 5 | 0.950 | 0.0511 | +0.089 | 0.0 |
| Lognormal(0,0.5) | 10 | 0.950 | 0.0494 | +0.057 | 0.0 |
| Lognormal(0,0.5) | 34 | 0.950 | 0.0504 | +0.035 | 0.0 |

fallback % is the share of the 2D tails whose limit came from the empirical quantile rather than the GPD, either because exceedances were below min_fit_n or because the fit was irregular (xi <= -0.5).

