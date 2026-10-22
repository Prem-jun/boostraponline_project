# max_exceedances sweep for the EVT-GPD chart

5 distributions x 4 dimensionalities x 6 buffer sizes. alpha_sys = 0.05, Bonferroni, k = 100, 100 chunks, first 20 excluded from scoring. Seed 99. min_fit_n = 30.

M = 500 is the module default and reproduces the EVT rows of `evt_gpd_synthetic_results.csv`.

State is `2 * M * D + ~10 * D`. The `state_vs_rbult` column divides it by RBULT's measured state at the same D.


## Mean |width efficiency - 1| by buffer size (lower is better)

| Distribution | M=30 | M=50 | M=100 | M=200 | M=500 | M=1000 |
|---|---:|---:|---:|---:|---:|---:|
| Normal(0,1) | 0.0323 | 0.0288 | 0.0231 | 0.0171 | 0.0141 | 0.0094 |
| t(4) | 0.0669 | 0.0575 | 0.0474 | 0.0366 | 0.0209 | 0.0152 |
| Gamma(2,1) | 0.0437 | 0.0482 | 0.0378 | 0.0267 | 0.0176 | 0.0106 |
| Uniform(0,1) | 0.0129 | 0.0149 | 0.0109 | 0.0076 | 0.0058 | 0.0045 |
| Lognormal(0,0.5) | 0.0418 | 0.0333 | 0.0231 | 0.0254 | 0.0190 | 0.0121 |
| **all** | **0.0395** | **0.0365** | **0.0285** | **0.0227** | **0.0155** | **0.0104** |

## State values, and the ratio to RBULT at the same D


**D = 1** (RBULT holds 56)

| M | 30 | 50 | 100 | 200 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| state | 70 | 110 | 210 | 410 | 1,010 | 2,004 |
| vs RBULT | 1.25x | 1.96x | 3.75x | 7.32x | 18.04x | 35.79x |

**D = 5** (RBULT holds 284)

| M | 30 | 50 | 100 | 200 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| state | 350 | 550 | 1,050 | 2,050 | 4,880 | 5,039 |
| vs RBULT | 1.23x | 1.94x | 3.70x | 7.22x | 17.18x | 17.74x |

**D = 10** (RBULT holds 571)

| M | 30 | 50 | 100 | 200 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| state | 700 | 1,100 | 2,100 | 4,100 | 9,763 | 10,138 |
| vs RBULT | 1.23x | 1.93x | 3.68x | 7.18x | 17.10x | 17.75x |

**D = 34** (RBULT holds 2066)

| M | 30 | 50 | 100 | 200 | 500 | 1000 |
|---|---:|---:|---:|---:|---:|---:|
| state | 2,380 | 3,740 | 7,140 | 13,940 | 33,399 | 34,745 |
| vs RBULT | 1.15x | 1.81x | 3.46x | 6.75x | 16.17x | 16.82x |

## Fallback rate (%) -- share of the 2D tails not fitted by the GPD

| Distribution | M=30 | M=50 | M=100 | M=200 | M=500 | M=1000 |
|---|---:|---:|---:|---:|---:|---:|
| Normal(0,1) | 6.2 | 14.0 | 0.4 | 0.0 | 0.0 | 0.0 |
| t(4) | 0.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Gamma(2,1) | 46.0 | 42.8 | 44.0 | 48.5 | 49.6 | 49.6 |
| Uniform(0,1) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Lognormal(0,0.5) | 23.3 | 4.7 | 14.5 | 0.0 | 0.0 | 0.0 |
