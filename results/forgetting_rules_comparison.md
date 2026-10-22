# Forgetting rules for an expanding control limit

Normal, D = 5, k = 200, 300 chunks, shift = +3.0 sigma, alpha_sys = 0.05 with Bonferroni so alpha_dim = 0.01. First 20 chunks excluded from scoring. Seed 99.

Every rule is fed the same per-chunk tail estimate and differs only in how it aggregates. Nominal violation rate is **1.00%**; the oracle interval width is **5.152**.


## 1. Stationary stream -- is the rule calibrated?

| Rule | violation % (target 1.00) | width (oracle 5.152) | state |
|---|---:|---:|---:|
| monotone | 0.121 | 6.626 | 10 |
| ewma-0.05 | 1.617 | 4.823 | 10 |
| ewma-0.10 | 1.600 | 4.824 | 10 |
| ewma-0.20 | 1.620 | 4.826 | 10 |
| ewma-0.05+c | 0.997 | 5.158 | 10 |
| ewma-0.10+c | 0.997 | 5.158 | 10 |
| ewma-0.20+c | 1.016 | 5.158 | 10 |
| window-10 | 0.478 | 5.756 | 110 |
| window-25 | 0.286 | 6.066 | 260 |
| window-50 | 0.195 | 6.285 | 510 |
| chunk-only | 1.956 | 4.827 | 10 |

## 2. Shift at chunk 100, repaired at 140 -- does the limit come back?

| Rule | width before | width during fault | width after repair | recovery (after/before) | detection during fault |
|---|---:|---:|---:|---:|---:|
| monotone | 6.274 | 9.189 | 9.472 | **1.51x** | 1.107% |
| ewma-0.05 | 4.829 | 4.817 | 4.823 | **1.00x** | 19.490% |
| ewma-0.10 | 4.834 | 4.810 | 4.824 | **1.00x** | 10.917% |
| ewma-0.20 | 4.837 | 4.806 | 4.825 | **1.00x** | 6.612% |
| ewma-0.05+c | 5.173 | 5.147 | 5.154 | **1.00x** | 16.225% |
| ewma-0.10+c | 5.180 | 5.133 | 5.153 | **0.99x** | 9.032% |
| ewma-0.20+c | 5.183 | 5.127 | 5.152 | **0.99x** | 5.362% |
| window-10 | 5.746 | 6.345 | 5.767 | **1.00x** | 1.810% |
| window-25 | 6.032 | 7.750 | 6.339 | **1.05x** | 1.377% |
| window-50 | 6.175 | 9.049 | 7.010 | **1.14x** | 1.155% |
| chunk-only | 4.840 | 4.801 | 4.823 | **1.00x** | 3.583% |

`recovery` of 1.00 means the limit returned exactly to its pre-fault width. Above 1.00 means permanent inflation.


## 3. Two identical faults -- is the second one still visible?

| Rule | violation, fault 1 | violation, fault 2 | retained sensitivity |
|---|---:|---:|---:|
| monotone | 1.107% | 0.090% | **0.08x** |
| ewma-0.05 | 19.490% | 18.390% | **0.94x** |
| ewma-0.10 | 10.917% | 10.340% | **0.95x** |
| ewma-0.20 | 6.612% | 6.300% | **0.95x** |
| ewma-0.05+c | 16.225% | 15.300% | **0.94x** |
| ewma-0.10+c | 9.032% | 8.402% | **0.93x** |
| ewma-0.20+c | 5.362% | 5.033% | **0.94x** |
| window-10 | 1.810% | 1.690% | **0.93x** |
| window-25 | 1.377% | 1.335% | **0.97x** |
| window-50 | 1.155% | 1.170% | **1.01x** |
| chunk-only | 3.583% | 3.690% | **1.03x** |

`retained sensitivity` of 1.00 means the second fault is as visible as the first. Below 1.00 means the chart went blind to its own failure mode.

