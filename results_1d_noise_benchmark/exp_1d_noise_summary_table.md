# 1D Synthetic Benchmark Results: 7-Scenario Gold Standard Suite

This report presents the 1D Synthetic Benchmark results evaluated under **both protocols** across 7 Noise & Outlier Scenarios:
1. **Scenario A (Clean Stream)**: Baseline pure stream without noise.
2. **Scenario B1 (GAWN Noise 0.1\sigma)**: Light continuous Gaussian noise.
3. **Scenario B2 (GAWN Noise 0.2\sigma)**: Moderate continuous Gaussian noise.
4. **Scenario B3 (GAWN Noise 0.3\sigma)**: Heavy continuous Gaussian noise.
5. **Scenario C1 (Impulse Spikes 1%)**: Light outlier spike contamination.
6. **Scenario C2 (Impulse Spikes 5%)**: Severe outlier spike contamination.
7. **Scenario C3 (Impulse Spikes 10%)**: Extreme stress test outlier contamination.

Subset: Chunk Size = 100, Target Alpha = 0.05 (Target Coverage = 95.00%, Target Tail FAR = 2.50%)

## Protocol: In-Sample Adaptation

| Distribution | Noise_Scenario | Eval_Mode | Chunk_Size | Target_Alpha | Target_Coverage_Pct | Target_Tail_FAR_Pct | Method | Alpha_Responsive | Empirical_Coverage_Pct | Left_FAR_Pct | Right_FAR_Pct | Mean_Interval_Width | Sigma_L_Stability | Sigma_R_Stability | Noise_Sensitivity_Ratio_NSR | Latency_per_Chunk_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-Distribution | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.96 | 2.57 | 2.47 | 4.0433 | 0.0059 | 0.1148 | 1.0 | 0.5685 |
| F-Distribution | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 11.1253 | 0.0056 | 1.5164 | 1.0 | 12.3094 |
| F-Distribution | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.11 | 0.04 | 1.85 | 4.5668 | 0.0 | 0.0 | 1.0 | 3.7278 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.9 | 2.63 | 2.47 | 4.1012 | 0.0058 | 0.1077 | 1.0143 | 0.5616 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 11.374 | 0.0063 | 1.4683 | 1.0224 | 10.7317 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.16 | 0.01 | 1.83 | 4.8308 | 0.0 | 0.0 | 1.0578 | 3.6935 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.8 | 2.68 | 2.52 | 4.211 | 0.0143 | 0.1137 | 1.0415 | 0.5681 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 11.7006 | 0.0592 | 1.4161 | 1.0517 | 10.9084 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.54 | 0.02 | 1.44 | 5.3975 | 0.0 | 0.0 | 1.1819 | 3.5806 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.81 | 2.65 | 2.54 | 4.3254 | 0.0193 | 0.1283 | 1.0698 | 0.5613 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 12.0385 | 0.1043 | 1.3596 | 1.0821 | 15.3858 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.4 | 0.08 | 1.52 | 5.5904 | 0.0 | 0.0 | 1.2241 | 3.7505 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.94 | 2.6 | 2.46 | 4.3444 | 0.009 | 0.1692 | 1.0745 | 0.5678 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 16.1457 | 0.7552 | 1.5164 | 1.4513 | 18.1922 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.61 | 0.53 | 1.86 | 5.0132 | 0.0 | 0.0 | 1.0978 | 3.6521 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.14 | 2.4 | 2.46 | 9.1071 | 1.0518 | 0.1391 | 2.2524 | 1.0135 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 16.4216 | 0.0404 | 1.5164 | 1.4761 | 22.8647 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.57 | 0.19 | 0.24 | 12.9604 | 0.0 | 0.0 | 2.838 | 3.7124 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.06 | 2.34 | 2.6 | 11.0992 | 0.108 | 0.1541 | 2.7451 | 0.5691 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 16.4324 | 0.0478 | 1.5131 | 1.477 | 16.6315 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.56 | 0.34 | 0.1 | 14.2787 | 0.0 | 0.0 | 3.1267 | 3.6518 |
| Uniform | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.01 | 2.55 | 2.44 | 94.7299 | 0.0877 | 0.1823 | 1.0 | 0.5596 |
| Uniform | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 99.8357 | 0.1902 | 0.2222 | 1.0 | 27.4504 |
| Uniform | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.55 | 0.4 | 1.05 | 98.2422 | 0.0 | 0.0 | 1.0 | 3.7482 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.09 | 2.46 | 2.45 | 95.9485 | 0.1701 | 0.4072 | 1.0129 | 0.5427 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 112.85 | 3.0994 | 1.3156 | 1.1304 | 18.875 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.98 | 1.33 | 1.69 | 98.5552 | 0.0 | 0.0 | 1.0032 | 3.7073 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.94 | 2.47 | 2.59 | 99.2949 | 0.08 | 0.7168 | 1.0482 | 0.5383 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 127.8804 | 4.9071 | 2.1563 | 1.2809 | 18.12 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.73 | 1.56 | 1.71 | 102.852 | 0.0 | 0.0 | 1.0469 | 3.7283 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.75 | 2.64 | 2.61 | 103.5946 | 0.2825 | 0.8168 | 1.0936 | 0.5375 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 144.7152 | 5.9588 | 3.194 | 1.4495 | 16.8963 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.03 | 0.9 | 2.07 | 110.9507 | 0.0 | 0.0 | 1.1294 | 3.6931 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.12 | 2.61 | 2.27 | 95.7346 | 0.205 | 0.2682 | 1.0106 | 0.5407 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 334.1701 | 17.6372 | 4.7282 | 3.3472 | 21.184 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.56 | 0.89 | 1.55 | 98.2422 | 0.0 | 0.0 | 1.0 | 3.6764 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.18 | 2.42 | 2.4 | 179.3499 | 22.3945 | 30.8968 | 1.8933 | 0.5378 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 344.1185 | 0.8825 | 0.0776 | 3.4468 | 7.7154 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.11 | 0.19 | 0.7 | 325.4717 | 0.0 | 0.0 | 3.313 | 3.6848 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.08 | 2.34 | 2.58 | 288.5184 | 2.8472 | 3.7301 | 3.0457 | 0.5379 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 344.3302 | 1.3855 | 0.3116 | 3.449 | 12.3819 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.58 | 0.36 | 0.06 | 340.1046 | 0.0 | 0.0 | 3.4619 | 3.6663 |
| Wald | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.57 | 2.55 | 2.6961 | 0.0045 | 0.1292 | 1.0 | 0.5589 |
| Wald | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 6.3698 | 0.0127 | 0.8437 | 1.0 | 20.1986 |
| Wald | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.32 | 0.03 | 2.65 | 2.8007 | 0.0098 | 0.1133 | 1.0 | 13.0243 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.89 | 2.62 | 2.49 | 2.7382 | 0.01 | 0.137 | 1.0156 | 0.5523 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 6.5048 | 0.0488 | 0.7909 | 1.0212 | 22.8327 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.31 | 0.06 | 2.63 | 2.8599 | 0.0121 | 0.1104 | 1.0211 | 12.8494 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.89 | 2.65 | 2.46 | 2.8129 | 0.0159 | 0.1329 | 1.0433 | 0.5527 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 6.7366 | 0.0557 | 0.7791 | 1.0576 | 21.626 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.09 | 0.09 | 3.82 | 2.759 | 0.0157 | 0.0658 | 0.9851 | 16.0572 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.78 | 2.69 | 2.53 | 2.924 | 0.0219 | 0.1246 | 1.0845 | 0.5559 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 6.9791 | 0.0692 | 0.7709 | 1.0957 | 19.8147 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.7 | 0.1 | 4.2 | 2.8532 | 0.0138 | 0.0207 | 1.0187 | 6.6301 |
| Wald | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.87 | 2.65 | 2.48 | 2.8977 | 0.0061 | 0.1232 | 1.0748 | 0.5525 |
| Wald | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 9.6634 | 0.4962 | 0.6997 | 1.5171 | 19.8831 |
| Wald | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.88 | 0.55 | 2.57 | 2.9604 | 0.0067 | 0.0991 | 1.057 | 15.8708 |
| Wald | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.14 | 2.4 | 2.46 | 6.0043 | 0.6735 | 0.0966 | 2.227 | 0.5624 |
| Wald | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 9.8621 | 0.0223 | 0.6677 | 1.5483 | 13.7229 |
| Wald | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.36 | 1.67 | 0.97 | 7.3252 | 0.0 | 0.0 | 2.6155 | 3.6957 |
| Wald | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.03 | 2.34 | 2.63 | 7.3799 | 0.072 | 0.0784 | 2.7373 | 0.5576 |
| Wald | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 9.8664 | 0.0328 | 0.6763 | 1.5489 | 10.928 |
| Wald | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.45 | 0.36 | 0.19 | 8.5948 | 0.0 | 0.0 | 3.0688 | 3.7005 |
| Gamma | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.87 | 2.52 | 2.61 | 10.5032 | 0.0498 | 0.2439 | 1.0 | 0.5626 |
| Gamma | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 25.3321 | 0.066 | 4.206 | 1.0 | 27.7862 |
| Gamma | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.3 | 0.99 | 2.71 | 10.6032 | 0.0169 | 0.0094 | 1.0 | 6.8008 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.82 | 2.6 | 2.58 | 10.5663 | 0.0482 | 0.2471 | 1.006 | 0.5626 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 25.7601 | 0.2525 | 4.1012 | 1.0169 | 26.3235 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.32 | 2.06 | 2.62 | 10.6238 | 0.007 | 0.0141 | 1.0019 | 11.4953 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.68 | 2.77 | 2.55 | 10.7713 | 0.0581 | 0.2326 | 1.0255 | 0.5641 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 26.3231 | 0.5094 | 3.9984 | 1.0391 | 27.6273 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.46 | 1.99 | 2.55 | 10.9097 | 0.1045 | 0.0234 | 1.0289 | 30.4898 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.7 | 2.67 | 2.63 | 11.2162 | 0.1038 | 0.2411 | 1.0679 | 0.56 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 26.9599 | 0.7345 | 3.8789 | 1.0643 | 28.2186 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.2 | 0.57 | 2.23 | 12.3231 | 0.1344 | 0.0742 | 1.1622 | 20.6119 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.93 | 2.58 | 2.49 | 11.1327 | 0.0502 | 0.2337 | 1.0599 | 0.5675 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 38.1261 | 1.8783 | 2.7103 | 1.505 | 48.6116 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.64 | 1.15 | 3.21 | 10.6536 | 0.0266 | 0.0094 | 1.0048 | 13.7176 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.19 | 2.4 | 2.41 | 22.6809 | 2.4513 | 0.4247 | 2.1594 | 0.583 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 38.9848 | 0.1228 | 2.3446 | 1.5389 | 9.5488 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.59 | 1.67 | 0.74 | 28.382 | 0.0 | 0.0 | 2.6768 | 3.716 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.1 | 2.34 | 2.56 | 28.3503 | 0.2788 | 0.3405 | 2.6992 | 0.5665 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 39.0149 | 0.1266 | 2.3358 | 1.5401 | 7.8424 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.56 | 0.36 | 0.08 | 33.3033 | 0.0 | 0.0 | 3.1409 | 3.7168 |
| Normal | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.67 | 2.45 | 3.9051 | 0.058 | 0.0558 | 1.0 | 0.5707 |
| Normal | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 7.2398 | 0.2672 | 0.2368 | 1.0 | 12.4763 |
| Normal | Scenario A (Clean) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.58 | 0.49 | 2.93 | 4.5161 | 0.0 | 0.0044 | 1.0 | 3.5715 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.67 | 2.45 | 4.2969 | 0.0638 | 0.0614 | 1.1003 | 0.5623 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 7.9664 | 0.294 | 0.2596 | 1.1004 | 12.4902 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.58 | 0.49 | 2.93 | 4.9693 | 0.0 | 0.0039 | 1.1004 | 3.814 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.67 | 2.45 | 4.6888 | 0.0696 | 0.0671 | 1.2007 | 0.5658 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 8.6929 | 0.3208 | 0.2832 | 1.2007 | 12.5633 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.58 | 0.49 | 2.93 | 5.4225 | 0.0 | 0.0042 | 1.2007 | 3.8366 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.67 | 2.45 | 5.0806 | 0.0754 | 0.0727 | 1.301 | 0.5646 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 9.4193 | 0.3476 | 0.3069 | 1.301 | 12.551 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.58 | 0.49 | 2.93 | 5.8757 | 0.0 | 0.0046 | 1.301 | 3.8385 |
| Normal | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.02 | 2.65 | 2.33 | 4.0934 | 0.0727 | 0.0477 | 1.0482 | 0.5657 |
| Normal | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 11.6765 | 0.4972 | 0.165 | 1.6128 | 21.3016 |
| Normal | Scenario C1 (Impulse Spikes 1%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.6 | 0.98 | 3.42 | 4.5161 | 0.0 | 0.0044 | 1.0 | 3.5525 |
| Normal | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.23 | 2.4 | 2.37 | 7.3121 | 0.3712 | 0.6284 | 1.8724 | 0.5671 |
| Normal | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 12.0053 | 0.0306 | 0.0028 | 1.6582 | 7.7657 |
| Normal | Scenario C2 (Impulse Spikes 5%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.63 | 1.67 | 0.7 | 10.112 | 0.0 | 0.0 | 2.2391 | 3.6828 |
| Normal | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.08 | 2.34 | 2.58 | 10.0656 | 0.0993 | 0.1301 | 2.5776 | 0.5819 |
| Normal | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 100.0 | 0.0 | 0.0 | 12.0122 | 0.0476 | 0.0111 | 1.6592 | 12.7634 |
| Normal | Scenario C3 (Impulse Spikes 10%) | In-Sample Adaptation | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.58 | 0.36 | 0.06 | 11.8663 | 0.0 | 0.0 | 2.6275 | 3.6721 |

---

## Protocol: One-Step-Ahead Pre-Sequential

| Distribution | Noise_Scenario | Eval_Mode | Chunk_Size | Target_Alpha | Target_Coverage_Pct | Target_Tail_FAR_Pct | Method | Alpha_Responsive | Empirical_Coverage_Pct | Left_FAR_Pct | Right_FAR_Pct | Mean_Interval_Width | Sigma_L_Stability | Sigma_R_Stability | Noise_Sensitivity_Ratio_NSR | Latency_per_Chunk_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F-Distribution | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.88 | 2.62 | 2.5 | 4.046 | 0.0067 | 0.1187 | 1.0 | 0.5685 |
| F-Distribution | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.88 | 0.05 | 0.07 | 11.0432 | 0.0185 | 1.6472 | 1.0 | 12.3094 |
| F-Distribution | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.07 | 0.07 | 1.86 | 4.5643 | 0.0162 | 0.0087 | 1.0 | 3.7278 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.78 | 2.68 | 2.54 | 4.1039 | 0.0069 | 0.1107 | 1.0143 | 0.5616 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.89 | 0.04 | 0.07 | 11.2906 | 0.0288 | 1.606 | 1.0224 | 10.7317 |
| F-Distribution | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.12 | 0.04 | 1.84 | 4.8264 | 0.0279 | 0.0155 | 1.0574 | 3.6935 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.76 | 2.68 | 2.56 | 4.2139 | 0.0165 | 0.116 | 1.0415 | 0.5681 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.89 | 0.05 | 0.06 | 11.6153 | 0.0719 | 1.5616 | 1.0518 | 10.9084 |
| F-Distribution | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.49 | 0.05 | 1.46 | 5.3888 | 0.0335 | 0.053 | 1.1806 | 3.5806 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.77 | 2.66 | 2.57 | 4.3282 | 0.0221 | 0.1302 | 1.0698 | 0.5613 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.87 | 0.07 | 0.06 | 11.9513 | 0.1175 | 1.514 | 1.0822 | 15.3858 |
| F-Distribution | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.35 | 0.11 | 1.54 | 5.5811 | 0.0398 | 0.0527 | 1.2228 | 3.7505 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.85 | 2.67 | 2.48 | 4.3566 | 0.0101 | 0.2112 | 1.0768 | 0.5678 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.84 | 0.09 | 0.07 | 16.0231 | 0.9147 | 1.6014 | 1.4509 | 18.1922 |
| F-Distribution | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.58 | 0.56 | 1.86 | 5.0188 | 0.0164 | 0.0718 | 1.0996 | 3.6521 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.18 | 2.39 | 2.43 | 9.1191 | 1.0545 | 0.1555 | 2.2538 | 1.0135 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.88 | 0.05 | 0.07 | 16.3493 | 0.1552 | 1.569 | 1.4805 | 22.8647 |
| F-Distribution | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.52 | 0.22 | 0.26 | 12.9369 | 0.1407 | 0.0929 | 2.8344 | 3.7124 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.02 | 2.38 | 2.6 | 11.1079 | 0.1078 | 0.1776 | 2.7454 | 0.5691 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.86 | 0.07 | 0.07 | 16.3737 | 0.1084 | 1.5457 | 1.4827 | 16.6315 |
| F-Distribution | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.5 | 0.37 | 0.13 | 14.2557 | 0.084 | 0.1456 | 3.1233 | 3.6518 |
| Uniform | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.93 | 2.58 | 2.49 | 94.7214 | 0.0968 | 0.1889 | 1.0 | 0.5596 |
| Uniform | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.83 | 0.09 | 0.08 | 99.7738 | 0.3419 | 0.3861 | 1.0 | 27.4504 |
| Uniform | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 98.49 | 0.43 | 1.08 | 98.1978 | 0.2437 | 0.198 | 1.0 | 3.7482 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.02 | 2.5 | 2.48 | 95.9242 | 0.1893 | 0.4394 | 1.0127 | 0.5427 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.12 | 0.07 | 112.6244 | 3.2139 | 1.67 | 1.1288 | 18.875 |
| Uniform | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.92 | 1.36 | 1.72 | 98.5041 | 0.243 | 0.2645 | 1.0031 | 3.7073 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.84 | 2.5 | 2.66 | 99.2614 | 0.0806 | 0.7891 | 1.0479 | 0.5383 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.85 | 0.1 | 0.05 | 127.5126 | 5.0768 | 2.7955 | 1.278 | 18.12 |
| Uniform | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.67 | 1.59 | 1.74 | 102.7843 | 0.1769 | 0.4969 | 1.0467 | 3.7283 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.72 | 2.64 | 2.64 | 103.5379 | 0.2888 | 0.9318 | 1.0931 | 0.5375 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.85 | 0.09 | 0.06 | 144.1911 | 6.2869 | 4.0687 | 1.4452 | 16.8963 |
| Uniform | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.97 | 0.93 | 2.1 | 110.8254 | 0.6286 | 0.6181 | 1.1286 | 3.6931 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.06 | 2.65 | 2.29 | 95.7271 | 0.2194 | 0.2674 | 1.0106 | 0.5407 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.82 | 0.1 | 0.08 | 331.6796 | 21.1901 | 12.9211 | 3.3243 | 21.184 |
| Uniform | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.52 | 0.92 | 1.56 | 98.2089 | 0.2437 | 0.0874 | 1.0001 | 3.6764 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.13 | 2.46 | 2.41 | 180.3659 | 22.4699 | 31.6649 | 1.9042 | 0.5378 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.91 | 0.05 | 0.04 | 343.3751 | 4.051 | 3.3732 | 3.4415 | 7.7154 |
| Uniform | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.06 | 0.22 | 0.72 | 324.9217 | 3.709 | 1.7629 | 3.3088 | 3.6848 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.05 | 2.38 | 2.57 | 288.7222 | 2.8405 | 4.2163 | 3.0481 | 0.5379 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.89 | 0.05 | 0.06 | 343.9546 | 2.9387 | 1.0895 | 3.4473 | 12.3819 |
| Uniform | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.52 | 0.39 | 0.09 | 339.7812 | 2.2066 | 1.011 | 3.4602 | 3.6663 |
| Wald | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.75 | 2.58 | 2.67 | 2.6863 | 0.0057 | 0.1597 | 1.0 | 0.5589 |
| Wald | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.83 | 0.07 | 0.1 | 6.314 | 0.0221 | 0.949 | 1.0 | 20.1986 |
| Wald | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.14 | 0.08 | 2.78 | 2.7897 | 0.0202 | 0.1448 | 1.0 | 13.0243 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.69 | 2.67 | 2.64 | 2.7279 | 0.0118 | 0.1669 | 1.0155 | 0.5523 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.79 | 0.1 | 0.11 | 6.4483 | 0.0573 | 0.9038 | 1.0213 | 22.8327 |
| Wald | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.12 | 0.13 | 2.75 | 2.8483 | 0.0271 | 0.1421 | 1.021 | 12.8494 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.7 | 2.7 | 2.6 | 2.8024 | 0.0184 | 0.1632 | 1.0432 | 0.5527 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.82 | 0.07 | 0.11 | 6.6785 | 0.072 | 0.895 | 1.0577 | 21.626 |
| Wald | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.91 | 0.14 | 3.95 | 2.7489 | 0.0397 | 0.0906 | 0.9854 | 16.0572 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.6 | 2.76 | 2.64 | 2.9134 | 0.0267 | 0.1524 | 1.0846 | 0.5559 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.84 | 0.05 | 0.11 | 6.9198 | 0.0927 | 0.886 | 1.096 | 19.8147 |
| Wald | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.61 | 0.14 | 4.25 | 2.8434 | 0.0504 | 0.052 | 1.0193 | 6.6301 |
| Wald | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.72 | 2.7 | 2.58 | 2.8888 | 0.0076 | 0.1495 | 1.0754 | 0.5525 |
| Wald | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.11 | 0.08 | 9.5763 | 0.6019 | 0.8114 | 1.5167 | 19.8831 |
| Wald | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.73 | 0.59 | 2.68 | 2.9507 | 0.0159 | 0.1279 | 1.0577 | 15.8708 |
| Wald | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.17 | 2.39 | 2.44 | 6.0107 | 0.6753 | 0.1012 | 2.2376 | 0.5624 |
| Wald | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.88 | 0.05 | 0.07 | 9.8232 | 0.1024 | 0.6919 | 1.5558 | 13.7229 |
| Wald | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.32 | 1.69 | 0.99 | 7.3203 | 0.0042 | 0.0445 | 2.6241 | 3.6957 |
| Wald | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.0 | 2.38 | 2.62 | 7.3838 | 0.0718 | 0.0882 | 2.7487 | 0.5576 |
| Wald | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.89 | 0.05 | 0.06 | 9.8369 | 0.0728 | 0.6857 | 1.558 | 10.928 |
| Wald | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.39 | 0.39 | 0.22 | 8.5866 | 0.0558 | 0.0255 | 3.078 | 3.7005 |
| Gamma | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.77 | 2.55 | 2.68 | 10.4827 | 0.0536 | 0.2983 | 1.0 | 0.5626 |
| Gamma | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.79 | 0.14 | 0.07 | 25.1459 | 0.0907 | 4.4975 | 1.0 | 27.7862 |
| Gamma | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.22 | 1.04 | 2.74 | 10.5828 | 0.0419 | 0.164 | 1.0 | 6.8008 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.65 | 2.69 | 2.66 | 10.5447 | 0.0548 | 0.3044 | 1.0059 | 0.5626 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.12 | 0.07 | 25.5678 | 0.2778 | 4.3973 | 1.0168 | 26.3235 |
| Gamma | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.21 | 2.13 | 2.66 | 10.6026 | 0.0336 | 0.1777 | 1.0019 | 11.4953 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.54 | 2.79 | 2.67 | 10.7486 | 0.0677 | 0.2941 | 1.0254 | 0.5641 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.8 | 0.13 | 0.07 | 26.1242 | 0.5368 | 4.2977 | 1.0389 | 27.6273 |
| Gamma | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.21 | 2.18 | 2.61 | 10.8851 | 0.1138 | 0.183 | 1.0286 | 30.4898 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.6 | 2.72 | 2.68 | 11.1904 | 0.115 | 0.3082 | 1.0675 | 0.56 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.76 | 0.16 | 0.08 | 26.7549 | 0.7675 | 4.1831 | 1.064 | 28.2186 |
| Gamma | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.05 | 0.68 | 2.27 | 12.2871 | 0.1843 | 0.2381 | 1.161 | 20.6119 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.86 | 2.64 | 2.5 | 11.1425 | 0.056 | 0.2641 | 1.0629 | 0.5675 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.12 | 0.07 | 37.8468 | 2.2663 | 3.0101 | 1.5051 | 48.6116 |
| Gamma | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.56 | 1.22 | 3.22 | 10.6682 | 0.0508 | 0.1897 | 1.0081 | 13.7176 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.18 | 2.4 | 2.42 | 22.7138 | 2.4584 | 0.4612 | 2.1668 | 0.583 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.91 | 0.05 | 0.04 | 38.8484 | 0.4058 | 2.4938 | 1.5449 | 9.5488 |
| Gamma | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.55 | 1.69 | 0.76 | 28.3631 | 0.0163 | 0.1726 | 2.6801 | 3.716 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.06 | 2.38 | 2.56 | 28.3695 | 0.2781 | 0.3863 | 2.7063 | 0.5665 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.91 | 0.05 | 0.04 | 38.9155 | 0.282 | 2.4172 | 1.5476 | 7.8424 |
| Gamma | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.5 | 0.39 | 0.11 | 33.2716 | 0.2163 | 0.099 | 3.1439 | 3.7168 |
| Normal | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.82 | 2.7 | 2.48 | 3.9006 | 0.0579 | 0.07 | 1.0 | 0.5707 |
| Normal | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.08 | 0.11 | 7.1962 | 0.2971 | 0.3308 | 1.0 | 12.4763 |
| Normal | Scenario A (Clean) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.49 | 0.52 | 2.99 | 4.5058 | 0.0679 | 0.0345 | 1.0 | 3.5715 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.82 | 2.7 | 2.48 | 4.2919 | 0.0637 | 0.077 | 1.1003 | 0.5623 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.08 | 0.11 | 7.9184 | 0.327 | 0.3633 | 1.1004 | 12.4902 |
| Normal | Scenario B1 (GAWN Noise 0.1sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.49 | 0.52 | 2.99 | 4.958 | 0.0747 | 0.0379 | 1.1004 | 3.814 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.82 | 2.7 | 2.48 | 4.6833 | 0.0695 | 0.0841 | 1.2007 | 0.5658 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.08 | 0.11 | 8.6405 | 0.3568 | 0.3964 | 1.2007 | 12.5633 |
| Normal | Scenario B2 (GAWN Noise 0.2sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.49 | 0.52 | 2.99 | 5.4102 | 0.0815 | 0.0414 | 1.2007 | 3.8366 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.82 | 2.7 | 2.48 | 5.0747 | 0.0753 | 0.0911 | 1.301 | 0.5646 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.81 | 0.08 | 0.11 | 9.3626 | 0.3866 | 0.4295 | 1.301 | 12.551 |
| Normal | Scenario B3 (GAWN Noise 0.3sigma) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 96.49 | 0.52 | 2.99 | 5.8623 | 0.0883 | 0.0448 | 1.3011 | 3.8385 |
| Normal | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 94.89 | 2.71 | 2.4 | 4.0888 | 0.0729 | 0.0593 | 1.0483 | 0.5657 |
| Normal | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.82 | 0.1 | 0.08 | 11.5931 | 0.626 | 0.4476 | 1.611 | 21.3016 |
| Normal | Scenario C1 (Impulse Spikes 1%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 95.53 | 1.01 | 3.46 | 4.5075 | 0.0679 | 0.0178 | 1.0004 | 3.5525 |
| Normal | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.2 | 2.4 | 2.4 | 7.3357 | 0.3749 | 0.6474 | 1.8807 | 0.5671 |
| Normal | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.91 | 0.05 | 0.04 | 11.9794 | 0.1413 | 0.1177 | 1.6647 | 7.7657 |
| Normal | Scenario C2 (Impulse Spikes 5%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 97.59 | 1.69 | 0.72 | 10.1053 | 0.0057 | 0.0615 | 2.2427 | 3.6828 |
| Normal | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Traditional Offline | True | 95.05 | 2.38 | 2.57 | 10.0727 | 0.0991 | 0.1471 | 2.5824 | 0.5819 |
| Normal | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Cumulative Online | False | 99.89 | 0.05 | 0.06 | 11.9991 | 0.1021 | 0.038 | 1.6674 | 12.7634 |
| Normal | Scenario C3 (Impulse Spikes 10%) | One-Step-Ahead Pre-Sequential | 100 | 0.05 | 95.0 | 2.5 | Proposed RBULT | True | 99.52 | 0.39 | 0.09 | 11.855 | 0.0771 | 0.0352 | 2.631 | 3.6721 |

---

## Overall Aggregated Comparative Summary Across All Distributions & Protocols

| Eval_Mode | Noise_Scenario | Method | Empirical_Coverage_Pct | Left_FAR_Pct | Right_FAR_Pct | Mean_Interval_Width | Sigma_L_Stability | Noise_Sensitivity_Ratio_NSR | Latency_per_Chunk_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| In-Sample Adaptation | Scenario A (Clean) | Cumulative Online | 100.0 | 0.0 | 0.0 | 30.01 | 0.11 | 1.0 | 29.11 |
| In-Sample Adaptation | Scenario A (Clean) | Proposed RBULT | 98.44 | 0.35 | 1.22 | 25.3 | 0.03 | 1.0 | 15.99 |
| In-Sample Adaptation | Scenario A (Clean) | Traditional Offline | 96.92 | 1.55 | 1.53 | 24.42 | 0.05 | 1.0 | 0.58 |
| In-Sample Adaptation | Scenario B1 (GAWN Noise 0.1sigma) | Cumulative Online | 100.0 | 0.0 | 0.0 | 32.95 | 0.74 | 1.06 | 29.99 |
| In-Sample Adaptation | Scenario B1 (GAWN Noise 0.1sigma) | Proposed RBULT | 98.54 | 0.36 | 1.1 | 26.9 | 0.11 | 1.07 | 16.8 |
| In-Sample Adaptation | Scenario B1 (GAWN Noise 0.1sigma) | Traditional Offline | 96.89 | 1.59 | 1.52 | 25.13 | 0.08 | 1.03 | 0.57 |
| In-Sample Adaptation | Scenario B2 (GAWN Noise 0.2sigma) | Cumulative Online | 100.0 | 0.0 | 0.0 | 36.36 | 1.16 | 1.13 | 28.49 |
| In-Sample Adaptation | Scenario B2 (GAWN Noise 0.2sigma) | Proposed RBULT | 98.49 | 0.39 | 1.12 | 29.03 | 0.15 | 1.12 | 17.21 |
| In-Sample Adaptation | Scenario B2 (GAWN Noise 0.2sigma) | Traditional Offline | 96.85 | 1.61 | 1.54 | 26.43 | 0.09 | 1.08 | 0.57 |
| In-Sample Adaptation | Scenario B3 (GAWN Noise 0.3sigma) | Cumulative Online | 100.0 | 0.0 | 0.0 | 40.11 | 1.42 | 1.2 | 29.1 |
| In-Sample Adaptation | Scenario B3 (GAWN Noise 0.3sigma) | Proposed RBULT | 98.5 | 0.3 | 1.2 | 31.77 | 0.25 | 1.18 | 15.8 |
| In-Sample Adaptation | Scenario B3 (GAWN Noise 0.3sigma) | Traditional Offline | 96.82 | 1.63 | 1.55 | 28.05 | 0.15 | 1.14 | 0.57 |
| In-Sample Adaptation | Scenario C1 (Impulse Spikes 1%) | Cumulative Online | 100.0 | 0.0 | 0.0 | 82.16 | 3.45 | 1.89 | 38.95 |
| In-Sample Adaptation | Scenario C1 (Impulse Spikes 1%) | Proposed RBULT | 98.19 | 0.64 | 1.18 | 34.5 | 1.05 | 1.34 | 15.9 |
| In-Sample Adaptation | Scenario C1 (Impulse Spikes 1%) | Traditional Offline | 96.95 | 1.59 | 1.46 | 32.21 | 3.72 | 1.24 | 0.57 |
| In-Sample Adaptation | Scenario C2 (Impulse Spikes 5%) | Cumulative Online | 100.0 | 0.0 | 0.0 | 84.26 | 0.4 | 1.93 | 23.95 |
| In-Sample Adaptation | Scenario C2 (Impulse Spikes 5%) | Proposed RBULT | 98.61 | 0.85 | 0.54 | 75.88 | 0.4 | 2.42 | 13.78 |
| In-Sample Adaptation | Scenario C2 (Impulse Spikes 5%) | Traditional Offline | 97.08 | 1.43 | 1.49 | 61.05 | 3.06 | 2.21 | 0.59 |
| In-Sample Adaptation | Scenario C3 (Impulse Spikes 10%) | Cumulative Online | 100.0 | 0.0 | 0.0 | 84.34 | 0.31 | 1.93 | 27.17 |
| In-Sample Adaptation | Scenario C3 (Impulse Spikes 10%) | Proposed RBULT | 99.52 | 0.37 | 0.11 | 81.49 | 0.0 | 2.64 | 8.12 |
| In-Sample Adaptation | Scenario C3 (Impulse Spikes 10%) | Traditional Offline | 97.02 | 1.4 | 1.58 | 74.45 | 0.41 | 2.59 | 0.58 |
| One-Step-Ahead Pre-Sequential | Scenario A (Clean) | Cumulative Online | 99.82 | 0.09 | 0.09 | 29.85 | 0.15 | 1.0 | 29.11 |
| One-Step-Ahead Pre-Sequential | Scenario A (Clean) | Proposed RBULT | 98.31 | 0.41 | 1.28 | 25.26 | 0.09 | 1.0 | 15.99 |
| One-Step-Ahead Pre-Sequential | Scenario A (Clean) | Traditional Offline | 96.84 | 1.59 | 1.58 | 24.4 | 0.06 | 1.0 | 0.58 |
| One-Step-Ahead Pre-Sequential | Scenario B1 (GAWN Noise 0.1sigma) | Cumulative Online | 99.82 | 0.09 | 0.09 | 32.73 | 0.79 | 1.06 | 29.99 |
| One-Step-Ahead Pre-Sequential | Scenario B1 (GAWN Noise 0.1sigma) | Proposed RBULT | 98.39 | 0.43 | 1.17 | 26.83 | 0.19 | 1.07 | 16.8 |
| One-Step-Ahead Pre-Sequential | Scenario B1 (GAWN Noise 0.1sigma) | Traditional Offline | 96.8 | 1.63 | 1.57 | 25.11 | 0.09 | 1.03 | 0.57 |
| One-Step-Ahead Pre-Sequential | Scenario B2 (GAWN Noise 0.2sigma) | Cumulative Online | 99.83 | 0.09 | 0.08 | 36.08 | 1.24 | 1.13 | 28.49 |
| One-Step-Ahead Pre-Sequential | Scenario B2 (GAWN Noise 0.2sigma) | Proposed RBULT | 98.34 | 0.46 | 1.2 | 28.92 | 0.28 | 1.12 | 17.21 |
| One-Step-Ahead Pre-Sequential | Scenario B2 (GAWN Noise 0.2sigma) | Traditional Offline | 96.76 | 1.65 | 1.59 | 26.4 | 0.1 | 1.08 | 0.57 |
| One-Step-Ahead Pre-Sequential | Scenario B3 (GAWN Noise 0.3sigma) | Cumulative Online | 99.82 | 0.1 | 0.08 | 39.77 | 1.55 | 1.2 | 29.1 |
| One-Step-Ahead Pre-Sequential | Scenario B3 (GAWN Noise 0.3sigma) | Proposed RBULT | 98.36 | 0.37 | 1.27 | 31.62 | 0.46 | 1.18 | 15.8 |
| One-Step-Ahead Pre-Sequential | Scenario B3 (GAWN Noise 0.3sigma) | Traditional Offline | 96.74 | 1.67 | 1.59 | 28.01 | 0.15 | 1.14 | 0.57 |
| One-Step-Ahead Pre-Sequential | Scenario C1 (Impulse Spikes 1%) | Cumulative Online | 99.81 | 0.11 | 0.08 | 81.07 | 5.55 | 1.88 | 38.95 |
| One-Step-Ahead Pre-Sequential | Scenario C1 (Impulse Spikes 1%) | Proposed RBULT | 98.08 | 0.7 | 1.23 | 34.25 | 1.47 | 1.33 | 15.9 |
| One-Step-Ahead Pre-Sequential | Scenario C1 (Impulse Spikes 1%) | Traditional Offline | 96.89 | 1.63 | 1.48 | 32.26 | 3.73 | 1.24 | 0.57 |
| One-Step-Ahead Pre-Sequential | Scenario C2 (Impulse Spikes 5%) | Cumulative Online | 99.87 | 0.07 | 0.07 | 83.92 | 1.25 | 1.94 | 23.95 |
| One-Step-Ahead Pre-Sequential | Scenario C2 (Impulse Spikes 5%) | Proposed RBULT | 98.56 | 0.88 | 0.56 | 75.77 | 0.98 | 2.42 | 13.78 |
| One-Step-Ahead Pre-Sequential | Scenario C2 (Impulse Spikes 5%) | Traditional Offline | 97.06 | 1.45 | 1.49 | 61.24 | 3.18 | 2.22 | 0.59 |
| One-Step-Ahead Pre-Sequential | Scenario C3 (Impulse Spikes 10%) | Cumulative Online | 99.86 | 0.07 | 0.07 | 84.16 | 0.58 | 1.94 | 27.17 |
| One-Step-Ahead Pre-Sequential | Scenario C3 (Impulse Spikes 10%) | Proposed RBULT | 99.44 | 0.41 | 0.15 | 81.39 | 0.34 | 2.65 | 8.12 |
| One-Step-Ahead Pre-Sequential | Scenario C3 (Impulse Spikes 10%) | Traditional Offline | 96.99 | 1.42 | 1.59 | 74.5 | 0.45 | 2.6 | 0.58 |