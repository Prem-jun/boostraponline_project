# Full SPC Benchmark Results: MetroPT-3 Air Compressor Dataset

| Evaluation Metric | Baseline Shewhart Chart | Baseline EWMA Chart | Baseline Full-History Bootstrap | Proposed RBULT-SPC | Advantage / Key Discussion |
|---|---|---|---|---|---|
| **Overall Coverage Rate (%)** | 77.68% | 51.01% | 98.76% | **99.86%** | Non-Gaussian Adaptive Bounds |
| **Sample-level FAR (%)** | 22.32% | 48.99% | 1.24% | **0.14%** | Controlled near Bonferroni $\alpha_{dim}$ |
| **Chunk-level FAR (%)** | 99.46% | 100.00% | 8.23% | **2.29%** | Low Batch False Alarm Rate |
| **ARL0 (In-Control Run Length)** | 0.01 | 0.00 | 11.06 | **41.37** | Boundary Stability |
| **ARL1 (Detection Delay)** | 1.00 | 1.00 | 1.55 | **7.00** | Fast Failure Response |
| **Peak Memory Footprint (KB)** | 0.35 KB | 0.70 KB | 90932.70 KB | **0.70 KB** | **Constant $O(D)$ RAM Footprint** |
| **Avg Latency per Chunk (ms)** | 0.1137 ms | 1.3124 ms | 152.3403 ms | **15.1581 ms** | Low Latency Stream Processing |
