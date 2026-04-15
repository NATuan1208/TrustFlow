## Table: Spark Worker Scalability Analysis

| Metric | 1 Worker (baseline) | 2 Workers | Improvement |
|--------|---------------------|-----------|-------------|
| p50 Latency (s) | 34.962 +- 1.059 | 34.928 +- 1.662 | -0.034s (0.1%) |
| p95 Latency (s) | 53.642 +- 3.145 | 53.761 +- 3.328 | +0.119s (-0.2%) |
| SLA Pass Rate (%) | 28.0 +- 10.6 | 29.3 +- 9.2 | +1.3pp |
| Throughput (ev/s) | 80 | 80 | - |

*3 steady-state runs x 60s, warm-up excluded. SLA threshold: 30s.*

**Scaling observation:** sublinear - doubling worker count changed p95 latency by -0.2%.
