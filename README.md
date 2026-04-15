# TRUSTFLOW

Official source code companion for the TRUSTFLOW paper (under review):

**TRUSTFLOW: A Real-Time Hybrid Lambda Architecture for Multi-Dimensional KOL Trustworthiness Evaluation on Anti-Bot Social Platforms**

Authors: Nguyen Anh Tuan, Phan Thi Xuan Tien  
Supervisor: Dr. Ha Minh Tan

## Contributions

### C1. Hybrid Lambda Architecture (9 services)
- Redpanda, Spark Structured Streaming, Redis, FastAPI, MinIO, Trino, Grafana, PostgreSQL, and local physical scraping cluster.
- Real-time pipeline with dual-role Redis (online feature store + streaming state store).
- Reported latency (paper-locked): p50 = 28.98s, p95 = 29.98s, SLA pass = 85.3%.

### C2. Platform-Agnostic ML Pipeline
- 29 behavioral features across 7 semantic categories.
- LightGBM + Optuna final results (paper-locked):
  - ROC-AUC = 0.9429
  - PR-AUC = 0.9125
  - F1 = 0.8848
- TikTok pilot operability: 57 KOLs, 100% system operability.

### C3. Diversity-Performance Threshold
- Ensemble gain exceeds diversity loss only when individual model gains are sufficiently large.
- Diversity correlation shift (paper-locked): 0.9775 -> 0.9843.

## Quick Start (5 minutes)

### 1) Start full stack
```bash
make up
```

### 2) Validate running services
```bash
make ps
```

### 3) Reproduce paper evidence
```bash
make reproduce-table1
make reproduce-table2
make reproduce-table3
make reproduce-figure2
```

## Paper Evidence Map

- Table I/ML comparison + locked metrics:
  - `artifacts/paper_evidence_LOCKED/TABLE1_ml_comparison.json`
  - `artifacts/paper_evidence_LOCKED/TABLE1_paper.md`
- Table II/system latency:
  - `artifacts/paper_evidence_LOCKED/TABLE2_system_latency.json`
- Table III/diversity threshold:
  - `artifacts/paper_evidence_LOCKED/TABLE3_diversity_paradox.json`
  - `artifacts/paper_evidence_LOCKED/TABLE3_paper.md`
- McNemar significance chain:
  - `artifacts/paper_evidence_LOCKED/MCNEMAR_results.json`
- Figure 1 architecture diagram source:
  - `artifacts/figures/figure1_architecture.mmd`
- Figure 2 SHAP:
  - `artifacts/evidence/U3_shap/fig_shap_importance.png`

## Reproducibility Scripts

- Table I McNemar significance tests: `scripts/run_mcnemar_table1.py`
- Latency summary report: `scripts/generate_scalability_report.py`
- Diversity threshold (Condition C / W5-v2): `scripts/reproduce_table3_w5_v2.py`
- SHAP figure generation: `scripts/reproduce_figure2_shap.py`

## Dataset Policy

This repository does not include:
- Cresci-2017 raw CSV files
- TikTok scraped private/raw profiles
- Any credentials or private tokens

Use public Cresci-2017 sources and your own compliant data collection pipeline.

## Citation (BibTeX)

```bibtex
@misc{trustflow2026,
  title={TRUSTFLOW: A Real-Time Hybrid Lambda Architecture for Multi-Dimensional KOL Trustworthiness Evaluation on Anti-Bot Social Platforms},
  author={Nguyen, Anh Tuan and Phan, Thi Xuan Tien and Ha, Minh Tan},
  note={Under review},
  year={2026},
  month={August}
}
```
