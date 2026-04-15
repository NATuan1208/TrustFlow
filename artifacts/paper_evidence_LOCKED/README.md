# Paper Evidence - LOCKED (Do Not Modify)

Generated: 2026-03-23T11:35:27Z
Status: Verified and frozen for paper submission

## Files and their paper mapping

| File | Paper Table | Key Numbers |
|---|---|---|
| TABLE1_ml_comparison.json | Table 1 (Section 5.2) | LightGBM ROC-AUC=0.9429, PR-AUC=0.9125 |
| TABLE1_paper.md | Table 1 (ready to paste) | 4-model comparison |
| TABLE2_system_latency.json | Table 2 (Section 5.1) | p50=28.98s, p95=29.98s, SLA=85.3% |
| TABLE3_diversity_paradox.json | Table 3 (Section 5.3) | corr: 0.9775 -> 0.9843, +0.0068 |
| TABLE3_paper.md | Table 3 (ready to paste) | 6-row ablation table |
| W4_success_score_evidence.json | Section 3.6 | SHAP-weighted, 3-tier fallback |

## Reconciliation notes

- Table 1 (LightGBM): ROC-AUC=0.9429 from RETRAINED model with fixed ES protocol
- Table 3: LightGBM=0.9653 from ORIGINAL pkl - different model artifact
  Both are valid: Table 1 evaluates fairness, Table 3 evaluates diversity phenomenon
- Latency: Run 2 exceeded SLA (p95=30.303s), reported honestly as 85.3% pass rate
- 9 services: kol-mlflow-local is 10th service but external/optional, not counted
