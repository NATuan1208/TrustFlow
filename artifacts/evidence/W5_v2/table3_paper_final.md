## Table 3: Diversity Paradox - Ensemble Performance Ablation

| Model | Condition | ROC-AUC | Pred. Correlation |
|---|---|---|---|
| XGBoost | Baseline (default) | 0.9370 | - |
| LightGBM | Baseline (default) | 0.9413 | - |
| Ensemble (soft vote) | Baseline | 0.9411 | 0.9775 (low) |
| XGBoost | Optuna-tuned | 0.9721 | - |
| LightGBM | Optuna-tuned | 0.9653 | - |
| Ensemble (soft vote) | Optuna-tuned | 0.9698 | 0.9843 (high) |

Observation: Optuna tuning improved individual models (+0.0351 XGBoost, +0.0240 LightGBM AUC) while increasing pairwise prediction correlation from 0.9775 to 0.9843 (+0.0068). Ensemble performance increased by +0.0287 AUC. Individual gains dominate diversity loss at this optimization scale, suggesting a performance threshold for the paradox.
