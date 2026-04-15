## Table 3: Diversity Paradox - Ensemble Performance Ablation

| Model | Condition | ROC-AUC | Pred. Correlation |
|---|---|---|---|
| XGBoost | Baseline (default) | 0.9370 | - |
| LightGBM | Baseline (default) | 0.9413 | - |
| Ensemble (soft vote) | Baseline | 0.9411 | 0.9775 (low) |
| XGBoost | Optuna-tuned | 0.9721 | - |
| LightGBM | Optuna-tuned | 0.9653 | - |
| Ensemble (soft vote) | Optuna-tuned | 0.9698 | 0.9843 (high) |

Observation: Individual Optuna tuning changes each model (XGBoost: +0.0351 AUC, LightGBM: +0.0240 AUC), while ensemble changes +0.0287 AUC with diversity loss +0.0068 correlation. Meta-learner LightGBM weight reported previously: -5.84.
