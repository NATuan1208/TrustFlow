## Table 1: Trust Classification — Model Comparison

Dataset: Twitter-Human-Bot (N=37,438), test split 20%, stratified, seed=42
Evaluation: Clean held-out test set (early stopping used separate validation split)

| Model | ROC-AUC | PR-AUC | Accuracy | F1 (weighted) |
|---|---|---|---|---|
| LogisticRegression | 0.8559 | 0.6914 | 0.7941 | 0.7987 |
| RandomForest | 0.9373 | 0.9043 | 0.8821 | 0.8799 |
| XGBoost | 0.9385 | 0.9063 | 0.8861 | 0.8843 |
| LightGBM + Optuna (ours) | **0.9429** | **0.9125** | **0.8866** | **0.8848** |

Note: PR-AUC reported due to class imbalance (bot rate: 33.19%).
Bold = best per column. Hyperparameters from 50-trial Bayesian optimization (Optuna).
