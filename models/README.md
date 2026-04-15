# Models (C2, C3)

Model training, evaluation, and registry logic.

Paper mapping:
- C2: platform-agnostic trust modeling with 29 features
- C3: diversity-performance threshold analysis support

Included:
- `trust/`: trust model training/evaluation scripts (LightGBM/XGBoost baselines)
- `trending/`: trending score logic
- `registry/`: model metadata/version helpers
- `artifacts/trust/`: final model binaries used for reproduction
