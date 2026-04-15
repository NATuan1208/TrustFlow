# Batch Layer (C1, C2)

ETL and feature preparation for cold-path processing and model inputs.

Paper mapping:
- Section III (Lambda architecture cold path)
- Section IV (feature generation pipeline)

Key submodules:
- `etl/`: bronze/silver/gold transformations
- `feature_store/feature_engineering.py`: feature materialization utilities
