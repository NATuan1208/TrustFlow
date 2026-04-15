# Ingestion Layer (C1)

Implements source connectors and ingestion workers for social platform data.

Paper mapping:
- Supports Section III (Hybrid Lambda hot/cold path ingestion).
- Local physical scraping node is external and not containerized in this repo.

Key modules:
- `sources/`: platform connectors and crawlers
- `consumers/`: ingestion workers and message handling
- `batch_ingest.py`, `daily_updater.py`: scheduled update entry points
