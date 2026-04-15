# Streaming Layer (C1)

Spark Structured Streaming jobs for near-real-time scoring and ranking.

Paper mapping:
- Implements the low-latency hot path discussed in Section III-C.
- Uses Redis as both streaming state target and online feature/result store.

Key path:
- `spark_jobs/trending_stream.py` (V2 formula used in paper runtime profile)
