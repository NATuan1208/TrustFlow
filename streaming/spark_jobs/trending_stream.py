#!/usr/bin/env python3
"""
Trending Stream V2 (paper-locked runtime contract).

Contract:
- Formula: S = 50 + 50 * tanh(v + 0.3m)
- Redis key: trending:{platform}:{kol_id}
- Redis metadata fields: velocity_growth_v, mean_growth_last3_m, trending_formula_version

State strategy:
- Keep per-KOL state in Redis key: trending_state:{platform}:{kol_id}
- v is computed from total_engagement delta against previous window
- m is mean of last 3 v values including current v
"""

import argparse
import logging
import math
import os
from datetime import datetime
from typing import Dict, List, Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col,
    coalesce,
    count,
    from_json,
    lit,
    sum as spark_sum,
    window,
)
from pyspark.sql.types import LongType, StringType, StructField, StructType

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("TrendingStreamV2")


class Config:
    KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092")
    KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "kol.videos.raw")

    REDIS_HOST = os.getenv("REDIS_HOST", "redis")
    REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB = int(os.getenv("REDIS_DB", "0"))
    REDIS_TTL_SECONDS = int(os.getenv("REDIS_TTL_SECONDS", "3600"))

    CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/tmp/spark_checkpoints/trending_v2")
    TRIGGER_INTERVAL = os.getenv("TRIGGER_INTERVAL", "30 seconds")
    WATERMARK_DELAY = os.getenv("WATERMARK_DELAY", "5 minutes")
    WINDOW_SIZE = os.getenv("WINDOW_SIZE", "5 minutes")
    SLIDE_INTERVAL = os.getenv("SLIDE_INTERVAL", "1 minute")

    TRENDING_FORMULA_VERSION = "v1_tanh_2026"


VIDEO_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), True),
        StructField("event_time", StringType(), True),
        StructField("platform", StringType(), True),
        StructField("username", StringType(), True),
        StructField("video_id", StringType(), True),
        StructField("video_views", LongType(), True),
        StructField("video_likes", LongType(), True),
        StructField("video_comments", LongType(), True),
        StructField("video_shares", LongType(), True),
        StructField("view_count", LongType(), True),
        StructField("like_count", LongType(), True),
        StructField("comment_count", LongType(), True),
        StructField("share_count", LongType(), True),
    ]
)


def _safe_float(value: Optional[str], default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except Exception:
        return default


def _safe_int(value: Optional[str], default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except Exception:
        return default


def _label(score: float) -> str:
    if score >= 80:
        return "Viral"
    if score >= 60:
        return "Hot"
    if score >= 40:
        return "Warm"
    if score >= 25:
        return "Normal"
    return "Cold"


def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _compute_velocity(current_total: int, prev_total: int) -> float:
    if prev_total <= 0:
        return 0.0
    return (current_total - prev_total) / max(float(prev_total), 1.0)


def _compute_score(v: float, m: float) -> float:
    raw = v + 0.3 * m
    score = 50.0 + 50.0 * math.tanh(raw)
    return max(0.0, min(100.0, score))


def write_batch_to_redis(batch_df: DataFrame, batch_id: int) -> None:
    import redis

    rows = batch_df.collect()
    if not rows:
        logger.info("Batch %s: no rows", batch_id)
        return

    client = redis.Redis(
        host=Config.REDIS_HOST,
        port=Config.REDIS_PORT,
        db=Config.REDIS_DB,
        decode_responses=True,
    )
    pipe = client.pipeline()

    # Keep rows deterministic inside each batch.
    ordered_rows = sorted(
        rows,
        key=lambda r: (str(r["platform"] or "tiktok"), str(r["kol_id"]), str(r["window_end"])),
    )

    updated = 0
    for row in ordered_rows:
        platform = row["platform"] or "tiktok"
        kol_id = row["kol_id"]
        if not kol_id:
            continue

        total_engagement = int(row["total_engagement"] or 0)
        event_count = int(row["event_count"] or 0)

        state_key = f"trending_state:{platform}:{kol_id}"
        previous_state: Dict[str, str] = client.hgetall(state_key)

        prev_total = _safe_int(previous_state.get("prev_total_engagement"), 0)
        prev_v1 = _safe_float(previous_state.get("last_v_1"), 0.0)
        prev_v2 = _safe_float(previous_state.get("last_v_2"), 0.0)

        v = _compute_velocity(total_engagement, prev_total)

        m_candidates = [v]
        if previous_state:
            m_candidates.append(prev_v1)
            m_candidates.append(prev_v2)
        m = _mean(m_candidates)

        score = _compute_score(v, m)
        trend_label = _label(score)
        velocity = float(total_engagement) / 5.0

        now_iso = datetime.utcnow().isoformat()

        trending_key = f"trending:{platform}:{kol_id}"
        ranking_key = f"ranking:{platform}:trending"

        pipe.hset(
            trending_key,
            mapping={
                "kol_id": str(kol_id),
                "platform": str(platform),
                "trending_score": f"{score:.6f}",
                "trending_label": trend_label,
                "velocity": f"{velocity:.6f}",
                "momentum": f"{v:.6f}",
                "velocity_growth_v": f"{v:.6f}",
                "mean_growth_last3_m": f"{m:.6f}",
                "trending_formula_version": Config.TRENDING_FORMULA_VERSION,
                "event_count": str(event_count),
                "total_engagement": str(total_engagement),
                "window_end": str(row["window_end"]),
                "updated_at": now_iso,
            },
        )
        pipe.expire(trending_key, Config.REDIS_TTL_SECONDS)
        pipe.zadd(ranking_key, {str(kol_id): score})

        # Legacy compatibility key for existing dashboards.
        legacy_key = f"streaming_scores:{kol_id}"
        pipe.hset(
            legacy_key,
            mapping={
                "username": str(kol_id),
                "platform": str(platform),
                "score": f"{score:.6f}",
                "trending_score": f"{score:.6f}",
                "label": trend_label,
                "updated_at": now_iso,
            },
        )
        pipe.expire(legacy_key, Config.REDIS_TTL_SECONDS)

        # Update rolling state.
        pipe.hset(
            state_key,
            mapping={
                "prev_total_engagement": str(total_engagement),
                "last_v_1": f"{v:.6f}",
                "last_v_2": f"{prev_v1:.6f}",
                "updated_at": now_iso,
            },
        )
        pipe.expire(state_key, Config.REDIS_TTL_SECONDS)

        updated += 1

    pipe.execute()
    client.close()
    logger.info("Batch %s: updated %s KOL keys", batch_id, updated)


def create_spark_session(local: bool) -> SparkSession:
    builder = (
        SparkSession.builder.appName("KOL-Trending-Stream-V2")
        .config("spark.sql.streaming.checkpointLocation", Config.CHECKPOINT_DIR)
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
    )
    if local:
        builder = builder.master("local[*]")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def run(local: bool) -> None:
    spark = create_spark_session(local)

    kafka_raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", Config.KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", Config.KAFKA_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        kafka_raw.selectExpr("CAST(value AS STRING) AS json_str", "timestamp AS kafka_ts")
        .select(from_json(col("json_str"), VIDEO_SCHEMA).alias("data"), col("kafka_ts"))
        .select(
            col("data.username").alias("kol_id"),
            col("data.platform").alias("platform"),
            coalesce(col("data.video_likes"), col("data.like_count"), lit(0)).alias("likes"),
            coalesce(col("data.video_comments"), col("data.comment_count"), lit(0)).alias("comments"),
            coalesce(col("data.video_shares"), col("data.share_count"), lit(0)).alias("shares"),
            col("kafka_ts"),
        )
        .filter(col("kol_id").isNotNull())
        .withColumn("engagement", col("likes") + col("comments") + col("shares"))
    )

    aggregated = (
        parsed.withWatermark("kafka_ts", Config.WATERMARK_DELAY)
        .groupBy(
            window(col("kafka_ts"), Config.WINDOW_SIZE, Config.SLIDE_INTERVAL),
            col("platform"),
            col("kol_id"),
        )
        .agg(
            count("*").alias("event_count"),
            spark_sum("engagement").alias("total_engagement"),
        )
        .select(
            col("platform"),
            col("kol_id"),
            col("event_count"),
            col("total_engagement"),
            col("window.end").alias("window_end"),
        )
    )

    query = (
        aggregated.writeStream.outputMode("update")
        .foreachBatch(write_batch_to_redis)
        .trigger(processingTime=Config.TRIGGER_INTERVAL)
        .start()
    )

    logger.info("Trending stream v2 started: topic=%s redis=%s:%s", Config.KAFKA_TOPIC, Config.REDIS_HOST, Config.REDIS_PORT)
    query.awaitTermination()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trending stream v2")
    parser.add_argument("--mode", choices=["local", "cluster"], default="local")
    args = parser.parse_args()
    run(local=(args.mode == "local"))


if __name__ == "__main__":
    main()
