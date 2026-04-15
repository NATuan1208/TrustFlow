#!/usr/bin/env python3
"""
E2E load test for KOL-RT latency claim.

Goal:
- Run warm-up + repeated measured runs on Kafka -> Spark -> Redis path
- Collect per-run latency and throughput metrics
- Persist evidence artifacts (JSON + markdown summary)
"""

import argparse
import json
import math
import random
import statistics
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis
from kafka import KafkaProducer


@dataclass
class TrackedEvent:
    username: str
    sent_ts: float


@dataclass
class SendMetrics:
    total_events: int
    send_wall_seconds: float
    avg_wall_eps: float
    avg_producer_eps: float
    max_producer_eps: float


@dataclass
class RunMetrics:
    run_name: str
    latencies: List[float]
    send_metrics: SendMetrics
    observed_samples: int
    total_samples: int
    timeout_missed: int
    avg_latency: float
    p50: float
    p95: float
    p99: float
    max_latency: float
    pass_rate: float


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def percentile(values: List[float], p: float) -> float:
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return values[int(k)]
    d0 = values[f] * (c - k)
    d1 = values[c] * (k - f)
    return d0 + d1


def safe_mean(values: List[float]) -> float:
    if not values:
        return math.nan
    return statistics.mean(values)


def safe_stdev(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def build_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda v: v.encode("utf-8"),
        acks=1,
        linger_ms=3,
        retries=3,
        compression_type="gzip",
    )


def build_redis(host: str, port: int, db: int) -> redis.Redis:
    return redis.Redis(host=host, port=port, db=db, decode_responses=True)


def check_spark_workers(master_ui: str, min_workers: int) -> Dict[str, Any]:
    url = f"{master_ui.rstrip('/')}/json/"
    with urllib.request.urlopen(url, timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    workers = payload.get("workers", [])
    alive_workers = []
    for worker in workers:
        state = str(worker.get("state", "")).upper()
        alive_flag = bool(worker.get("alive", False))
        if state == "ALIVE" or alive_flag:
            alive_workers.append(worker)

    active_count = len(alive_workers)
    summary = {
        "spark_master_ui": master_ui,
        "spark_workers_active": active_count,
        "spark_workers_required": min_workers,
        "spark_workers": [
            {
                "id": w.get("id"),
                "host": w.get("host"),
                "port": w.get("port"),
                "cores": w.get("cores"),
                "memory": w.get("memory"),
                "state": w.get("state"),
            }
            for w in alive_workers
        ],
    }

    if active_count < min_workers:
        raise RuntimeError(
            f"Spark worker check failed: active={active_count}, required={min_workers}, ui={master_ui}"
        )

    return summary


def send_events(
    producer: KafkaProducer,
    topic: str,
    rate_eps: int,
    duration_seconds: int,
    track_sample_size: int,
) -> tuple[List[TrackedEvent], SendMetrics]:
    total = rate_eps * duration_seconds
    tracked: List[TrackedEvent] = []
    produced_durations: List[float] = []
    max_producer_eps = 0.0

    tracked_positions = set(random.sample(range(total), k=min(track_sample_size, total)))
    period = 1.0

    print(f"Start producing {total} events to {topic} at {rate_eps} eps")
    sent = 0
    wall_started = time.time()

    while sent < total:
        tick_start = time.time()
        batch = min(rate_eps, total - sent)

        for i in range(batch):
            global_index = sent + i
            username = f"latency_user_{global_index}_{uuid.uuid4().hex[:8]}"
            send_ts = time.time()

            payload = {
                "event_id": f"load-{uuid.uuid4()}",
                "event_time": now_iso(),
                "event_type": "video_metric",
                "platform": "tiktok",
                "video_id": f"video_{uuid.uuid4().hex[:10]}",
                "video_url": "https://tiktok.local/mock",
                "username": username,
                "caption": "load test payload",
                "view_count": random.randint(500, 5000),
                "like_count": random.randint(50, 500),
                "comment_count": random.randint(5, 80),
                "share_count": random.randint(1, 50),
                "video_views": random.randint(500, 5000),
                "video_likes": random.randint(50, 500),
                "video_comments": random.randint(5, 80),
                "video_shares": random.randint(1, 50),
                "sent_ts": send_ts,
            }

            producer.send(topic, key=username, value=payload)

            if global_index in tracked_positions:
                tracked.append(TrackedEvent(username=username, sent_ts=send_ts))

        producer.flush()
        produced_elapsed = max(time.time() - tick_start, 1e-9)
        produced_durations.append(produced_elapsed)
        current_eps = batch / produced_elapsed
        if current_eps > max_producer_eps:
            max_producer_eps = current_eps
        sent += batch

        elapsed = time.time() - tick_start
        if elapsed < period and sent < total:
            time.sleep(period - elapsed)

        if sent % (rate_eps * 5) == 0 or sent == total:
            print(f"Produced {sent}/{total} events")

    send_wall_seconds = max(time.time() - wall_started, 1e-9)
    produced_seconds = max(sum(produced_durations), 1e-9)
    avg_wall_eps = total / send_wall_seconds
    avg_producer_eps = total / produced_seconds

    metrics = SendMetrics(
        total_events=total,
        send_wall_seconds=send_wall_seconds,
        avg_wall_eps=avg_wall_eps,
        avg_producer_eps=avg_producer_eps,
        max_producer_eps=max_producer_eps,
    )

    print("=== Throughput Summary (producer) ===")
    print(f"target_eps={rate_eps}")
    print(f"total_events={metrics.total_events}")
    print(f"send_wall_seconds={metrics.send_wall_seconds:.3f}")
    print(f"avg_wall_eps={metrics.avg_wall_eps:.2f}")
    print(f"avg_producer_eps={metrics.avg_producer_eps:.2f}")
    print(f"max_producer_eps={metrics.max_producer_eps:.2f}")

    return tracked, metrics


def wait_for_redis_updates(
    redis_client: redis.Redis,
    tracked: List[TrackedEvent],
    timeout_seconds: int,
    poll_interval: float,
    sla_seconds: float,
    redis_key_template: str,
    quiet: bool = False,
) -> tuple[List[float], int]:
    deadlines = time.time() + timeout_seconds
    pending: Dict[str, float] = {t.username: t.sent_ts for t in tracked}
    latencies: List[float] = []

    while pending and time.time() < deadlines:
        done = []
        for username, sent_ts in pending.items():
            key = redis_key_template.format(username=username)
            if redis_client.exists(key):
                latency = time.time() - sent_ts
                latencies.append(latency)
                done.append(username)

        for username in done:
            pending.pop(username, None)

        if pending:
            time.sleep(poll_interval)

    missed = len(pending)
    if not quiet:
        print(f"Tracked events updated in Redis: {len(latencies)}/{len(tracked)}")
        print(f"Tracked events missed timeout: {missed}")

    if latencies:
        lat_sorted = sorted(latencies)
        p50 = percentile(lat_sorted, 0.50)
        p95 = percentile(lat_sorted, 0.95)
        p99 = percentile(lat_sorted, 0.99)
        max_v = max(lat_sorted)
        avg_v = statistics.mean(lat_sorted)
        pass_under_sla = sum(1 for x in lat_sorted if x < sla_seconds)
        pass_rate = pass_under_sla / len(lat_sorted)

        if not quiet:
            print("=== Latency Summary (seconds) ===")
            print(f"avg={avg_v:.3f}")
            print(f"p50={p50:.3f}")
            print(f"p95={p95:.3f}")
            print(f"p99={p99:.3f}")
            print(f"max={max_v:.3f}")
            print(f"pass_rate(<{sla_seconds:.1f}s)={pass_rate:.2%}")

            if p95 < sla_seconds:
                print(f"SLA PASS: p95 latency {p95:.3f}s < {sla_seconds:.1f}s")
            else:
                print(f"SLA FAIL: p95 latency {p95:.3f}s >= {sla_seconds:.1f}s")
    else:
        if not quiet:
            print("No latency samples were collected from Redis updates.")

    return latencies, missed


def run_single_test(
    run_name: str,
    producer: KafkaProducer,
    redis_client: redis.Redis,
    kafka_topic: str,
    rate_eps: int,
    duration_seconds: int,
    sample_size: int,
    timeout_seconds: int,
    poll_interval: float,
    sla_seconds: float,
    redis_key_template: str,
    quiet: bool = False,
) -> RunMetrics:
    tracked, send_metrics = send_events(
        producer=producer,
        topic=kafka_topic,
        rate_eps=rate_eps,
        duration_seconds=duration_seconds,
        track_sample_size=sample_size,
    )

    latencies, missed = wait_for_redis_updates(
        redis_client=redis_client,
        tracked=tracked,
        timeout_seconds=timeout_seconds,
        poll_interval=poll_interval,
        sla_seconds=sla_seconds,
        redis_key_template=redis_key_template,
        quiet=quiet,
    )

    lat_sorted = sorted(latencies)
    avg_latency = safe_mean(lat_sorted)
    p50 = percentile(lat_sorted, 0.50) if lat_sorted else math.nan
    p95 = percentile(lat_sorted, 0.95) if lat_sorted else math.nan
    p99 = percentile(lat_sorted, 0.99) if lat_sorted else math.nan
    max_latency = max(lat_sorted) if lat_sorted else math.nan
    pass_rate = (
        sum(1 for x in lat_sorted if x < sla_seconds) / len(lat_sorted)
        if lat_sorted
        else 0.0
    )

    return RunMetrics(
        run_name=run_name,
        latencies=lat_sorted,
        send_metrics=send_metrics,
        observed_samples=len(lat_sorted),
        total_samples=len(tracked),
        timeout_missed=missed,
        avg_latency=avg_latency,
        p50=p50,
        p95=p95,
        p99=p99,
        max_latency=max_latency,
        pass_rate=pass_rate,
    )


def _float_or_none(value: float) -> Optional[float]:
    if value is None or math.isnan(value):
        return None
    return float(value)


def run_to_json_dict(run: RunMetrics, sla_seconds: float) -> Dict[str, Any]:
    return {
        "run_name": run.run_name,
        "samples": {
            "observed": run.observed_samples,
            "tracked": run.total_samples,
            "timeout_missed": run.timeout_missed,
        },
        "latency_seconds": {
            "avg": _float_or_none(run.avg_latency),
            "p50": _float_or_none(run.p50),
            "p95": _float_or_none(run.p95),
            "p99": _float_or_none(run.p99),
            "max": _float_or_none(run.max_latency),
            "pass_rate_under_sla": run.pass_rate,
            "sla_seconds": sla_seconds,
            "sla_pass": bool((run.p95 < sla_seconds) if not math.isnan(run.p95) else False),
        },
        "throughput": {
            "target_eps": run.send_metrics.total_events / max(run.send_metrics.send_wall_seconds, 1e-9),
            "avg_wall_eps": run.send_metrics.avg_wall_eps,
            "avg_producer_eps": run.send_metrics.avg_producer_eps,
            "max_producer_eps": run.send_metrics.max_producer_eps,
            "send_wall_seconds": run.send_metrics.send_wall_seconds,
            "total_events": run.send_metrics.total_events,
        },
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def write_markdown_summary(path: Path, run_dicts: List[Dict[str, Any]], aggregate: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# W2 Latency Benchmark Summary",
        "",
        "| Run | p50 (s) | p95 (s) | p99 (s) | max (s) | pass_rate | avg_wall_eps | max_producer_eps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt_float(value: Optional[float], digits: int = 3) -> str:
        if value is None:
            return "nan"
        return f"{value:.{digits}f}"

    for run in run_dicts:
        latency = run["latency_seconds"]
        th = run["throughput"]
        lines.append(
            "| {name} | {p50} | {p95} | {p99} | {maxv} | {pass_rate:.2%} | {avg_eps:.2f} | {peak_eps:.2f} |".format(
                name=run["run_name"],
                p50=fmt_float(latency["p50"]),
                p95=fmt_float(latency["p95"]),
                p99=fmt_float(latency["p99"]),
                maxv=fmt_float(latency["max"]),
                pass_rate=latency["pass_rate_under_sla"],
                avg_eps=th["avg_wall_eps"],
                peak_eps=th["max_producer_eps"],
            )
        )

    agg = aggregate["aggregated_metrics"]
    lines.extend(
        [
            "",
            "## Aggregated (mean +- std)",
            "",
            "| Metric | Mean | Std |",
            "|---|---:|---:|",
            f"| p50 (s) | {agg['p50_mean']:.3f} | {agg['p50_std']:.3f} |",
            f"| p95 (s) | {agg['p95_mean']:.3f} | {agg['p95_std']:.3f} |",
            f"| p99 (s) | {agg['p99_mean']:.3f} | {agg['p99_std']:.3f} |",
            f"| max (s) | {agg['max_mean']:.3f} | {agg['max_std']:.3f} |",
            f"| avg_wall_eps | {agg['avg_wall_eps_mean']:.2f} | {agg['avg_wall_eps_std']:.2f} |",
            f"| max_producer_eps | {agg['max_producer_eps_mean']:.2f} | {agg['max_producer_eps_std']:.2f} |",
            f"| pass_rate | {agg['pass_rate_mean']:.2%} | {agg['pass_rate_std']:.2%} |",
        ]
    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E load test Kafka -> Spark -> Redis latency")
    parser.add_argument("--kafka-bootstrap", default="localhost:19092")
    parser.add_argument("--kafka-topic", default="kol.videos.raw")
    parser.add_argument("--redis-host", default="localhost")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--redis-db", type=int, default=0)
    parser.add_argument("--rate", type=int, default=1000, help="events per second")
    parser.add_argument("--duration", type=int, default=30, help="seconds to send")
    parser.add_argument("--sample-size", type=int, default=300)
    parser.add_argument("--timeout", type=int, default=60, help="max wait time for Redis update")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--sla-seconds", type=float, default=30.0)
    parser.add_argument(
        "--redis-key-template",
        default="trending:tiktok:{username}",
        help="Redis key template used to detect processed events, must contain {username}",
    )
    parser.add_argument("--warmup-runs", type=int, default=1, help="Number of warm-up runs")
    parser.add_argument("--runs", type=int, default=3, help="Number of measured runs")
    parser.add_argument("--output-dir", default="artifacts/benchmarks/latest", help="Artifact output directory")
    parser.add_argument("--run-tag", default="w2", help="Run tag included in artifact metadata")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    parser.add_argument("--spark-master-ui", default="http://localhost:8080", help="Spark master UI base URL")
    parser.add_argument("--min-spark-workers", type=int, default=2, help="Minimum active Spark workers required")
    parser.add_argument("--skip-spark-worker-check", action="store_true", help="Skip Spark worker preflight check")
    args = parser.parse_args()

    if "{username}" not in args.redis_key_template:
        raise ValueError("--redis-key-template must include '{username}' placeholder")

    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    run_dir = output_dir / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)

    spark_preflight: Dict[str, Any] = {"status": "skipped"}
    if not args.skip_spark_worker_check:
        try:
            spark_preflight = check_spark_workers(args.spark_master_ui, args.min_spark_workers)
            spark_preflight["status"] = "passed"
            print(
                f"Spark preflight OK: {spark_preflight['spark_workers_active']} active workers "
                f"(required {args.min_spark_workers})"
            )
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Spark preflight failed: cannot reach Spark master UI. "
                f"URL={args.spark_master_ui}, error={exc}"
            ) from exc

    producer = build_producer(args.kafka_bootstrap)
    redis_client = build_redis(args.redis_host, args.redis_port, args.redis_db)

    started = time.time()

    if args.warmup_runs > 0:
        print(f"=== Warm-up phase ({args.warmup_runs} run(s)) ===")
    for idx in range(1, args.warmup_runs + 1):
        warmup_name = f"warmup_{idx}"
        print(f"[{warmup_name}] running")
        _ = run_single_test(
            run_name=warmup_name,
            producer=producer,
            redis_client=redis_client,
            kafka_topic=args.kafka_topic,
            rate_eps=args.rate,
            duration_seconds=max(3, min(10, args.duration // 3 or 3)),
            sample_size=max(20, min(80, args.sample_size // 3 or 20)),
            timeout_seconds=max(10, min(30, args.timeout // 2 or 10)),
            poll_interval=args.poll_interval,
            sla_seconds=args.sla_seconds,
            redis_key_template=args.redis_key_template,
            quiet=True,
        )

    print(f"=== Measured phase ({args.runs} run(s)) ===")
    measured: List[RunMetrics] = []
    for idx in range(1, args.runs + 1):
        run_name = f"run_{idx}"
        print(f"[{run_name}] running")
        metrics = run_single_test(
            run_name=run_name,
            producer=producer,
            redis_client=redis_client,
            kafka_topic=args.kafka_topic,
            rate_eps=args.rate,
            duration_seconds=args.duration,
            sample_size=args.sample_size,
            timeout_seconds=args.timeout,
            poll_interval=args.poll_interval,
            sla_seconds=args.sla_seconds,
            redis_key_template=args.redis_key_template,
            quiet=False,
        )
        measured.append(metrics)

    producer.close()
    redis_client.close()

    run_dicts = [run_to_json_dict(run, args.sla_seconds) for run in measured]

    p50_values = [r.p50 for r in measured if not math.isnan(r.p50)]
    p95_values = [r.p95 for r in measured if not math.isnan(r.p95)]
    p99_values = [r.p99 for r in measured if not math.isnan(r.p99)]
    max_values = [r.max_latency for r in measured if not math.isnan(r.max_latency)]
    avg_wall_eps_values = [r.send_metrics.avg_wall_eps for r in measured]
    max_eps_values = [r.send_metrics.max_producer_eps for r in measured]
    pass_rate_values = [r.pass_rate for r in measured]

    aggregate = {
        "metadata": {
            "generated_at": now_iso(),
            "run_tag": args.run_tag,
            "seed": args.seed,
            "kafka_bootstrap": args.kafka_bootstrap,
            "kafka_topic": args.kafka_topic,
            "redis_host": args.redis_host,
            "redis_port": args.redis_port,
            "redis_db": args.redis_db,
            "redis_key_template": args.redis_key_template,
            "rate_eps": args.rate,
            "duration_seconds": args.duration,
            "sample_size": args.sample_size,
            "timeout_seconds": args.timeout,
            "sla_seconds": args.sla_seconds,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.runs,
            "spark_preflight": spark_preflight,
        },
        "runs": run_dicts,
        "aggregated_metrics": {
            "p50_mean": safe_mean(p50_values),
            "p50_std": safe_stdev(p50_values),
            "p95_mean": safe_mean(p95_values),
            "p95_std": safe_stdev(p95_values),
            "p99_mean": safe_mean(p99_values),
            "p99_std": safe_stdev(p99_values),
            "max_mean": safe_mean(max_values),
            "max_std": safe_stdev(max_values),
            "avg_wall_eps_mean": safe_mean(avg_wall_eps_values),
            "avg_wall_eps_std": safe_stdev(avg_wall_eps_values),
            "max_producer_eps_mean": safe_mean(max_eps_values),
            "max_producer_eps_std": safe_stdev(max_eps_values),
            "pass_rate_mean": safe_mean(pass_rate_values),
            "pass_rate_std": safe_stdev(pass_rate_values),
        },
    }

    for run_payload in run_dicts:
        run_json_path = run_dir / f"{run_payload['run_name']}.json"
        write_json(run_json_path, run_payload)

    summary_json_path = run_dir / "summary.json"
    write_json(summary_json_path, aggregate)

    summary_md_path = run_dir / "summary.md"
    write_markdown_summary(summary_md_path, run_dicts, aggregate)

    total_elapsed = time.time() - started
    print(f"Total test runtime: {total_elapsed:.2f}s")
    print(f"Artifact directory: {run_dir}")
    print(f"Summary JSON: {summary_json_path}")
    print(f"Summary Markdown: {summary_md_path}")


if __name__ == "__main__":
    main()
