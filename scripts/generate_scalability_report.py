#!/usr/bin/env python3
import glob
import json
import math
import os


def load_summary(path_pattern):
    files = glob.glob(path_pattern)
    if not files:
        return None
    with open(sorted(files)[-1], encoding="utf-8") as f:
        return json.load(f)


def get_metrics(summary):
    agg = summary.get("aggregated_metrics", {})
    return {
        "p50_mean": round(agg.get("p50_mean", 0.0), 3),
        "p50_std": round(agg.get("p50_std", 0.0), 3),
        "p95_mean": round(agg.get("p95_mean", 0.0), 3),
        "p95_std": round(agg.get("p95_std", 0.0), 3),
        "p99_mean": round(agg.get("p99_mean", 0.0), 3),
        "pass_rate_mean": round(agg.get("pass_rate_mean", 0.0) * 100, 1),
        "pass_rate_std": round(agg.get("pass_rate_std", 0.0) * 100, 1),
    }


def main():
    os.makedirs("artifacts/scalability", exist_ok=True)

    w1 = load_summary("artifacts/scalability/worker_1/*/summary.json")
    w2 = load_summary("artifacts/scalability/worker_2/*/summary.json")

    if not w1 or not w2:
        raise SystemExit("ERROR: One or both summary files not found.")

    m1 = get_metrics(w1)
    m2 = get_metrics(w2)

    delta_p50 = round(m1["p50_mean"] - m2["p50_mean"], 3)
    delta_p95 = round(m1["p95_mean"] - m2["p95_mean"], 3)
    delta_pass = round(m2["pass_rate_mean"] - m1["pass_rate_mean"], 1)

    pct_p50 = round((delta_p50 / m1["p50_mean"] * 100) if m1["p50_mean"] else 0.0, 1)
    pct_p95 = round((delta_p95 / m1["p95_mean"] * 100) if m1["p95_mean"] else 0.0, 1)

    scaling_ratio = (delta_p95 / m1["p95_mean"]) if m1["p95_mean"] else 0.0
    scaling_observation = "linear" if 0.3 < scaling_ratio < 0.7 else "sublinear"

    report = {
        "experiment": "Spark Worker Scalability - 1 vs 2 workers",
        "hardware": "Windows host, Docker Desktop Linux engine, 16GB RAM",
        "benchmark_protocol": "3 runs x 60s, warmup=1, samples=25/run, rate=80 ev/s, SLA=30s",
        "worker_1": m1,
        "worker_2": m2,
        "improvement": {
            "p50_reduction_s": delta_p50,
            "p95_reduction_s": delta_p95,
            "p50_pct_improvement": f"{pct_p50}%",
            "p95_pct_improvement": f"{pct_p95}%",
            "sla_pass_gain_pct": delta_pass,
        },
        "scaling_observation": scaling_observation,
    }

    with open("artifacts/scalability/scalability_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=True)

    lines = [
        "## Table: Spark Worker Scalability Analysis",
        "",
        "| Metric | 1 Worker (baseline) | 2 Workers | Improvement |",
        "|--------|---------------------|-----------|-------------|",
        (
            f"| p50 Latency (s) | {m1['p50_mean']} +- {m1['p50_std']} "
            f"| {m2['p50_mean']} +- {m2['p50_std']} | {('-' if delta_p50 >= 0 else '+')}{abs(delta_p50)}s ({pct_p50}%) |"
        ),
        (
            f"| p95 Latency (s) | {m1['p95_mean']} +- {m1['p95_std']} "
            f"| {m2['p95_mean']} +- {m2['p95_std']} | {('-' if delta_p95 >= 0 else '+')}{abs(delta_p95)}s ({pct_p95}%) |"
        ),
        (
            f"| SLA Pass Rate (%) | {m1['pass_rate_mean']} +- {m1['pass_rate_std']} "
            f"| {m2['pass_rate_mean']} +- {m2['pass_rate_std']} | {delta_pass:+}pp |"
        ),
        "| Throughput (ev/s) | 80 | 80 | - |",
        "",
        "*3 steady-state runs x 60s, warm-up excluded. SLA threshold: 30s.*",
        "",
        f"**Scaling observation:** {report['scaling_observation']} - doubling worker count changed p95 latency by {pct_p95}%.",
    ]

    with open("artifacts/scalability/table_scalability_paper.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("=" * 55)
    print("SCALABILITY EXPERIMENT RESULTS")
    print("=" * 55)
    print(
        f"  1 worker  p50={m1['p50_mean']}s  p95={m1['p95_mean']}s  "
        f"SLA={m1['pass_rate_mean']}%"
    )
    print(
        f"  2 workers p50={m2['p50_mean']}s  p95={m2['p95_mean']}s  "
        f"SLA={m2['pass_rate_mean']}%"
    )
    print(f"  p95 improvement: {delta_p95:+}s ({pct_p95}%)")
    print(f"  SLA gain:        {delta_pass:+}pp")
    print(f"  Scaling type:    {report['scaling_observation']}")
    print("")
    print("Artifacts saved:")
    print("  artifacts/scalability/scalability_report.json")
    print("  artifacts/scalability/table_scalability_paper.md")


if __name__ == "__main__":
    main()
