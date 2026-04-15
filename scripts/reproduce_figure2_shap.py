#!/usr/bin/env python3
"""
Reproduce Figure 2 (Top-15 SHAP feature importances) for TRUSTFLOW.

Outputs:
- artifacts/evidence/U3_shap/fig_shap_importance.png
- artifacts/evidence/U3_shap/shap_all_features.csv
- artifacts/evidence/U3_shap/U3_report.json
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FEATURE_COLUMNS = [
    "log_followers",
    "log_following",
    "log_posts",
    "log_favorites",
    "log_account_age",
    "followers_following_ratio_capped",
    "posts_per_day_capped",
    "engagement_rate",
    "activity_score",
    "profile_completeness",
    "followers_per_day",
    "posts_per_follower",
    "following_per_day",
    "bio_length_norm",
    "high_activity_flag",
    "low_engagement_high_posts",
    "default_profile_score",
    "suspicious_growth",
    "fake_follower_indicator",
    "followers_tier",
    "account_age_tier",
    "activity_tier",
    "verified_followers_interaction",
    "profile_engagement_interaction",
    "age_activity_interaction",
    "has_bio",
    "has_url",
    "has_profile_image",
    "verified",
]


def main() -> None:
    out_dir = Path("artifacts/evidence/U3_shap")
    out_dir.mkdir(parents=True, exist_ok=True)

    lgbm = joblib.load("models/artifacts/trust/lgbm_optuna_model.pkl")
    df = pd.read_parquet("data/ml_cache/ml_trust_features.parquet")

    x = df[FEATURE_COLUMNS]
    y = df["label"]

    _, x_test, _, _ = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    x_test_arr = x_test.values

    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(x_test_arr)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    mean_abs_shap = np.abs(sv).mean(axis=0)
    feature_importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    top_n = 15
    top_features = feature_importance.head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [
        "#d62728" if i < 5 else "#1f77b4" if i < 10 else "#aec7e8"
        for i in range(top_n)
    ]
    ax.barh(
        range(top_n - 1, -1, -1),
        top_features["mean_abs_shap"].values,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(top_n - 1, -1, -1))
    ax.set_yticklabels(top_features["feature"].values, fontsize=10)
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title(
        f"Top {top_n} Feature Importances (SHAP)\n"
        f"LightGBM+Optuna Trust Classifier, N_test={len(x_test)}",
        fontsize=12,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    for i, (_, row) in enumerate(top_features.head(5).iterrows()):
        ax.text(
            row["mean_abs_shap"] + 0.0005,
            top_n - 1 - i,
            f"{row['mean_abs_shap']:.4f}",
            va="center",
            fontsize=8,
        )

    plt.tight_layout()

    out_path = out_dir / "fig_shap_importance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close()

    feature_importance.to_csv(out_dir / "shap_all_features.csv", index=False)

    report = {
        "experiment": "U3 SHAP Feature Importance",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_test_samples": len(x_test),
        "top_15_features": [
            {
                "rank": i + 1,
                "feature": row["feature"],
                "mean_abs_shap": round(row["mean_abs_shap"], 6),
            }
            for i, (_, row) in enumerate(feature_importance.head(15).iterrows())
        ],
        "figure_path": str(out_path).replace("\\", "/"),
        "figure_dpi": 300,
    }

    with open(out_dir / "U3_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[SAVED] {out_path}")
    print(f"[SAVED] {out_dir / 'U3_report.json'}")


if __name__ == "__main__":
    main()
