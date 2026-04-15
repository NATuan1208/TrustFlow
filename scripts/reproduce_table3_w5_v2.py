#!/usr/bin/env python3
"""
Reproduce W5-v2 diversity-threshold analysis (Condition A/C/B).

Outputs:
- artifacts/evidence/W5_v2/diversity_paradox_final_v2.json
- artifacts/evidence/W5_v2/table3_paper_final.md
"""

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42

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


def _objective_xgb(trial, x_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "tree_method": "hist",
        "random_state": SEED,
        "eval_metric": "auc",
        "verbosity": 0,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = xgb.XGBClassifier(**params)
    return cross_val_score(model, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()


def _objective_lgb(trial, x_train, y_train):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 10, 200),
        "random_state": SEED,
        "verbosity": -1,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = lgb.LGBMClassifier(**params)
    return cross_val_score(model, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()


def main() -> None:
    out_dir = Path("artifacts/evidence/W5_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet("data/ml_cache/ml_trust_features.parquet")
    x = df[FEATURE_COLUMNS]
    y = df["label"]

    x_tv, x_test, y_tv, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_tv,
        y_tv,
        test_size=0.10 / 0.80,
        random_state=SEED,
        stratify=y_tv,
    )

    xtr, xva, xte = x_train.values, x_val.values, x_test.values

    # Condition A: baseline
    xgb_a = xgb.XGBClassifier(random_state=SEED, verbosity=0, eval_metric="auc", tree_method="hist")
    xgb_a.fit(xtr, y_train)

    lgb_a = lgb.LGBMClassifier(random_state=SEED, verbosity=-1)
    lgb_a.fit(xtr, y_train)

    xgb_a_proba = xgb_a.predict_proba(xte)[:, 1]
    lgb_a_proba = lgb_a.predict_proba(xte)[:, 1]
    xgb_a_roc = roc_auc_score(y_test, xgb_a_proba)
    lgb_a_roc = roc_auc_score(y_test, lgb_a_proba)
    ens_a_roc = roc_auc_score(y_test, 0.5 * xgb_a_proba + 0.5 * lgb_a_proba)
    corr_a, _ = pearsonr(xgb_a_proba, lgb_a_proba)

    # Condition C: Optuna-10
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study_xgb_c = optuna.create_study(direction="maximize", sampler=sampler)
    study_xgb_c.optimize(lambda t: _objective_xgb(t, xtr, y_train), n_trials=10)

    study_lgb_c = optuna.create_study(direction="maximize", sampler=sampler)
    study_lgb_c.optimize(lambda t: _objective_lgb(t, xtr, y_train), n_trials=10)

    best_xgb_c = {
        **study_xgb_c.best_params,
        "tree_method": "hist",
        "random_state": SEED,
        "eval_metric": "auc",
        "verbosity": 0,
        "early_stopping_rounds": 20,
    }
    best_lgb_c = {
        **study_lgb_c.best_params,
        "random_state": SEED,
        "verbosity": -1,
    }

    xgb_c = xgb.XGBClassifier(**best_xgb_c)
    xgb_c.fit(xtr, y_train, eval_set=[(xva, y_val)], verbose=False)

    lgb_c = lgb.LGBMClassifier(**best_lgb_c)
    lgb_c.fit(
        xtr,
        y_train,
        eval_set=[(xva, y_val)],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)],
    )

    xgb_c_proba = xgb_c.predict_proba(xte)[:, 1]
    lgb_c_proba = lgb_c.predict_proba(xte)[:, 1]
    xgb_c_roc = roc_auc_score(y_test, xgb_c_proba)
    lgb_c_roc = roc_auc_score(y_test, lgb_c_proba)
    ens_c_roc = roc_auc_score(y_test, 0.5 * xgb_c_proba + 0.5 * lgb_c_proba)
    corr_c, _ = pearsonr(xgb_c_proba, lgb_c_proba)

    # Condition B: Optuna-50 (locked artifacts)
    lgbm_b = joblib.load("models/artifacts/trust/lgbm_optuna_model.pkl")
    lgb_b_proba = lgbm_b.predict(xte)
    lgb_b_roc = roc_auc_score(y_test, lgb_b_proba)

    xgb_b = joblib.load("models/artifacts/trust/xgb_optuna_model.pkl")
    xgb_b_proba = xgb_b.predict_proba(xte)[:, 1]
    xgb_b_roc = roc_auc_score(y_test, xgb_b_proba)

    ens_b_roc = roc_auc_score(y_test, 0.5 * xgb_b_proba + 0.5 * lgb_b_proba)
    corr_b, _ = pearsonr(xgb_b_proba, lgb_b_proba)

    mean_gain_c = ((xgb_c_roc - xgb_a_roc) + (lgb_c_roc - lgb_a_roc)) / 2.0
    mean_gain_b = ((xgb_b_roc - xgb_a_roc) + (lgb_b_roc - lgb_a_roc)) / 2.0

    report = {
        "experiment": "W5-v2 Diversity Threshold - 3 conditions",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "condition_A_baseline": {
            "xgb_roc": round(float(xgb_a_roc), 4),
            "lgbm_roc": round(float(lgb_a_roc), 4),
            "ensemble_roc": round(float(ens_a_roc), 4),
            "pred_corr": round(float(corr_a), 4),
        },
        "condition_C_optuna10": {
            "xgb_roc": round(float(xgb_c_roc), 4),
            "lgbm_roc": round(float(lgb_c_roc), 4),
            "ensemble_roc": round(float(ens_c_roc), 4),
            "pred_corr": round(float(corr_c), 4),
            "xgb_best_params": study_xgb_c.best_params,
            "lgb_best_params": study_lgb_c.best_params,
            "mean_individual_gain": round(float(mean_gain_c), 4),
        },
        "condition_B_optuna50": {
            "xgb_roc": round(float(xgb_b_roc), 4),
            "lgbm_roc": round(float(lgb_b_roc), 4),
            "ensemble_roc": round(float(ens_b_roc), 4),
            "pred_corr": round(float(corr_b), 4),
            "mean_individual_gain": round(float(mean_gain_b), 4),
        },
        "threshold_observation": {
            "corr_A": round(float(corr_a), 4),
            "corr_C": round(float(corr_c), 4),
            "corr_B": round(float(corr_b), 4),
            "corr_trend": "increasing" if corr_b > corr_a else "check",
        },
    }

    out_json = out_dir / "diversity_paradox_final_v2.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md = [
        "# Table III - Diversity Threshold (W5-v2)",
        "",
        "| Condition | XGB ROC-AUC | LGBM ROC-AUC | Ensemble ROC-AUC | Corr | Mean Individual Gain |",
        "|---|---:|---:|---:|---:|---:|",
        f"| A (baseline) | {xgb_a_roc:.4f} | {lgb_a_roc:.4f} | {ens_a_roc:.4f} | {corr_a:.4f} | - |",
        f"| C (Optuna-10) | {xgb_c_roc:.4f} | {lgb_c_roc:.4f} | {ens_c_roc:.4f} | {corr_c:.4f} | {mean_gain_c:+.4f} |",
        f"| B (Optuna-50) | {xgb_b_roc:.4f} | {lgb_b_roc:.4f} | {ens_b_roc:.4f} | {corr_b:.4f} | {mean_gain_b:+.4f} |",
        "",
        "Interpretation: diversity-performance threshold is observed when individual gains grow and correlation rises.",
    ]
    out_md = out_dir / "table3_paper_final.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[SAVED] {out_json}")
    print(f"[SAVED] {out_md}")


if __name__ == "__main__":
    main()
