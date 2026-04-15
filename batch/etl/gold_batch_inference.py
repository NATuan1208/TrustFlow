"""
Gold Layer Batch Inference Pipeline (Production ML)
====================================================

Đọc dữ liệu từ Gold layer, chạy ML inference với trained models từ MLflow/artifacts,
và ghi kết quả vào Gold table: kol_scorecard

Pipeline: 
    Gold (dim_kol, fact_kol_performance) 
    → Feature Engineering (match training features)
    → ML Model Inference (Trust LightGBM, Success LightGBM)
    → Gold (kol_scorecard)

Models Used (from models/artifacts/):
    - Trust Score: LightGBM Optuna (ROC-AUC: 0.94, F1: 0.82)
    - Success Score: LightGBM Binary Classifier

Chạy:
------
docker exec kol-spark-master /opt/spark/bin/spark-submit \
    --master spark://spark-master:7077 \
    --packages org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
    /opt/batch/etl/gold_batch_inference.py

Author: KOL Analytics Team
Date: 2026-02-02
"""

import os
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, StringType

# ML Libraries (available on Spark workers)
import numpy as np
import joblib

# MLflow for model registry
try:
    import mlflow
    from mlflow.tracking import MlflowClient
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False
    print("⚠️ mlflow not installed, will use local models")


# =============================================================================
# CONFIGURATION
# =============================================================================
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "sme-minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minio")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minio123")
BUCKET = os.getenv("BUCKET", "kol-platform")

# MLflow Configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://kol-mlflow:5000")
TRUST_MODEL_REGISTRY_NAME = "trust-score-lightgbm-optuna"  # Production model
TRUST_MODEL_STAGE = "Production"

GOLD_PATH = f"s3a://{BUCKET}/gold"
SILVER_PATH = f"s3a://{BUCKET}/silver"

# Local model paths - Docker mount (fallback)
MODEL_BASE = Path("/opt/models/artifacts")
MODEL_COMPAT_BASE = Path("/opt/models/artifacts/compat")
# Fallback for local development
LOCAL_MODEL_BASE = Path(__file__).parent.parent.parent / "models" / "artifacts"
LOCAL_MODEL_COMPAT_BASE = LOCAL_MODEL_BASE / "compat"

# Trust Model fallback (if MLflow unavailable)
# Use native LightGBM format (.lgb) to avoid numpy version incompatibility
TRUST_MODEL_NAME_LGB = "lgbm_optuna_model.lgb"  # Native format (preferred)
TRUST_MODEL_NAME = "lgbm_optuna_model.pkl"  # Pickle format (fallback)
TRUST_ENSEMBLE_META = "ensemble_trust_score_latest_meta.joblib"
TRUST_ENSEMBLE_CALIB = "ensemble_trust_score_latest_calibrator.joblib"

# Success Model (Local only - not registered in MLflow)
SUCCESS_MODEL_NAME = "success_lgbm_model.pkl"
SUCCESS_SCALER_NAME = "success_scaler.pkl"


# =============================================================================
# FEATURE COLUMNS (Must match training data exactly)
# =============================================================================
# From models/trust/data_loader.py - 31 features
TRUST_FEATURE_COLUMNS = [
    # Log-transformed (5)
    "log_followers", "log_following", "log_posts", "log_favorites", "log_account_age",
    # Ratios (3)
    "followers_following_ratio_capped", "posts_per_day_capped", "engagement_rate",
    # Behavioral (6)
    "activity_score", "profile_completeness", "followers_per_day", 
    "posts_per_follower", "following_per_day", "bio_length_norm",
    # Flags (5)
    "high_activity_flag", "low_engagement_high_posts", "default_profile_score",
    "suspicious_growth", "fake_follower_indicator",
    # Tiers (3)
    "followers_tier", "account_age_tier", "activity_tier",
    # Interactions (3)
    "verified_followers_interaction", "profile_engagement_interaction", "age_activity_interaction",
    # Binary (4)
    "has_bio", "has_url", "has_profile_image", "verified",
]

# From models/artifacts/success/feature_names.json - 21 features
SUCCESS_FEATURE_COLUMNS = [
    "video_views", "video_likes", "video_comments", "video_shares",
    "engagement_total", "engagement_rate", "est_clicks", "est_ctr",
    "likes_per_view", "comments_per_view", "shares_per_view",
    "log_views", "log_engagement", "log_clicks", "log_price", "price",
    "price_tier", "engagement_x_ctr", "views_x_ctr",
    "is_viral_views", "is_high_engagement"
]


# =============================================================================
# SPARK SESSION
# =============================================================================
def create_spark_session() -> SparkSession:
    """Create Spark session with S3A (MinIO) support."""
    master_url = os.getenv("SPARK_MASTER", "spark://spark-master:7077")
    
    print(f"🔌 Connecting to Spark Master: {master_url}")
    
    return (SparkSession.builder
        .appName("Gold_Batch_Inference_ML")
        .master(master_url)
        .config("spark.hadoop.fs.s3a.endpoint", f"http://{MINIO_ENDPOINT}")
        .config("spark.hadoop.fs.s3a.access.key", MINIO_ACCESS_KEY)
        .config("spark.hadoop.fs.s3a.secret.key", MINIO_SECRET_KEY)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )


# =============================================================================
# MODEL REGISTRY (Singleton)
# =============================================================================
class MLModelRegistry:
    """
    Singleton registry for ML models.
    - Trust Model: Loaded from MLflow Registry (Production) → fallback to local
    - Success Model: Local files only (not registered in MLflow)
    """
    _trust_model = None
    _trust_ensemble_meta = None
    _trust_ensemble_calib = None
    _success_model = None
    _success_scaler = None
    _initialized = False
    _model_info = {}
    
    @classmethod
    def _get_model_path(cls, subdir: str, filename: str) -> Optional[Path]:
        """Find model file in Docker or local path."""
        # Try compat directory first (numpy-compatible format)
        for base in [MODEL_COMPAT_BASE, MODEL_BASE, LOCAL_MODEL_COMPAT_BASE, LOCAL_MODEL_BASE]:
            p = base / subdir / filename
            if p.exists():
                return p
        return None
    
    @classmethod
    def _load_trust_from_mlflow(cls) -> bool:
        """
        Load Trust model from MLflow Registry.
        Returns True if successful, False otherwise.
        """
        if not HAS_MLFLOW:
            print("   ⚠️ MLflow not available, skipping registry load")
            return False
        
        try:
            # Set MLflow tracking URI
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            client = MlflowClient()
            
            print(f"   🔗 Connecting to MLflow: {MLFLOW_TRACKING_URI}")
            
            # Get model version info from registry
            model_versions = client.get_latest_versions(
                name=TRUST_MODEL_REGISTRY_NAME,
                stages=[TRUST_MODEL_STAGE]
            )
            
            if not model_versions:
                print(f"   ⚠️ No {TRUST_MODEL_STAGE} version found for {TRUST_MODEL_REGISTRY_NAME}")
                return False
            
            version_info = model_versions[0]
            model_uri = f"models:/{TRUST_MODEL_REGISTRY_NAME}/{TRUST_MODEL_STAGE}"
            
            print(f"   📥 Loading Trust Model from MLflow Registry:")
            print(f"      Model: {TRUST_MODEL_REGISTRY_NAME}")
            print(f"      Stage: {TRUST_MODEL_STAGE}")
            print(f"      Version: {version_info.version}")
            print(f"      URI: {model_uri}")
            
            # Load model from MLflow
            cls._trust_model = mlflow.sklearn.load_model(model_uri)
            
            cls._model_info["trust"] = {
                "type": "LightGBM Optuna (MLflow Registry)",
                "source": "MLflow",
                "model_name": TRUST_MODEL_REGISTRY_NAME,
                "version": version_info.version,
                "stage": TRUST_MODEL_STAGE,
                "uri": model_uri,
                "loaded": True
            }
            print(f"   ✅ Trust Model loaded from MLflow Registry (v{version_info.version})")
            return True
            
        except Exception as e:
            print(f"   ❌ Failed to load from MLflow Registry: {e}")
            return False
    
    @classmethod
    def _load_trust_from_local(cls) -> bool:
        """
        Load Trust model from local filesystem (fallback).
        Returns True if successful, False otherwise.
        """
        import lightgbm as lgb
        
        # Try native LightGBM format first (.lgb) - no numpy version dependency
        lgb_path = cls._get_model_path("trust", TRUST_MODEL_NAME_LGB)
        if lgb_path:
            try:
                cls._trust_model = lgb.Booster(model_file=str(lgb_path))
                cls._model_info["trust"] = {
                    "type": "LightGBM Optuna (Local Native)",
                    "source": "Local (.lgb)",
                    "path": str(lgb_path),
                    "loaded": True
                }
                print(f"   ✅ Trust Model (Native LightGBM): {lgb_path.name}")
                return True
            except Exception as e:
                print(f"   ❌ Failed to load Trust LightGBM native: {e}")
        
        # Try pickle format
        trust_path = cls._get_model_path("trust", TRUST_MODEL_NAME)
        if trust_path:
            try:
                cls._trust_model = joblib.load(trust_path)
                cls._model_info["trust"] = {
                    "type": "LightGBM Optuna (Local)",
                    "source": "Local",
                    "path": str(trust_path),
                    "loaded": True
                }
                print(f"   ✅ Trust Model (Local LightGBM): {trust_path.name}")
                return True
            except Exception as e:
                print(f"   ❌ Failed to load Trust LightGBM pkl: {e}")
        
        # Fallback to ensemble
        ensemble_path = cls._get_model_path("trust", TRUST_ENSEMBLE_META)
        if ensemble_path:
            try:
                cls._trust_ensemble_meta = joblib.load(ensemble_path)
                calib_path = cls._get_model_path("trust", TRUST_ENSEMBLE_CALIB)
                if calib_path:
                    cls._trust_ensemble_calib = joblib.load(calib_path)
                cls._model_info["trust"] = {
                    "type": "Ensemble (Local)",
                    "source": "Local",
                    "path": str(ensemble_path),
                    "loaded": True
                }
                print(f"   ✅ Trust Model (Local Ensemble): {ensemble_path.name}")
                return True
            except Exception as e:
                print(f"   ❌ Failed to load Trust Ensemble: {e}")
        
        return False
    
    @classmethod
    def load_models(cls):
        """Load all ML models - Trust from MLflow, Success from local."""
        if cls._initialized:
            return
        
        print("\n" + "="*60)
        print("📦 LOADING ML MODELS")
        print("="*60)
        
        # =====================================================================
        # Trust Model: MLflow Registry → Local fallback
        # =====================================================================
        print("\n🏆 TRUST MODEL (MLflow Registry → Local fallback)")
        trust_loaded = cls._load_trust_from_mlflow()
        
        if not trust_loaded:
            print("   ⚠️ MLflow load failed, trying local files...")
            trust_loaded = cls._load_trust_from_local()
        
        if not trust_loaded:
            print("   ⚠️ No Trust Model available, will use rule-based fallback")
            cls._model_info["trust"] = {"type": "Fallback (Rule-based)", "loaded": False}
        
        # =====================================================================
        # Success Model: Local only (not registered in MLflow)
        # =====================================================================
        print("\n📈 SUCCESS MODEL (Local files only)")
        success_loaded = False
        
        # Try native LightGBM format first
        import lightgbm as lgb
        lgb_path = cls._get_model_path("success", "success_lgbm_model.lgb")
        if lgb_path:
            try:
                cls._success_model = lgb.Booster(model_file=str(lgb_path))
                cls._model_info["success"] = {
                    "type": "LightGBM (Local Native)",
                    "source": "Local (.lgb)",
                    "path": str(lgb_path),
                    "loaded": True
                }
                print(f"   ✅ Success Model (Native LightGBM): {lgb_path.name}")
                success_loaded = True
            except Exception as e:
                print(f"   ⚠️ Failed to load native LGB: {e}")
        
        # Try pkl format
        if not success_loaded:
            success_path = cls._get_model_path("success", SUCCESS_MODEL_NAME)
            if success_path:
                try:
                    cls._success_model = joblib.load(success_path)
                    cls._model_info["success"] = {
                        "type": "LightGBM (Local)",
                        "source": "Local",
                        "path": str(success_path),
                        "loaded": True
                    }
                    print(f"   ✅ Success Model (LightGBM): {success_path.name}")
                    success_loaded = True
                except Exception as e:
                    print(f"   ❌ Failed to load Success pkl: {e}")
        
        # Load scaler if available
        if success_loaded:
            scaler_path = cls._get_model_path("success", SUCCESS_SCALER_NAME)
            if scaler_path:
                try:
                    cls._success_scaler = joblib.load(scaler_path)
                    print(f"   ✅ Success Scaler: {scaler_path.name}")
                except Exception as e:
                    print(f"   ⚠️ Scaler load failed (OK, will skip scaling): {e}")
        
        if not success_loaded:
            print(f"   ⚠️ Success Model not found, will use rule-based fallback")
            cls._model_info["success"] = {"type": "Fallback (Rule-based)", "loaded": False}
        
        print("\n" + "="*60)
        print("📋 MODEL SUMMARY:")
        for model_name, info in cls._model_info.items():
            source = info.get("source", "N/A")
            model_type = info.get("type", "Unknown")
            loaded = "✅" if info.get("loaded") else "⚠️"
            print(f"   {loaded} {model_name.upper()}: {model_type} [{source}]")
        print("="*60 + "\n")
        
        cls._initialized = True
    
    @classmethod
    def get_trust_model(cls):
        if not cls._initialized:
            cls.load_models()
        return cls._trust_model or cls._trust_ensemble_meta
    
    @classmethod
    def get_trust_calibrator(cls):
        if not cls._initialized:
            cls.load_models()
        return cls._trust_ensemble_calib
    
    @classmethod
    def get_success_model(cls):
        if not cls._initialized:
            cls.load_models()
        return cls._success_model
    
    @classmethod
    def get_success_scaler(cls):
        if not cls._initialized:
            cls.load_models()
        return cls._success_scaler
    
    @classmethod
    def get_model_info(cls) -> Dict[str, Any]:
        if not cls._initialized:
            cls.load_models()
        return cls._model_info


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================
def engineer_trust_features(df: DataFrame) -> DataFrame:
    """
    Engineer features for Trust Score prediction.
    Must match the 31 features used in training.
    """
    print("\n🔧 Engineering Trust Features (31 features)...")
    
    # Ensure required columns exist with defaults
    df = df.withColumn("followers_count", 
        F.coalesce(F.col("followers_count").cast("double"), F.lit(0.0)))
    df = df.withColumn("following_count", 
        F.coalesce(F.col("following_count").cast("double"), F.lit(0.0)))
    df = df.withColumn("post_count", 
        F.coalesce(F.col("post_count").cast("double"), F.lit(0.0)))
    
    # Estimate favorites_count if not available
    if "favorites_count" not in df.columns:
        df = df.withColumn("favorites_count", F.col("followers_count") * 10)
    else:
        df = df.withColumn("favorites_count", 
            F.coalesce(F.col("favorites_count").cast("double"), F.col("followers_count") * 10))
    
    # Estimate account_age_days based on followers
    df = df.withColumn("account_age_days",
        F.when(F.col("followers_count") >= 1000000, 1095.0)
         .when(F.col("followers_count") >= 500000, 730.0)
         .when(F.col("followers_count") >= 100000, 547.0)
         .when(F.col("followers_count") >= 50000, 365.0)
         .otherwise(270.0))
    
    # =========================================================================
    # Log-transformed features (5)
    # =========================================================================
    df = df.withColumn("log_followers", F.log1p(F.col("followers_count")))
    df = df.withColumn("log_following", F.log1p(F.col("following_count")))
    df = df.withColumn("log_posts", F.log1p(F.col("post_count")))
    df = df.withColumn("log_favorites", F.log1p(F.col("favorites_count")))
    df = df.withColumn("log_account_age", F.log1p(F.col("account_age_days")))
    
    # =========================================================================
    # Ratio features (3)
    # =========================================================================
    df = df.withColumn("followers_following_ratio_capped",
        F.least(
            F.col("followers_count") / F.greatest(F.col("following_count"), F.lit(1.0)),
            F.lit(100.0)
        ))
    
    df = df.withColumn("posts_per_day_capped",
        F.least(
            F.col("post_count") / F.greatest(F.col("account_age_days"), F.lit(1.0)),
            F.lit(10.0)
        ))
    
    df = df.withColumn("engagement_rate",
        F.col("favorites_count") / F.greatest(F.col("followers_count"), F.lit(1.0)))
    
    # =========================================================================
    # Behavioral features (6)
    # =========================================================================
    df = df.withColumn("activity_score",
        (F.col("post_count") / F.greatest(F.col("account_age_days"), F.lit(1.0))) * 
        F.col("log_followers"))
    
    # Binary features for profile completeness
    df = df.withColumn("has_bio", F.lit(1.0))
    df = df.withColumn("has_url", F.lit(0.0))
    df = df.withColumn("has_profile_image", F.lit(1.0))
    df = df.withColumn("verified", 
        F.when(F.col("verified") == True, 1.0).otherwise(0.0))
    
    df = df.withColumn("profile_completeness",
        (F.col("has_bio") + F.col("has_url") + F.col("has_profile_image") + F.col("verified")) / 4.0)
    
    df = df.withColumn("followers_per_day",
        F.col("followers_count") / F.greatest(F.col("account_age_days"), F.lit(1.0)))
    
    df = df.withColumn("posts_per_follower",
        F.col("post_count") / F.greatest(F.col("followers_count"), F.lit(1.0)))
    
    df = df.withColumn("following_per_day",
        F.col("following_count") / F.greatest(F.col("account_age_days"), F.lit(1.0)))
    
    df = df.withColumn("bio_length_norm", F.lit(0.5))
    
    # =========================================================================
    # Flag features (5)
    # =========================================================================
    df = df.withColumn("high_activity_flag",
        F.when(F.col("posts_per_day_capped") > 2, 1.0).otherwise(0.0))
    
    df = df.withColumn("low_engagement_high_posts",
        F.when(
            (F.col("engagement_rate") < 0.5) & (F.col("post_count") > 100),
            1.0
        ).otherwise(0.0))
    
    df = df.withColumn("default_profile_score",
        1.0 - F.col("profile_completeness"))
    
    df = df.withColumn("suspicious_growth",
        F.when(F.col("followers_per_day") > 1000, 1.0).otherwise(0.0))
    
    df = df.withColumn("fake_follower_indicator",
        F.when(
            (F.col("followers_count") > 10000) & 
            (F.col("engagement_rate") < 0.1) &
            (F.col("followers_following_ratio_capped") > 50),
            1.0
        ).otherwise(0.0))
    
    # =========================================================================
    # Tier features (3) - Encoded as integers
    # =========================================================================
    df = df.withColumn("followers_tier",
        F.when(F.col("followers_count") >= 1000000, 5.0)
         .when(F.col("followers_count") >= 500000, 4.0)
         .when(F.col("followers_count") >= 100000, 3.0)
         .when(F.col("followers_count") >= 10000, 2.0)
         .when(F.col("followers_count") >= 1000, 1.0)
         .otherwise(0.0))
    
    df = df.withColumn("account_age_tier",
        F.when(F.col("account_age_days") >= 1095, 4.0)
         .when(F.col("account_age_days") >= 730, 3.0)
         .when(F.col("account_age_days") >= 365, 2.0)
         .when(F.col("account_age_days") >= 180, 1.0)
         .otherwise(0.0))
    
    df = df.withColumn("activity_tier",
        F.when(F.col("posts_per_day_capped") >= 3, 3.0)
         .when(F.col("posts_per_day_capped") >= 1, 2.0)
         .when(F.col("posts_per_day_capped") >= 0.3, 1.0)
         .otherwise(0.0))
    
    # =========================================================================
    # Interaction features (3)
    # =========================================================================
    df = df.withColumn("verified_followers_interaction",
        F.col("verified") * F.col("log_followers"))
    
    df = df.withColumn("profile_engagement_interaction",
        F.col("profile_completeness") * F.col("engagement_rate"))
    
    df = df.withColumn("age_activity_interaction",
        F.col("log_account_age") * F.col("activity_score"))
    
    print(f"   ✅ Engineered {len(TRUST_FEATURE_COLUMNS)} features")
    return df


def engineer_success_features(content_df: DataFrame, kol_df: DataFrame) -> DataFrame:
    """
    Engineer features for Success Score prediction.
    Aggregates content metrics per KOL.
    """
    print("\n🔧 Engineering Success Features (21 features)...")
    
    # Aggregate content per KOL
    agg_df = content_df.groupBy("kol_id").agg(
        F.sum("views").alias("video_views"),
        F.sum("likes").alias("video_likes"),
        F.sum("comments").alias("video_comments"),
        F.sum("shares").alias("video_shares"),
        F.count("*").alias("content_count")
    )
    
    # Fill nulls
    for col in ["video_views", "video_likes", "video_comments", "video_shares"]:
        agg_df = agg_df.withColumn(col, F.coalesce(F.col(col).cast("double"), F.lit(0.0)))
    
    # Derived features
    agg_df = agg_df.withColumn("engagement_total",
        F.col("video_likes") + F.col("video_comments") + F.col("video_shares"))
    
    agg_df = agg_df.withColumn("engagement_rate",
        F.col("engagement_total") / F.greatest(F.col("video_views"), F.lit(1.0)))
    
    agg_df = agg_df.withColumn("est_ctr",
        F.least(F.col("engagement_rate") * 2, F.lit(0.1)))
    
    agg_df = agg_df.withColumn("est_clicks",
        F.col("video_views") * F.col("est_ctr"))
    
    # Per-view metrics
    agg_df = agg_df.withColumn("likes_per_view",
        F.col("video_likes") / F.greatest(F.col("video_views"), F.lit(1.0)))
    agg_df = agg_df.withColumn("comments_per_view",
        F.col("video_comments") / F.greatest(F.col("video_views"), F.lit(1.0)))
    agg_df = agg_df.withColumn("shares_per_view",
        F.col("video_shares") / F.greatest(F.col("video_views"), F.lit(1.0)))
    
    # Log transforms
    agg_df = agg_df.withColumn("log_views", F.log1p(F.col("video_views")))
    agg_df = agg_df.withColumn("log_engagement", F.log1p(F.col("engagement_total")))
    agg_df = agg_df.withColumn("log_clicks", F.log1p(F.col("est_clicks")))
    agg_df = agg_df.withColumn("log_price", F.lit(0.0))
    agg_df = agg_df.withColumn("price", F.lit(0.0))
    agg_df = agg_df.withColumn("price_tier", F.lit(0.0))
    
    # Interaction features
    agg_df = agg_df.withColumn("engagement_x_ctr",
        F.col("engagement_rate") * F.col("est_ctr"))
    agg_df = agg_df.withColumn("views_x_ctr",
        F.col("video_views") * F.col("est_ctr"))
    
    # Binary flags
    agg_df = agg_df.withColumn("is_viral_views",
        F.when(F.col("video_views") / F.greatest(F.col("content_count"), F.lit(1)) >= 100000, 1.0)
         .otherwise(0.0))
    agg_df = agg_df.withColumn("is_high_engagement",
        F.when(F.col("engagement_rate") >= 0.1, 1.0).otherwise(0.0))
    
    print(f"   ✅ Engineered {len(SUCCESS_FEATURE_COLUMNS)} features")
    return agg_df


# =============================================================================
# ML INFERENCE FUNCTIONS
# =============================================================================
def predict_trust_batch(features_pdf) -> np.ndarray:
    """
    Run Trust Score ML inference on a Pandas DataFrame.
    
    Uses trained LightGBM/Ensemble model.
    Returns probability scores scaled to 0-100.
    """
    import pandas as pd
    
    model = MLModelRegistry.get_trust_model()
    calibrator = MLModelRegistry.get_trust_calibrator()
    
    if model is None:
        print("   ⚠️ Using fallback Trust scoring")
        return fallback_trust_score(features_pdf)
    
    try:
        # Prepare features in exact order
        available_cols = [c for c in TRUST_FEATURE_COLUMNS if c in features_pdf.columns]
        missing_cols = [c for c in TRUST_FEATURE_COLUMNS if c not in features_pdf.columns]
        
        if missing_cols:
            print(f"   ⚠️ Missing {len(missing_cols)} features, filling with 0")
            for col in missing_cols:
                features_pdf[col] = 0.0
        
        X = features_pdf[TRUST_FEATURE_COLUMNS].fillna(0).values
        
        # Predict - handle different model types
        import lightgbm as lgb
        if isinstance(model, lgb.Booster):
            # Native LightGBM Booster - predict returns raw scores or probabilities
            proba = model.predict(X)
            # If binary classification, result may already be probabilities
            if proba.ndim == 2:
                proba = proba[:, 1]
        elif hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            if proba.ndim == 2:
                proba = proba[:, 1]  # P(trustworthy)
        else:
            proba = model.predict(X)
        
        # Apply calibrator if available
        if calibrator is not None and hasattr(calibrator, 'predict_proba'):
            proba = calibrator.predict_proba(proba.reshape(-1, 1))[:, 1]
        
        # Scale to 0-100
        scores = np.clip(proba * 100, 0, 100)
        
        return scores
        
    except Exception as e:
        print(f"   ❌ Trust ML inference failed: {e}")
        return fallback_trust_score(features_pdf)


def predict_success_batch(features_pdf) -> np.ndarray:
    """
    Run Success Score ML inference on a Pandas DataFrame.
    
    Uses trained LightGBM model.
    Returns probability scores scaled to 0-100.
    """
    model = MLModelRegistry.get_success_model()
    scaler = MLModelRegistry.get_success_scaler()
    
    if model is None:
        print("   ⚠️ Using fallback Success scoring")
        return fallback_success_score(features_pdf)
    
    try:
        # Prepare features
        available_cols = [c for c in SUCCESS_FEATURE_COLUMNS if c in features_pdf.columns]
        missing_cols = [c for c in SUCCESS_FEATURE_COLUMNS if c not in features_pdf.columns]
        
        if missing_cols:
            print(f"   ⚠️ Missing {len(missing_cols)} success features, filling with 0")
            for col in missing_cols:
                features_pdf[col] = 0.0
        
        X = features_pdf[SUCCESS_FEATURE_COLUMNS].fillna(0).values
        
        # Scale if scaler available
        if scaler is not None:
            X = scaler.transform(X)
        
        # Predict - handle different model types
        import lightgbm as lgb
        if isinstance(model, lgb.Booster):
            # Native LightGBM Booster
            proba = model.predict(X)
            if proba.ndim == 2:
                proba = proba[:, 1]
        elif hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)
            if proba.ndim == 2:
                proba = proba[:, 1]
        else:
            proba = model.predict(X)
        
        # Scale to 0-100
        scores = np.clip(proba * 100, 0, 100)
        
        return scores
        
    except Exception as e:
        print(f"   ❌ Success ML inference failed: {e}")
        return fallback_success_score(features_pdf)


def fallback_trust_score(features_pdf) -> np.ndarray:
    """Rule-based fallback for Trust Score."""
    import pandas as pd
    
    scores = []
    for _, row in features_pdf.iterrows():
        score = 50.0
        
        ff_ratio = float(row.get('followers_following_ratio_capped', 1.0) if not isinstance(row.get('followers_following_ratio_capped', 1.0), pd.Series) else row.get('followers_following_ratio_capped', 1.0).iloc[0])
        if ff_ratio >= 10:
            score += 15
        elif ff_ratio >= 5:
            score += 10
        elif ff_ratio < 1:
            score -= 10
        
        eng_rate = float(row.get('engagement_rate', 0) if not isinstance(row.get('engagement_rate', 0), pd.Series) else row.get('engagement_rate', 0).iloc[0])
        if eng_rate >= 20:
            score += 15
        elif eng_rate >= 5:
            score += 10
        elif eng_rate < 0.5:
            score -= 5
        
        verified_val = row.get('verified', 0)
        if isinstance(verified_val, pd.Series):
            verified_val = verified_val.iloc[0]
        if float(verified_val) == 1:
            score += 10
        
        fake_val = row.get('fake_follower_indicator', 0)
        if isinstance(fake_val, pd.Series):
            fake_val = fake_val.iloc[0]
        if float(fake_val) == 1:
            score -= 20
        
        scores.append(max(0, min(100, score)))
    
    return np.array(scores)


def fallback_success_score(features_pdf) -> np.ndarray:
    """Rule-based fallback for Success Score."""
    scores = []
    for _, row in features_pdf.iterrows():
        score = 40.0
        
        avg_views = row.get('video_views', 0) / max(row.get('content_count', 1), 1)
        if avg_views >= 1000000:
            score += 25
        elif avg_views >= 100000:
            score += 15
        elif avg_views >= 10000:
            score += 10
        
        eng_rate = row.get('engagement_rate', 0)
        if eng_rate >= 0.1:
            score += 20
        elif eng_rate >= 0.05:
            score += 10
        
        scores.append(max(0, min(100, score)))
    
    return np.array(scores)


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def run_batch_inference():
    """
    Main batch inference pipeline.
    
    1. Load Gold/Silver data
    2. Engineer features (matching training)
    3. Run ML model inference
    4. Build kol_scorecard table
    5. Save to Gold layer
    """
    print("\n" + "="*70)
    print("🚀 GOLD BATCH INFERENCE PIPELINE (Production ML)")
    print("="*70)
    print(f"   Started: {datetime.now(timezone.utc).isoformat()}")
    print("="*70)
    
    spark = create_spark_session()
    
    # Load models
    MLModelRegistry.load_models()
    model_info = MLModelRegistry.get_model_info()
    print(f"\n   Trust Model: {model_info.get('trust', {}).get('type', 'Unknown')}")
    print(f"   Success Model: {model_info.get('success', {}).get('type', 'Unknown')}")
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print("\n" + "-"*60)
    print("📥 STEP 1: Loading Data")
    print("-"*60)
    
    # Load profiles
    try:
        dim_kol = spark.read.parquet(f"{GOLD_PATH}/dim_kol")
        print(f"   ✅ dim_kol: {dim_kol.count()} records")
    except:
        try:
            dim_kol = spark.read.parquet(f"{SILVER_PATH}/kol_profiles")
            print(f"   ✅ kol_profiles (Silver): {dim_kol.count()} records")
        except Exception as e:
            print(f"   ❌ No profile data: {e}")
            spark.stop()
            return None
    
    # Load content
    try:
        fact_perf = spark.read.parquet(f"{GOLD_PATH}/fact_kol_performance")
        print(f"   ✅ fact_kol_performance: {fact_perf.count()} records")
    except:
        try:
            fact_perf = spark.read.parquet(f"{SILVER_PATH}/kol_content")
            print(f"   ✅ kol_content (Silver): {fact_perf.count()} records")
        except:
            print("   ⚠️ No content data, will use profile-only scoring")
            fact_perf = None
    
    # =========================================================================
    # STEP 2: Feature Engineering
    # =========================================================================
    print("\n" + "-"*60)
    print("🔧 STEP 2: Feature Engineering")
    print("-"*60)
    
    # Trust features
    trust_df = engineer_trust_features(dim_kol)
    
    # Success features
    if fact_perf is not None:
        success_df = engineer_success_features(fact_perf, dim_kol)
    else:
        success_df = None
    
    # =========================================================================
    # STEP 3: ML Inference
    # =========================================================================
    print("\n" + "-"*60)
    print("🧠 STEP 3: ML Model Inference")
    print("-"*60)
    
    # Convert to Pandas for ML inference
    # (For larger datasets, use Spark ML pipeline or pandas_udf)
    id_cols = ["kol_id", "platform", "username", "display_name", 
               "followers_count", "following_count", "post_count"]
    available_id_cols = [c for c in id_cols if c in trust_df.columns]
    
    # Deduplicate: verified is in both id_cols intent and TRUST_FEATURE_COLUMNS
    feature_cols = available_id_cols + TRUST_FEATURE_COLUMNS
    # Remove duplicates while preserving order
    seen = set()
    unique_feature_cols = []
    for c in feature_cols:
        if c not in seen:
            seen.add(c)
            unique_feature_cols.append(c)
    available_feature_cols = [c for c in unique_feature_cols if c in trust_df.columns]
    
    trust_pdf = trust_df.select(*available_feature_cols).toPandas()
    print(f"   Processing {len(trust_pdf)} KOLs...")
    
    # Trust Score inference
    print("   🔮 Running Trust Score inference...")
    trust_pdf["trust_score"] = predict_trust_batch(trust_pdf)
    print(f"   ✅ Trust Scores: avg={trust_pdf['trust_score'].mean():.1f}, "
          f"min={trust_pdf['trust_score'].min():.1f}, max={trust_pdf['trust_score'].max():.1f}")
    
    # Success Score inference
    if success_df is not None:
        print("   🔮 Running Success Score inference...")
        success_pdf = success_df.toPandas()
        success_pdf["success_score"] = predict_success_batch(success_pdf)
        
        # Merge with trust
        trust_pdf = trust_pdf.merge(
            success_pdf[["kol_id", "success_score", "video_views", "engagement_rate", "content_count"]],
            on="kol_id",
            how="left",
            suffixes=('', '_success')
        )
        trust_pdf["success_score"] = trust_pdf["success_score"].fillna(50.0)
        # Use success engagement_rate if available
        if "engagement_rate_success" in trust_pdf.columns:
            trust_pdf["engagement_rate"] = trust_pdf["engagement_rate_success"].fillna(trust_pdf["engagement_rate"])
            trust_pdf.drop(columns=["engagement_rate_success"], inplace=True)
        print(f"   ✅ Success Scores: avg={trust_pdf['success_score'].mean():.1f}")
    else:
        trust_pdf["success_score"] = 50.0
        trust_pdf["video_views"] = 0
        trust_pdf["content_count"] = 0
    
    # Calculate Final Score
    trust_pdf["final_score"] = (
        0.35 * trust_pdf["trust_score"] +
        0.40 * trust_pdf["success_score"] +
        0.25 * 50.0  # Placeholder for trending (from streaming)
    )
    
    # Add tier
    trust_pdf["tier"] = trust_pdf["followers_count"].apply(
        lambda x: "Mega" if x >= 1000000 else
                  "Macro" if x >= 500000 else
                  "Mid" if x >= 100000 else
                  "Micro" if x >= 10000 else "Nano"
    )
    
    # Virality index
    trust_pdf["virality_index"] = np.where(
        trust_pdf["followers_count"] > 0,
        trust_pdf.get("favorites_count", trust_pdf["followers_count"] * 10) / trust_pdf["followers_count"],
        0
    )
    
    # =========================================================================
    # STEP 4: Build Scorecard
    # =========================================================================
    print("\n" + "-"*60)
    print("📝 STEP 4: Building kol_scorecard")
    print("-"*60)
    
    # Select final columns
    scorecard_cols = [
        "kol_id", "platform", "tier",
        "followers_count", "following_count", "post_count",
        "trust_score", "success_score", "final_score",
        "virality_index", "verified"
    ]
    
    # Add optional columns if available
    for col in ["username", "display_name", "video_views", "content_count", "engagement_rate"]:
        if col in trust_pdf.columns:
            scorecard_cols.append(col)
    
    scorecard_pdf = trust_pdf[[c for c in scorecard_cols if c in trust_pdf.columns]].copy()
    scorecard_pdf["inference_timestamp"] = datetime.now(timezone.utc).isoformat()
    scorecard_pdf["model_version"] = f"trust:{model_info.get('trust', {}).get('type', 'unknown')[:20]}"
    
    # Add ranking
    scorecard_pdf = scorecard_pdf.sort_values("final_score", ascending=False)
    scorecard_pdf["rank"] = range(1, len(scorecard_pdf) + 1)
    
    print(f"   ✅ Built scorecard for {len(scorecard_pdf)} KOLs")
    
    # Show top 10
    print("\n   📊 Top 10 KOLs by Final Score:")
    print(scorecard_pdf[["rank", "kol_id", "tier", "trust_score", "success_score", "final_score"]].head(10).to_string(index=False))
    
    # =========================================================================
    # STEP 5: Save to Gold Layer
    # =========================================================================
    print("\n" + "-"*60)
    print("💾 STEP 5: Saving to Gold Layer")
    print("-"*60)
    
    # Convert back to Spark DataFrame
    scorecard_spark = spark.createDataFrame(scorecard_pdf)
    
    output_path = f"{GOLD_PATH}/kol_scorecard"
    (scorecard_spark
        .coalesce(1)
        .write
        .mode("overwrite")
        .parquet(output_path))
    
    print(f"   ✅ Saved to: {output_path}")
    
    # Verify
    verify = spark.read.parquet(output_path)
    print(f"   ✅ Verified: {verify.count()} records")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("📊 BATCH INFERENCE SUMMARY")
    print("="*70)
    print(f"   Total KOLs: {len(scorecard_pdf)}")
    print(f"   Trust Model: {model_info.get('trust', {}).get('type', 'Unknown')}")
    print(f"   Success Model: {model_info.get('success', {}).get('type', 'Unknown')}")
    print(f"\n   Score Distribution:")
    print(f"      Trust:   avg={scorecard_pdf['trust_score'].mean():.1f}, std={scorecard_pdf['trust_score'].std():.1f}")
    print(f"      Success: avg={scorecard_pdf['success_score'].mean():.1f}, std={scorecard_pdf['success_score'].std():.1f}")
    print(f"      Final:   avg={scorecard_pdf['final_score'].mean():.1f}, std={scorecard_pdf['final_score'].std():.1f}")
    print(f"\n   Tier Distribution:")
    for tier in ["Mega", "Macro", "Mid", "Micro", "Nano"]:
        count = (scorecard_pdf["tier"] == tier).sum()
        if count > 0:
            print(f"      {tier}: {count}")
    print(f"\n   Output: {output_path}")
    print(f"   Next Step: Run gold_to_redis_sync.py to sync to Redis")
    print("="*70)
    
    spark.stop()
    return scorecard_pdf


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    scorecard = run_batch_inference()
    
    if scorecard is not None:
        print(f"\n✅ Batch inference completed successfully!")
    else:
        print(f"\n❌ Batch inference failed")
