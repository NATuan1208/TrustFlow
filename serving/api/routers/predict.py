"""
============================================================================
FastAPI Prediction Router - Production Ready
============================================================================
DESIGN PRINCIPLES:
1. Model loaded ONCE at startup (Singleton pattern)
2. LightGBM + Optuna for Trust Score (Chapter 4.2.7)
3. Hybrid Rule-based + Proxy Metrics for Success Score
4. Trending Score read from Redis (computed by Spark Streaming)

Architecture:
    - Trust Score: LightGBM Binary Classifier (P(trustworthy) * 100)
    - Success Score: Rule-based heuristics (no sales data available)
    - Trending Score: From Redis (Velocity algorithm in Spark)
    - Composite Score: Weighted combination

Author: KOL Analytics Team
Date: 2026-02 (Production Refactor)
============================================================================
"""

import os
import math
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

# ============================================================================
# LOGGING
# ============================================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PredictRouter")

router = APIRouter()

# ============================================================================
# CONFIGURATION
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODEL_ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_LOAD_STRATEGY = os.getenv("MODEL_LOAD_STRATEGY", "local_first")
SUCCESS_SCORE_MODE = os.getenv("SUCCESS_SCORE_MODE", "hybrid")

# Feature columns for Trust Score model
TRUST_FEATURE_COLUMNS = [
    'log_followers', 'log_following', 'log_posts', 'log_favorites', 'log_account_age',
    'followers_following_ratio_capped', 'posts_per_day_capped',
    'engagement_rate', 'activity_score', 'profile_completeness',
    'followers_per_day', 'posts_per_follower', 'following_per_day',
    'high_activity_flag', 'low_engagement_high_posts',
    'default_profile_score', 'suspicious_growth', 'fake_follower_indicator',
    'followers_tier', 'account_age_tier', 'activity_tier',
    'verified_followers_interaction', 'profile_engagement_interaction',
    'age_activity_interaction', 'bio_length_norm',
    'has_bio', 'has_url', 'has_profile_image', 'verified'
]


# ============================================================================
# PYDANTIC MODELS
# ============================================================================
class KOLFeatures(BaseModel):
    """Raw KOL profile features for prediction"""
    kol_id: str = Field(..., description="Unique KOL identifier")
    followers_count: int = Field(..., ge=0)
    following_count: int = Field(..., ge=0)
    post_count: int = Field(..., ge=0)
    favorites_count: int = Field(0, ge=0, description="Total likes received")
    account_age_days: int = Field(..., ge=1)
    verified: bool = Field(False)
    has_bio: bool = Field(True)
    has_url: bool = Field(False)
    has_profile_image: bool = Field(True)
    bio_length: int = Field(0, ge=0)
    
    # Optional engagement metrics for Success Score
    avg_video_views: Optional[int] = Field(None, ge=0)
    avg_video_likes: Optional[int] = Field(None, ge=0)
    avg_video_comments: Optional[int] = Field(None, ge=0)
    video_count_30d: Optional[int] = Field(None, ge=0)


class TrustScoreResponse(BaseModel):
    """Trust Score prediction response"""
    kol_id: str
    trust_score: float = Field(..., ge=0, le=100)
    is_trustworthy: bool
    confidence: float = Field(..., ge=0, le=1)
    risk_level: str
    model_version: str
    timestamp: str


class SuccessScoreResponse(BaseModel):
    """Success Score prediction response"""
    kol_id: str
    success_score: float = Field(..., ge=0, le=100)
    success_label: str  # Low, Medium, High
    confidence: float = Field(..., ge=0, le=1)
    factors: Dict[str, float]  # Contributing factors
    method: str = "hybrid_rule_based"
    fallback_used: bool = False
    reason_code: Optional[str] = None
    timestamp: str


class CompositeScoreResponse(BaseModel):
    """All three scores combined"""
    kol_id: str
    trust_score: Optional[float] = None
    success_score: Optional[float] = None
    trending_score: Optional[float] = None
    composite_score: Optional[float] = None
    trust_level: Optional[str] = None
    success_label: Optional[str] = None
    trending_label: Optional[str] = None
    timestamp: str


class BatchPredictRequest(BaseModel):
    """Batch prediction request"""
    kols: List[KOLFeatures]


class BatchPredictResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[TrustScoreResponse]
    total: int
    processing_time_ms: float


# ============================================================================
# SINGLETON MODEL LOADER (CRITICAL - Load ONCE at startup)
# ============================================================================
class ModelRegistry:
    """
    Singleton model registry.
    Models are loaded ONCE at application startup, NOT per request.
    
    This is CRITICAL for production performance.
    """
    
    _instance = None
    _trust_model = None
    _trust_model_version = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self):
        """Load all models at startup"""
        if self._initialized:
            return
        
        logger.info("🔄 Initializing Model Registry (Singleton)...")
        
        # Load Trust Score model
        self._load_trust_model()
        
        self._initialized = True
        logger.info("✅ Model Registry initialized")
    
    def _load_trust_model(self):
        """Load LightGBM Trust Score model from local path"""
        import joblib
        
        # Priority order for model files
        model_paths = [
            MODEL_ARTIFACTS_DIR / "trust" / "lgbm_optuna_model.pkl",
            MODEL_ARTIFACTS_DIR / "trust" / "lgbm_trust_classifier_latest.joblib",
            MODEL_ARTIFACTS_DIR / "trust" / "xgb_trust_classifier_latest.joblib",
        ]
        
        for path in model_paths:
            if path.exists():
                try:
                    self._trust_model = joblib.load(path)
                    self._trust_model_version = f"local:{path.name}"
                    logger.info(f"✅ Loaded Trust model: {path}")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")
        
        logger.warning("⚠️ No Trust model found, predictions will fail")
    
    @property
    def trust_model(self):
        if not self._initialized:
            self.initialize()
        return self._trust_model
    
    @property
    def trust_model_version(self):
        if not self._initialized:
            self.initialize()
        return self._trust_model_version or "unknown"
    
    @property
    def is_ready(self) -> bool:
        return self._trust_model is not None


# Global singleton instance
model_registry = ModelRegistry()


# Dependency injection for FastAPI
def get_model_registry() -> ModelRegistry:
    """Get the singleton model registry"""
    if not model_registry._initialized:
        model_registry.initialize()
    return model_registry


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
def engineer_trust_features(raw: KOLFeatures) -> np.ndarray:
    """
    Convert raw KOL features to engineered features for Trust Score model.
    Must match the feature columns used during training.
    """
    # Log transforms
    log_followers = math.log(raw.followers_count + 1)
    log_following = math.log(raw.following_count + 1)
    log_posts = math.log(raw.post_count + 1)
    log_favorites = math.log(raw.favorites_count + 1)
    log_account_age = math.log(raw.account_age_days + 1)
    
    # Ratio features
    ff_ratio = raw.followers_count / max(raw.following_count, 1)
    followers_following_ratio_capped = min(ff_ratio, 10000)
    posts_per_day = raw.post_count / max(raw.account_age_days, 1)
    posts_per_day_capped = min(posts_per_day, 50)
    
    # Behavioral scores
    engagement_rate = raw.favorites_count / max(raw.post_count, 1)
    activity_score = (raw.post_count + raw.favorites_count) / max(raw.account_age_days, 1)
    profile_completeness = (int(raw.has_bio) + int(raw.has_url) + int(raw.has_profile_image)) / 3.0
    followers_per_day = raw.followers_count / max(raw.account_age_days, 1)
    posts_per_follower = raw.post_count / max(raw.followers_count, 1)
    following_per_day = raw.following_count / max(raw.account_age_days, 1)
    
    # Suspicious indicators
    high_activity_flag = 1.0 if posts_per_day > 20 else 0.0
    low_engagement_high_posts = 1.0 if (raw.post_count > 1000 and engagement_rate < 0.5) else 0.0
    default_profile_score = 1.0 - profile_completeness
    suspicious_growth = 1.0 if (followers_per_day > 100 and raw.account_age_days < 180) else 0.0
    fake_follower_indicator = 1.0 if (raw.followers_count > 10000 and engagement_rate < 0.1) else 0.0
    
    # Categorical tiers
    if raw.followers_count < 1000:
        followers_tier = 0
    elif raw.followers_count < 10000:
        followers_tier = 1
    elif raw.followers_count < 100000:
        followers_tier = 2
    elif raw.followers_count < 1000000:
        followers_tier = 3
    else:
        followers_tier = 4
    
    if raw.account_age_days < 365:
        account_age_tier = 0
    elif raw.account_age_days < 730:
        account_age_tier = 1
    elif raw.account_age_days < 1825:
        account_age_tier = 2
    else:
        account_age_tier = 3
    
    if posts_per_day < 0.1:
        activity_tier = 0
    elif posts_per_day < 1:
        activity_tier = 1
    elif posts_per_day < 5:
        activity_tier = 2
    else:
        activity_tier = 3
    
    # Interaction features
    verified_followers_interaction = float(raw.verified) * log_followers
    profile_engagement_interaction = profile_completeness * engagement_rate
    age_activity_interaction = log_account_age * activity_score
    bio_length_norm = min(raw.bio_length / 200.0, 1.0)
    
    # Build feature vector (MUST match training order)
    features = np.array([
        log_followers, log_following, log_posts, log_favorites, log_account_age,
        followers_following_ratio_capped, posts_per_day_capped,
        engagement_rate, activity_score, profile_completeness,
        followers_per_day, posts_per_follower, following_per_day,
        high_activity_flag, low_engagement_high_posts,
        default_profile_score, suspicious_growth, fake_follower_indicator,
        followers_tier, account_age_tier, activity_tier,
        verified_followers_interaction, profile_engagement_interaction,
        age_activity_interaction, bio_length_norm,
        float(raw.has_bio), float(raw.has_url), float(raw.has_profile_image), float(raw.verified)
    ]).reshape(1, -1)
    
    return features


# ============================================================================
# SUCCESS SCORE - HYBRID RULE-BASED (Chapter 4.2.7)
# ============================================================================
def calculate_success_score_hybrid(raw: KOLFeatures) -> Dict[str, Any]:
    """
    Calculate Success Score using Hybrid Rule-based + Proxy Metrics.
    
    Since we don't have actual sales data, we use proxy metrics:
    1. Engagement Quality Score (weighted engagement rate)
    2. Consistency Score (posting frequency stability)
    3. Growth Potential Score (follower growth indicators)
    4. Reach Score (audience size normalized)
    
    Final Score = weighted combination of these factors.
    """
    factors = {}
    
    # 1. Engagement Quality Score (0-30 points)
    engagement_rate = raw.favorites_count / max(raw.post_count, 1)
    comments_rate = (raw.avg_video_comments or 0) / max(raw.avg_video_views or 1, 1)
    
    # Higher engagement = better quality audience
    engagement_quality = min(30, engagement_rate * 0.5 + comments_rate * 100)
    factors["engagement_quality"] = round(engagement_quality, 2)
    
    # 2. Consistency Score (0-25 points)
    posts_per_day = raw.post_count / max(raw.account_age_days, 1)
    recent_posts = raw.video_count_30d or 0
    
    # Ideal posting: 0.5-3 posts per day
    if 0.5 <= posts_per_day <= 3:
        consistency = 25
    elif posts_per_day < 0.5:
        consistency = posts_per_day * 50  # Linear up to 0.5
    else:
        consistency = max(0, 25 - (posts_per_day - 3) * 5)  # Penalty for spam
    
    # Bonus for recent activity
    if recent_posts >= 10:
        consistency = min(25, consistency + 5)
    
    factors["consistency"] = round(consistency, 2)
    
    # 3. Growth Potential Score (0-25 points)
    followers_per_day = raw.followers_count / max(raw.account_age_days, 1)
    ff_ratio = raw.followers_count / max(raw.following_count, 1)
    
    # High ff_ratio + steady growth = good potential
    if ff_ratio > 10:
        growth_base = 15
    elif ff_ratio > 5:
        growth_base = 10
    elif ff_ratio > 2:
        growth_base = 5
    else:
        growth_base = 2
    
    growth_rate_bonus = min(10, followers_per_day / 10)
    growth_potential = growth_base + growth_rate_bonus
    factors["growth_potential"] = round(growth_potential, 2)
    
    # 4. Reach Score (0-20 points)
    # Logarithmic scale for follower count
    log_followers = math.log10(raw.followers_count + 1)
    reach = min(20, log_followers * 4)  # 10K = 16, 100K = 20
    factors["reach"] = round(reach, 2)
    
    # Calculate total score
    total_score = (
        factors["engagement_quality"] +
        factors["consistency"] +
        factors["growth_potential"] +
        factors["reach"]
    )
    
    # Normalize to 0-100
    success_score = min(100, total_score)
    
    # Determine label
    if success_score >= 70:
        label = "High"
    elif success_score >= 40:
        label = "Medium"
    else:
        label = "Low"
    
    # Confidence based on data completeness
    confidence = 0.6  # Base confidence for rule-based
    if raw.avg_video_views is not None:
        confidence += 0.2
    if raw.video_count_30d is not None:
        confidence += 0.2
    
    result = {
        "success_score": round(success_score, 2),
        "success_label": label,
        "confidence": round(confidence, 2),
        "factors": factors,
        "fallback_used": False,
        "reason_code": None,
        "method": "hybrid_rule_based",
    }

    has_history = all(
        v is not None
        for v in [raw.avg_video_views, raw.avg_video_likes, raw.avg_video_comments, raw.video_count_30d]
    )
    tier = "tier2_heuristic_partial" if has_history else "tier3_heuristic_coldstart"
    logger.info(
        "success_score path=heuristic tier=%s kol_id=%s score=%.2f confidence=%.2f",
        tier,
        raw.kol_id,
        result["success_score"],
        result["confidence"],
    )
    return result


def calculate_success_score_shap_weighted(raw: KOLFeatures) -> Dict[str, Any]:
    """
    Approximate SHAP-weighted success score using stable proxy components.

    The weights reflect feature contribution order observed in offline analysis:
    engagement > reach > consistency > growth potential.
    """
    engagement_rate = raw.favorites_count / max(raw.post_count, 1)
    comments_rate = (raw.avg_video_comments or 0) / max(raw.avg_video_views or 1, 1)
    posts_per_day = raw.post_count / max(raw.account_age_days, 1)
    followers_per_day = raw.followers_count / max(raw.account_age_days, 1)
    ff_ratio = raw.followers_count / max(raw.following_count, 1)

    # Normalized proxy components in [0, 100].
    engagement_component = min(100.0, max(0.0, engagement_rate * 0.9 + comments_rate * 180.0))
    reach_component = min(100.0, math.log10(raw.followers_count + 1) * 20.0)
    consistency_component = min(100.0, max(0.0, 100.0 - abs(posts_per_day - 1.5) * 30.0))
    growth_component = min(100.0, max(0.0, ff_ratio * 5.0 + followers_per_day * 0.2))

    # SHAP-style global weighting from offline feature attribution.
    w_eng, w_reach, w_cons, w_growth = 0.38, 0.27, 0.20, 0.15
    success_score = (
        w_eng * engagement_component
        + w_reach * reach_component
        + w_cons * consistency_component
        + w_growth * growth_component
    )
    success_score = round(min(100.0, max(0.0, success_score)), 2)

    if success_score >= 70:
        label = "High"
    elif success_score >= 40:
        label = "Medium"
    else:
        label = "Low"

    has_full_history = all(
        v is not None
        for v in [raw.avg_video_views, raw.avg_video_likes, raw.avg_video_comments, raw.video_count_30d]
    )
    sparse_history = (raw.video_count_30d or 0) < 3

    if not has_full_history:
        tier = "tier3_shap_coldstart"
        confidence = 0.52
        reason_code = "missing_history"
        fallback_used = True
    elif sparse_history:
        tier = "tier2_shap_partial"
        confidence = 0.62
        reason_code = "sparse_history"
        fallback_used = True
    else:
        tier = "tier1_shap_full"
        confidence = 0.74
        reason_code = None
        fallback_used = False

    factors = {
        "engagement_component": round(engagement_component, 2),
        "reach_component": round(reach_component, 2),
        "consistency_component": round(consistency_component, 2),
        "growth_component": round(growth_component, 2),
        "w_engagement": w_eng,
        "w_reach": w_reach,
        "w_consistency": w_cons,
        "w_growth": w_growth,
    }

    logger.info(
        "success_score path=shap_weighted tier=%s kol_id=%s score=%.2f confidence=%.2f",
        tier,
        raw.kol_id,
        success_score,
        confidence,
    )

    return {
        "success_score": success_score,
        "success_label": label,
        "confidence": confidence,
        "factors": factors,
        "fallback_used": fallback_used,
        "reason_code": reason_code,
        "method": "shap_weighted_proxy",
    }


def calculate_success_score_robust(raw: KOLFeatures) -> Dict[str, Any]:
    """
    Robust Success Score wrapper for sparse/missing historical signals.

    If historical metrics are missing (common in cold-start), blend the hybrid
    score with conservative priors to avoid brittle behavior and overconfidence.
    """
    mode = os.getenv("SUCCESS_SCORE_MODE", SUCCESS_SCORE_MODE).lower()
    if mode == "shap_weighted":
        return calculate_success_score_shap_weighted(raw)

    base = calculate_success_score_hybrid(raw)

    history_missing = any(
        v is None for v in [
            raw.avg_video_views,
            raw.avg_video_likes,
            raw.avg_video_comments,
            raw.video_count_30d,
        ]
    )
    history_sparse = (raw.video_count_30d or 0) < 3

    if not history_missing and not history_sparse:
        logger.info(
            "success_score path=heuristic tier=tier2_full_history kol_id=%s score=%.2f confidence=%.2f",
            raw.kol_id,
            base["success_score"],
            base["confidence"],
        )
        return base

    # Conservative priors: keep score stable when historical telemetry is weak.
    prior_reach = min(100.0, math.log10(raw.followers_count + 1) * 20.0)
    prior_activity = min(100.0, (raw.post_count / max(raw.account_age_days, 1)) * 20.0)
    fallback_prior = 0.65 * prior_reach + 0.35 * prior_activity

    blended_score = 0.75 * base["success_score"] + 0.25 * fallback_prior
    blended_score = round(min(100.0, max(0.0, blended_score)), 2)

    if blended_score >= 70:
        label = "High"
    elif blended_score >= 40:
        label = "Medium"
    else:
        label = "Low"

    reason_code = "missing_history" if history_missing else "sparse_history"
    confidence_cap = 0.55 if history_missing else 0.65
    confidence = round(min(base["confidence"], confidence_cap), 2)

    factors = dict(base["factors"])
    factors["fallback_prior"] = round(fallback_prior, 2)

    result = {
        "success_score": blended_score,
        "success_label": label,
        "confidence": confidence,
        "factors": factors,
        "fallback_used": True,
        "reason_code": reason_code,
        "method": "hybrid_rule_based_blended_fallback",
    }

    logger.info(
        "success_score path=heuristic_fallback tier=tier3_blended kol_id=%s score=%.2f confidence=%.2f reason=%s",
        raw.kol_id,
        result["success_score"],
        result["confidence"],
        reason_code,
    )
    return result


def get_risk_level(trust_score: float) -> str:
    """Convert trust score to risk level"""
    if trust_score >= 80:
        return "low"
    elif trust_score >= 60:
        return "moderate"
    elif trust_score >= 40:
        return "elevated"
    else:
        return "high"


# ============================================================================
# API ENDPOINTS
# ============================================================================

@router.get("/status")
async def get_model_status(registry: ModelRegistry = Depends(get_model_registry)):
    """Get model loading status"""
    return {
        "status": "ready" if registry.is_ready else "not_ready",
        "trust_model_loaded": registry.trust_model is not None,
        "trust_model_version": registry.trust_model_version,
        "strategy": MODEL_LOAD_STRATEGY,
    }


@router.post("/trust", response_model=TrustScoreResponse)
async def predict_trust_score(
    request: KOLFeatures,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """
    Predict Trust Score for a single KOL.
    
    Uses LightGBM model optimized with Optuna (Chapter 4.2.7).
    Returns trust score (0-100) and risk level.
    """
    if not registry.is_ready:
        raise HTTPException(status_code=503, detail="Trust model not loaded")
    
    try:
        # Engineer features
        features = engineer_trust_features(request)
        
        # Predict using cached model
        model = registry.trust_model
        
        if hasattr(model, 'predict_proba'):
            # sklearn-style classifier
            proba = model.predict_proba(features)[0]
            trust_proba = float(proba[0])  # P(trustworthy)
        else:
            # LightGBM Booster returns P(fake/bot)
            fake_proba = model.predict(features)[0]
            trust_proba = 1.0 - float(fake_proba)
        
        trust_score = trust_proba * 100
        
        return TrustScoreResponse(
            kol_id=request.kol_id,
            trust_score=round(trust_score, 2),
            is_trustworthy=trust_score >= 50,
            confidence=round(max(trust_proba, 1 - trust_proba), 4),
            risk_level=get_risk_level(trust_score),
            model_version=registry.trust_model_version,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Trust prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/success", response_model=SuccessScoreResponse)
async def predict_success_score(request: KOLFeatures):
    """
    Predict Success Score using Hybrid Rule-based approach.
    
    Since actual sales data is not available (TikTok Shop API limitation),
    we use proxy metrics and heuristics based on engagement quality,
    consistency, growth potential, and reach.
    """
    try:
        result = calculate_success_score_robust(request)
        logger.info(
            "success_endpoint source=%s fallback_used=%s reason_code=%s kol_id=%s",
            result.get("method", "hybrid_rule_based"),
            result.get("fallback_used", False),
            result.get("reason_code"),
            request.kol_id,
        )
        
        return SuccessScoreResponse(
            kol_id=request.kol_id,
            success_score=result["success_score"],
            success_label=result["success_label"],
            confidence=result["confidence"],
            factors=result["factors"],
            method=result.get("method", "hybrid_rule_based"),
            fallback_used=result.get("fallback_used", False),
            reason_code=result.get("reason_code"),
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        logger.error(f"Success prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/trust/batch", response_model=BatchPredictResponse)
async def predict_trust_batch(
    request: BatchPredictRequest,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """Batch Trust Score prediction"""
    if not registry.is_ready:
        raise HTTPException(status_code=503, detail="Trust model not loaded")
    
    start_time = time.time()
    predictions = []
    
    for kol in request.kols:
        features = engineer_trust_features(kol)
        model = registry.trust_model

        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            trust_proba = float(proba[0])
        else:
            fake_proba = model.predict(features)[0]
            trust_proba = 1.0 - float(fake_proba)
        
        trust_score = trust_proba * 100
        
        predictions.append(TrustScoreResponse(
            kol_id=kol.kol_id,
            trust_score=round(trust_score, 2),
            is_trustworthy=trust_score >= 50,
            confidence=round(max(trust_proba, 1 - trust_proba), 4),
            risk_level=get_risk_level(trust_score),
            model_version=registry.trust_model_version,
            timestamp=datetime.now().isoformat()
        ))
    
    return BatchPredictResponse(
        predictions=predictions,
        total=len(predictions),
        processing_time_ms=round((time.time() - start_time) * 1000, 2)
    )


@router.post("/composite", response_model=CompositeScoreResponse)
async def predict_composite_score(
    request: KOLFeatures,
    registry: ModelRegistry = Depends(get_model_registry)
):
    """
    Get all three scores (Trust, Success, Trending) combined.
    
    Trending Score is read from Redis (computed by Spark Streaming).
    Trust and Success are computed on-demand.
    """
    import redis
    
    result = CompositeScoreResponse(
        kol_id=request.kol_id,
        timestamp=datetime.now().isoformat()
    )
    
    # 1. Trust Score (LightGBM model)
    if registry.is_ready:
        try:
            features = engineer_trust_features(request)
            model = registry.trust_model
            
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(features)[0]
                trust_proba = float(proba[0])
            else:
                fake_proba = model.predict(features)[0]
                trust_proba = 1.0 - float(fake_proba)
            
            result.trust_score = round(trust_proba * 100, 2)
            result.trust_level = get_risk_level(result.trust_score)
        except Exception as e:
            logger.warning(f"Trust score failed: {e}")
    
    # 2. Success Score (Rule-based)
    try:
        success_result = calculate_success_score_robust(request)
        result.success_score = success_result["success_score"]
        result.success_label = success_result["success_label"]
        logger.info(
            "composite_success source=%s fallback_used=%s reason_code=%s kol_id=%s",
            success_result.get("method", "hybrid_rule_based"),
            success_result.get("fallback_used", False),
            success_result.get("reason_code"),
            request.kol_id,
        )
    except Exception as e:
        logger.warning(f"Success score failed: {e}")
    
    # 3. Trending Score (from Redis - Spark Streaming)
    try:
        redis_host = os.getenv("REDIS_HOST", "redis")
        redis_port = int(os.getenv("REDIS_PORT", "6379"))
        
        r = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
        trending_data = r.hgetall(f"trending:tiktok:{request.kol_id}")
        
        if trending_data:
            result.trending_score = float(trending_data.get("trending_score", 0))
            result.trending_label = trending_data.get("trending_label", "Cold")
        r.close()
    except Exception as e:
        logger.warning(f"Trending score fetch failed: {e}")
    
    # 4. Composite Score (weighted average)
    scores = []
    weights = []
    
    if result.trust_score is not None:
        scores.append(result.trust_score)
        weights.append(0.25)
    if result.success_score is not None:
        scores.append(result.success_score)
        weights.append(0.35)
    if result.trending_score is not None:
        scores.append(result.trending_score)
        weights.append(0.40)
    
    if scores:
        # Normalize weights
        total_weight = sum(weights)
        result.composite_score = round(
            sum(s * w for s, w in zip(scores, weights)) / total_weight, 2
        )
    
    return result


# ============================================================================
# STARTUP EVENT - Initialize models
# ============================================================================
def initialize_models():
    """Initialize models at application startup"""
    model_registry.initialize()
