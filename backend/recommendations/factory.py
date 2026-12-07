"""Factory for recommendation service initialization."""

from __future__ import annotations

from .service import RecommendationService


def create_recommendation_service() -> RecommendationService:
    """Create the deterministic recommendation service."""

    return RecommendationService()
