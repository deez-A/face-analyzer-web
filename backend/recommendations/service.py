from __future__ import annotations

import json
import logging
from importlib.resources import files
from typing import TYPE_CHECKING, TypedDict, cast

from ..inference.models import RecommendationResult, RecommendationSectionView
from .safety import SafetyRuleEngine
from .schemas import RecommendationInput

if TYPE_CHECKING:
    from .llm.service import LLMRecommendationService


logger = logging.getLogger(__name__)


class RecommendationPayload(TypedDict):
    summary: str
    sections: list[RecommendationSectionView]


ProductMap = dict[
    str,
    dict[str, RecommendationPayload],
]


class RecommendationService:
    def __init__(
        self,
        llm_service: LLMRecommendationService | None = None,
    ) -> None:
        data_root = files("backend.recommendations.data")

        product_path = data_root.joinpath("product_recommendations.json")

        lifestyle_path = data_root.joinpath("lifestyle_recommendations.json")

        self._product_map = cast(
            ProductMap,
            json.loads(product_path.read_text(encoding="utf-8")),
        )

        self._lifestyle = cast(
            RecommendationPayload,
            json.loads(lifestyle_path.read_text(encoding="utf-8")),
        )

        self._safety = SafetyRuleEngine()
        self._llm_service = llm_service

    def product(
        self,
        recommendation: RecommendationInput,
    ) -> RecommendationResult:
        static_result = self._static_product(recommendation)

        static_result = self._apply_safety(
            static_result,
            recommendation,
        )

        if self._llm_service is None:
            return static_result

        try:
            llm_result = self._llm_service.generate(recommendation)

            generated_result = RecommendationResult(
                summary=llm_result.summary,
                sections=[section.to_dict() for section in llm_result.sections],
            )

            return self._apply_safety(
                generated_result,
                recommendation,
            )

        except Exception:
            logger.exception(
                "LLM recommendation generation failed. Using static fallback."
            )

            return static_result

    def _static_product(
        self,
        recommendation: RecommendationInput,
    ) -> RecommendationResult:
        skin_key = recommendation.skin_type.title()

        payload = self._product_map.get(
            recommendation.severity,
            {},
        ).get(skin_key)

        if payload is None:
            return RecommendationResult(
                summary=("No product recommendation is available for this result."),
                sections=[],
            )

        return RecommendationResult(
            summary=payload["summary"],
            sections=list(payload["sections"]),
        )

    def _apply_safety(
        self,
        result: RecommendationResult,
        recommendation: RecommendationInput,
    ) -> RecommendationResult:
        safety = self._safety.evaluate(recommendation)

        sections = [dict(section) for section in result.sections]

        safety_items: list[str] = []

        for message in safety.mandatory_messages:
            if not any(message in section["items"] for section in sections):
                safety_items.append(message)

        if safety.must_show_disclaimer:
            disclaimer = (
                "This recommendation is educational information "
                "based on the system analysis and does not replace "
                "clinical diagnosis, examination, or treatment by "
                "a qualified healthcare professional."
            )
        else:
            disclaimer = ""

        if safety_items or disclaimer:
            sections.append(
                {
                    "title": "Safety Notes",
                    "items": safety_items
                    or [("Use these recommendations as general educational guidance.")],
                    "note": disclaimer,
                }
            )

        return RecommendationResult(
            summary=result.summary,
            sections=sections,
        )

    def lifestyle(
        self,
        recommendation: RecommendationInput | None = None,
    ) -> RecommendationResult:
        result = RecommendationResult(
            summary=self._lifestyle["summary"],
            sections=list(self._lifestyle["sections"]),
        )

        if recommendation is None:
            return result

        return self._apply_safety(
            result,
            recommendation,
        )
