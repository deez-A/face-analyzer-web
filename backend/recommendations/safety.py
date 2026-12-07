from __future__ import annotations

from dataclasses import dataclass

from .schemas import RecommendationInput


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    must_refer_doctor: bool
    must_show_disclaimer: bool
    blocked_topics: tuple[str, ...]
    mandatory_messages: tuple[str, ...]


class SafetyRuleEngine:
    """
    Deterministic safety layer for skincare recommendations.

    This layer does not diagnose or prescribe treatment.
    It only determines safety constraints that downstream
    recommendation generation must follow.
    """

    def evaluate(self, recommendation: RecommendationInput) -> SafetyDecision:
        blocked_topics: list[str] = [
            "prescription dosing",
            "self-prescribed systemic antibiotics",
        ]

        mandatory_messages: list[str] = []

        must_refer_doctor = False

        if recommendation.severity in {"Severe", "Very Severe"}:
            must_refer_doctor = True
            mandatory_messages.append(
                "Consider consulting a dermatologist for "
                "further evaluation and management."
            )

        if recommendation.severity == "Very Severe":
            mandatory_messages.append(
                "The system indicates a high severity level "
                "based on the number of detected lesions and does not constitute "
                "a clinical diagnosis."
            )

        return SafetyDecision(
            must_refer_doctor=must_refer_doctor,
            must_show_disclaimer=True,
            blocked_topics=tuple(blocked_topics),
            mandatory_messages=tuple(mandatory_messages),
        )
