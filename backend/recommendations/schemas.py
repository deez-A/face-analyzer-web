from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_SEVERITIES = (
    "None",
    "Mild",
    "Moderate",
    "Severe",
    "Very Severe",
)

SUPPORTED_SKIN_TYPES = (
    "Dry",
    "Normal",
    "Oily",
)

SUPPORTED_LESION_TYPES = (
    "papules",
    "pustules",
    "nodules",
)


@dataclass(frozen=True, slots=True)
class RecommendationInput:
    """
    Structured input produced by the Face Analyzer
    and consumed by the recommendation system.
    """

    severity: str
    skin_type: str
    skin_confidence: float
    lesion_counts: dict[str, int]

    def __post_init__(self) -> None:
        if self.severity not in SUPPORTED_SEVERITIES:
            raise ValueError(f"Unsupported acne severity: {self.severity}")

        if self.skin_type not in SUPPORTED_SKIN_TYPES:
            raise ValueError(f"Unsupported skin type: {self.skin_type}")

        if not 0.0 <= self.skin_confidence <= 1.0:
            raise ValueError("Skin confidence must be between 0 and 1.")

        for lesion_type in SUPPORTED_LESION_TYPES:
            count = self.lesion_counts.get(lesion_type, 0)

            if not isinstance(count, int):
                raise TypeError(f"{lesion_type} count must be an integer.")

            if count < 0:
                raise ValueError(f"{lesion_type} count cannot be negative.")

    @property
    def total_lesions(self) -> int:
        return sum(
            self.lesion_counts.get(lesion_type, 0)
            for lesion_type in SUPPORTED_LESION_TYPES
        )

    def to_dict(self) -> dict:
        return {
            "acne": {
                "severity": self.severity,
                "total_lesions": self.total_lesions,
                "papules": self.lesion_counts.get("papules", 0),
                "pustules": self.lesion_counts.get("pustules", 0),
                "nodules": self.lesion_counts.get("nodules", 0),
            },
            "skin": {
                "type": self.skin_type,
                "confidence": self.skin_confidence,
            },
        }
