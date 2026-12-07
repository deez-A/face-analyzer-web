from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from .schemas import SUPPORTED_SEVERITIES, RecommendationInput

SUPPORTED_LLM_USAGE = (
    "context_only",
    "user_facing",
    "user_facing_with_caution",
    "professional_context",
    "safety_only",
    "professional_referral_only",
    "restriction",
)

SUPPORTED_SAFETY_LEVELS = (
    "low",
    "moderate",
    "high",
    "restricted",
)


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    id: str
    source_id: str
    topic: str
    category: str
    statement: str
    strength: str | None
    certainty: str | None
    applicable_system_severities: tuple[str, ...]
    llm_usage: str
    safety_level: str
    constraints: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceItem:
        return cls(
            id=str(payload["id"]),
            source_id=str(payload["source_id"]),
            topic=str(payload["topic"]),
            category=str(payload["category"]),
            statement=str(payload["statement"]),
            strength=payload.get("strength"),
            certainty=payload.get("certainty"),
            applicable_system_severities=tuple(
                payload.get("applicable_system_severities", [])
            ),
            llm_usage=str(payload["llm_usage"]),
            safety_level=str(payload["safety_level"]),
            constraints=tuple(payload.get("constraints", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "topic": self.topic,
            "category": self.category,
            "statement": self.statement,
            "strength": self.strength,
            "certainty": self.certainty,
            "applicable_system_severities": list(self.applicable_system_severities),
            "llm_usage": self.llm_usage,
            "safety_level": self.safety_level,
            "constraints": list(self.constraints),
        }


class EvidenceKnowledgeBase:
    def __init__(self) -> None:
        data_root = files("backend.recommendations.data")
        evidence_path = data_root.joinpath("medical_evidence.json")

        payload = json.loads(evidence_path.read_text(encoding="utf-8"))

        self._metadata = payload.get("metadata", {})
        self._items = tuple(
            EvidenceItem.from_dict(item) for item in payload.get("evidence", [])
        )

        self._validate()

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    @property
    def items(self) -> tuple[EvidenceItem, ...]:
        return self._items

    def get(self, evidence_id: str) -> EvidenceItem | None:
        for item in self._items:
            if item.id == evidence_id:
                return item

        return None

    def _validate(self) -> None:
        if not self._items:
            raise ValueError(
                "The medical evidence knowledge base must contain evidence items."
            )

        source_ids = {source["id"] for source in self._metadata.get("sources", [])}

        evidence_ids: set[str] = set()

        for item in self._items:
            if not item.id:
                raise ValueError("Every evidence item must have a non-empty ID.")

            if item.id in evidence_ids:
                raise ValueError(f"Duplicate evidence ID: {item.id}")

            evidence_ids.add(item.id)

            if item.source_id not in source_ids:
                raise ValueError(
                    f"Unknown source ID '{item.source_id}' for evidence '{item.id}'."
                )

            if not item.statement.strip():
                raise ValueError(f"Evidence '{item.id}' has an empty statement.")

            if item.llm_usage not in SUPPORTED_LLM_USAGE:
                raise ValueError(
                    f"Unsupported LLM usage '{item.llm_usage}' "
                    f"for evidence '{item.id}'."
                )

            if item.safety_level not in SUPPORTED_SAFETY_LEVELS:
                raise ValueError(
                    f"Unsupported safety level '{item.safety_level}' "
                    f"for evidence '{item.id}'."
                )

            for severity in item.applicable_system_severities:
                if severity not in SUPPORTED_SEVERITIES:
                    raise ValueError(
                        f"Unsupported severity '{severity}' for evidence '{item.id}'."
                    )


class EvidenceRetriever:
    def __init__(
        self,
        knowledge_base: EvidenceKnowledgeBase | None = None,
    ) -> None:
        self._knowledge_base = (
            knowledge_base if knowledge_base is not None else EvidenceKnowledgeBase()
        )

    def retrieve(
        self,
        recommendation: RecommendationInput,
    ) -> list[EvidenceItem]:
        return [
            item
            for item in self._knowledge_base.items
            if recommendation.severity in item.applicable_system_severities
        ]

    def retrieve_by_usage(
        self,
        recommendation: RecommendationInput,
        allowed_usage: set[str],
    ) -> list[EvidenceItem]:
        return [
            item
            for item in self.retrieve(recommendation)
            if item.llm_usage in allowed_usage
        ]

    def retrieve_by_topics(
        self,
        recommendation: RecommendationInput,
        topics: set[str],
    ) -> list[EvidenceItem]:
        return [item for item in self.retrieve(recommendation) if item.topic in topics]
