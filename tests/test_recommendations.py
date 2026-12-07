"""Tests for recommendation schemas, safety and retrieval."""

from pathlib import Path

import pytest

from backend.recommendations.evidence import (
    EvidenceKnowledgeBase,
    EvidenceRetriever,
)
from backend.recommendations.factory import (
    create_recommendation_service,
)
from backend.recommendations.safety import SafetyRuleEngine
from backend.recommendations.schemas import (
    SUPPORTED_SEVERITIES,
    SUPPORTED_SKIN_TYPES,
    RecommendationInput,
)

DATA_ROOT = Path(__file__).resolve().parents[1] / "backend" / "recommendations" / "data"

REQUIRED_DATA = (
    "medical_evidence.json",
    "product_recommendations.json",
    "lifestyle_recommendations.json",
)

DATA_AVAILABLE = all((DATA_ROOT / name).is_file() for name in REQUIRED_DATA)

requires_data = pytest.mark.skipif(
    not DATA_AVAILABLE,
    reason="Private recommendation resources unavailable.",
)

COUNTS_BY_SEVERITY = {
    "None": 0,
    "Mild": 3,
    "Moderate": 12,
    "Severe": 35,
    "Very Severe": 60,
}


def make_recommendation(
    severity="Moderate",
    skin_type="Normal",
    confidence=0.85,
):
    return RecommendationInput(
        severity=severity,
        skin_type=skin_type,
        skin_confidence=confidence,
        lesion_counts={
            "papules": COUNTS_BY_SEVERITY[severity],
            "pustules": 0,
            "nodules": 0,
        },
    )


def test_recommendation_input():
    recommendation = make_recommendation()

    assert recommendation.total_lesions == 12
    assert recommendation.to_dict()["skin"]["type"] == "Normal"


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        make_recommendation(confidence=confidence)


def test_invalid_skin_type():
    with pytest.raises(ValueError):
        make_recommendation(skin_type="Unsupported")


def test_invalid_severity():
    with pytest.raises(ValueError):
        RecommendationInput(
            severity="Unknown",
            skin_type="Normal",
            skin_confidence=0.85,
            lesion_counts={},
        )


def test_negative_lesion_count():
    with pytest.raises(ValueError):
        RecommendationInput(
            severity="Mild",
            skin_type="Normal",
            skin_confidence=0.85,
            lesion_counts={"papules": -1},
        )


@pytest.mark.parametrize("severity", SUPPORTED_SEVERITIES)
def test_safety_rules(severity):
    recommendation = make_recommendation(severity=severity)

    decision = SafetyRuleEngine().evaluate(recommendation)

    assert decision.must_show_disclaimer

    assert decision.must_refer_doctor == (severity in {"Severe", "Very Severe"})

    assert "prescription dosing" in decision.blocked_topics

    assert "self-prescribed systemic antibiotics" in decision.blocked_topics


@requires_data
def test_evidence_knowledge_base():
    kb = EvidenceKnowledgeBase()

    assert len(kb.items) == 16

    ids = [item.id for item in kb.items]

    assert len(ids) == len(set(ids))


@requires_data
@pytest.mark.parametrize("severity", SUPPORTED_SEVERITIES)
def test_evidence_retrieval(severity):
    retriever = EvidenceRetriever()

    results = retriever.retrieve(make_recommendation(severity=severity))

    assert results

    assert all(severity in item.applicable_system_severities for item in results)


@requires_data
def test_evidence_usage_filter():
    retriever = EvidenceRetriever()

    allowed = {"user_facing"}

    results = retriever.retrieve_by_usage(
        make_recommendation(),
        allowed,
    )

    assert results
    assert all(item.llm_usage in allowed for item in results)


@requires_data
@pytest.mark.parametrize("severity", SUPPORTED_SEVERITIES)
@pytest.mark.parametrize("skin_type", SUPPORTED_SKIN_TYPES)
def test_static_recommendation_profile(severity, skin_type):
    service = create_recommendation_service()

    result = service.product(
        make_recommendation(
            severity=severity,
            skin_type=skin_type,
        )
    )

    assert result.summary.strip()

    assert result.summary != ("No product recommendation is available for this result.")

    assert any(section["title"] != "Safety Notes" for section in result.sections)

    safety = [
        section for section in result.sections if section["title"] == "Safety Notes"
    ]

    assert safety
    assert safety[-1]["note"].strip()


@requires_data
@pytest.mark.parametrize(
    "severity",
    ["Severe", "Very Severe"],
)
def test_professional_referral_in_outputs(severity):
    service = create_recommendation_service()

    recommendation = make_recommendation(severity=severity)

    for result in (
        service.product(recommendation),
        service.lifestyle(recommendation),
    ):
        assert any(
            "dermatologist" in item.lower()
            for section in result.sections
            for item in section["items"]
        )
