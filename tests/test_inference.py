"""Unit tests for facial analysis orchestration."""

import numpy as np
import pytest

from backend.inference.image_types import CaptureView
from backend.inference.models import (
    RecommendationResult,
    SkinClassification,
)
from backend.inference.pipeline import AnalysisPipeline
from backend.inference.runtime import AnalysisInputError


class FakeRuntime:
    """Return deterministic predictions without trained models."""

    def __init__(self, predictions=None, fail_at=None):
        self.predictions = predictions or [{}, {}, {}]
        self.fail_at = fail_at
        self.calls = []
        self.index = 0
        self.released = False

    def load(self):
        self.calls.append("load")

    def classify_skin(self, images):
        self.calls.append("classify_skin")

        if self.fail_at == "classify_skin":
            raise AnalysisInputError("No face detected.")

        return SkinClassification(
            label="Oily",
            confidence=0.87,
        )

    def detect_acne(self, image):
        self.calls.append("detect_acne")

        if self.fail_at == "detect_acne":
            raise RuntimeError("Detection failed.")

        counts = self.predictions[self.index]
        self.index += 1

        return image.copy(), counts

    def release(self):
        self.calls.append("release")
        self.released = True


class FakeRecommendationService:
    """Record recommendation input and return controlled results."""

    def __init__(self, fail=False):
        self.inputs = []
        self.fail = fail

    def product(self, recommendation):
        self.inputs.append(recommendation)

        if self.fail:
            raise RuntimeError("Recommendation failed.")

        return RecommendationResult(
            summary="Test product recommendation",
            sections=[],
        )

    def lifestyle(self, recommendation):
        self.inputs.append(recommendation)

        return RecommendationResult(
            summary="Test lifestyle recommendation",
            sections=[],
        )


@pytest.fixture
def images():
    return tuple(np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3))


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        "invalid",
        [],
        [None, None],
        [None, None, None, None],
        ["invalid", "invalid", "invalid"],
    ],
)
def test_invalid_image_collection(invalid_input):
    with pytest.raises(AnalysisInputError):
        AnalysisPipeline._validate_images(invalid_input)


@pytest.mark.parametrize(
    "invalid_image",
    [
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
    ],
)
def test_invalid_image_format(images, invalid_image):
    with pytest.raises(AnalysisInputError):
        AnalysisPipeline._validate_images((invalid_image, images[1], images[2]))


def test_valid_images(images):
    result = AnalysisPipeline._validate_images(images)

    assert len(result) == 3
    assert all(image.flags.c_contiguous for image in result)


def test_non_contiguous_images_are_normalized(images):
    image = images[0][:, ::2, :]

    assert not image.flags.c_contiguous

    result = AnalysisPipeline._validate_images((image, images[1], images[2]))

    assert result[0].flags.c_contiguous
    assert np.array_equal(result[0], image)


def test_successful_analysis(images):
    runtime = FakeRuntime(
        predictions=[
            {"papules": 2, "pustules": 1},
            {"papules": 4, "pustules": 2, "nodules": 1},
            {"papules": 1, "nodules": 1},
        ]
    )

    recommendations = FakeRecommendationService()

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=recommendations,
    )

    result = pipeline.analyze(images)

    assert result.counts == {
        "papules": 7,
        "pustules": 3,
        "nodules": 2,
    }

    assert result.severity == "Moderate"
    assert result.skin.label == "Oily"
    assert result.skin.confidence == 0.87
    assert result.initially_selected_view is CaptureView.FRONT
    assert len(result.detected_images) == 3

    assert result.product.summary == "Test product recommendation"
    assert result.lifestyle.summary == "Test lifestyle recommendation"

    assert runtime.calls == [
        "load",
        "classify_skin",
        "detect_acne",
        "detect_acne",
        "detect_acne",
        "release",
    ]

    assert runtime.released

    assert len(recommendations.inputs) == 2

    for recommendation in recommendations.inputs:
        assert recommendation.total_lesions == 12
        assert recommendation.severity == "Moderate"
        assert recommendation.skin_type == "Oily"
        assert recommendation.skin_confidence == 0.87


def test_no_lesions(images):
    runtime = FakeRuntime()

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(),
    )

    result = pipeline.analyze(images)

    assert result.severity == "None"
    assert sum(result.counts.values()) == 0
    assert result.initially_selected_view is CaptureView.LEFT


def test_view_selection_tie(images):
    runtime = FakeRuntime(
        predictions=[
            {"papules": 3},
            {"papules": 3},
            {"papules": 1},
        ]
    )

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(),
    )

    result = pipeline.analyze(images)

    assert result.initially_selected_view is CaptureView.LEFT


def test_cleanup_after_skin_failure(images):
    runtime = FakeRuntime(fail_at="classify_skin")

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(),
    )

    with pytest.raises(AnalysisInputError):
        pipeline.analyze(images)

    assert runtime.released
    assert "detect_acne" not in runtime.calls


def test_cleanup_after_detection_failure(images):
    runtime = FakeRuntime(fail_at="detect_acne")

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(),
    )

    with pytest.raises(RuntimeError, match="Detection failed"):
        pipeline.analyze(images)

    assert runtime.released


def test_cleanup_after_recommendation_failure(images):
    runtime = FakeRuntime()

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(fail=True),
    )

    with pytest.raises(RuntimeError, match="Recommendation failed"):
        pipeline.analyze(images)

    assert runtime.released


def test_negative_detection_count_rejected(images):
    runtime = FakeRuntime(
        predictions=[
            {"papules": -1},
            {},
            {},
        ]
    )

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=FakeRecommendationService(),
    )

    with pytest.raises(RuntimeError, match="negative lesion count"):
        pipeline.analyze(images)

    assert runtime.released
