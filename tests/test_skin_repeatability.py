"""Regression test for still-image skin classification repeatability."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

CASE_DIR = ROOT / "local_data" / "baseline" / "case_001"

MODEL_PATH = ROOT / "models" / "best_skintype_skenario3.pth"

LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"

REQUIRED_FILES = (
    MODEL_PATH,
    LANDMARKER_PATH,
    CASE_DIR / "left.jpg",
    CASE_DIR / "front.jpg",
    CASE_DIR / "right.jpg",
)


@pytest.mark.skipif(
    not all(path.is_file() for path in REQUIRED_FILES),
    reason="Private model artifacts or facial images unavailable.",
)
def test_still_image_classification_repeatability():
    from backend.inference.skin_classifier import SkinClassifier
    from scripts.benchmark_inference import load_images

    images = load_images(CASE_DIR)

    classifications = []

    for _ in range(3):
        classifier = SkinClassifier(
            MODEL_PATH,
            LANDMARKER_PATH,
        )

        try:
            assert not classifier._model.training

            result = classifier.classify_with_details(images)

            classifications.append(result)

        finally:
            classifier.close()

    reference = classifications[0]

    assert reference.patches

    reference_signature = [
        (patch.view_index, patch.roi_name) for patch in reference.patches
    ]

    for result in classifications[1:]:
        assert result.classification.label == reference.classification.label

        assert result.classification.confidence == pytest.approx(
            reference.classification.confidence,
            abs=1e-5,
            rel=0,
        )

        np.testing.assert_allclose(
            result.probabilities,
            reference.probabilities,
            atol=1e-5,
            rtol=0,
        )

        signature = [(patch.view_index, patch.roi_name) for patch in result.patches]

        assert signature == reference_signature

        for actual, expected in zip(
            result.patches,
            reference.patches,
            strict=True,
        ):
            np.testing.assert_allclose(
                actual.texture_features,
                expected.texture_features,
                atol=1e-5,
                rtol=0,
            )
