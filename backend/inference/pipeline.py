"""GUI-independent facial analysis orchestration."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..recommendations.schemas import RecommendationInput
from ..recommendations.service import RecommendationService
from .image_types import CaptureView, RGBImage
from .models import AnalysisResult
from .runtime import AnalysisInputError, AnalysisRuntime
from .severity import lesion_severity


class AnalysisPipeline:
    """Coordinate facial inference and recommendation generation."""

    LESION_TYPES = ("papules", "pustules", "nodules")

    def __init__(
        self,
        runtime: AnalysisRuntime,
        recommendations: RecommendationService,
    ) -> None:
        self._runtime = runtime
        self._recommendations = recommendations

    @staticmethod
    def _validate_images(
        images_value: object,
    ) -> tuple[RGBImage, RGBImage, RGBImage]:
        """Validate three RGB facial images."""

        if not isinstance(images_value, (tuple, list)):
            raise AnalysisInputError("Images must be supplied as a tuple or list.")

        if len(images_value) != 3:
            raise AnalysisInputError("Left, front, and right captures are required.")

        view_names = ("left", "front", "right")
        validated = []

        for view, image in zip(view_names, images_value):
            if not isinstance(image, np.ndarray):
                raise AnalysisInputError(f"The {view} capture must be a NumPy array.")

            if image.size == 0:
                raise AnalysisInputError(f"The {view} capture is empty.")

            if image.ndim != 3 or image.shape[2] != 3:
                raise AnalysisInputError(
                    f"The {view} capture must have three RGB channels."
                )

            if image.dtype != np.uint8:
                raise AnalysisInputError(f"The {view} capture must use uint8 pixels.")

            validated.append(np.ascontiguousarray(image))

        return validated[0], validated[1], validated[2]

    def analyze(self, images_value: object) -> AnalysisResult:
        """Execute the complete facial analysis workflow."""

        images = self._validate_images(images_value)

        try:
            self._runtime.load()

            skin = self._runtime.classify_skin(images)

            total_counts: defaultdict[str, int] = defaultdict(int)

            detected_images: list[RGBImage] = []
            lesions_per_image: list[int] = []

            for image in images:
                detected, counts = self._runtime.detect_acne(image)

                detected_images.append(detected)

                view_count = 0

                for name in self.LESION_TYPES:
                    count = int(counts.get(name, 0))

                    if count < 0:
                        raise RuntimeError(f"Invalid negative lesion count: {name}")

                    total_counts[name] += count
                    view_count += count

                lesions_per_image.append(view_count)

            counts = {name: total_counts[name] for name in self.LESION_TYPES}

            severity = lesion_severity(sum(counts.values()))

            recommendation_input = RecommendationInput(
                severity=severity,
                skin_type=skin.label,
                skin_confidence=skin.confidence,
                lesion_counts=counts,
            )

            product = self._recommendations.product(recommendation_input)

            lifestyle = self._recommendations.lifestyle(recommendation_input)

            selected_view = CaptureView(int(np.argmax(lesions_per_image)))

            return AnalysisResult(
                severity=severity,
                skin=skin,
                counts=counts,
                detected_images=(
                    detected_images[0],
                    detected_images[1],
                    detected_images[2],
                ),
                initially_selected_view=selected_view,
                product=product,
                lifestyle=lifestyle,
            )

        finally:
            self._runtime.release()
