"""CPU-oriented runtime for facial analysis."""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

from .image_types import RGBImage
from .model_paths import AnalysisModelPaths
from .models import SkinClassification

if TYPE_CHECKING:
    from .acne_detector import AcneDetector
    from .skin_classifier import SkinClassifier


logger = logging.getLogger(__name__)


class CPUAnalysisRuntime:
    """Manage inference models using lazy initialization."""

    def __init__(self, paths: AnalysisModelPaths) -> None:
        self._paths = paths
        self._validated = False
        self._acne_detector: AcneDetector | None = None
        self._skin_classifier: SkinClassifier | None = None

    def load(self) -> None:
        """Validate required model artifacts."""

        if self._validated:
            return

        self._paths.validate()
        self._validated = True

    def _ensure_acne_detector(self) -> AcneDetector:
        self.load()

        if self._acne_detector is not None:
            return self._acne_detector

        self._release_skin_classifier()

        from .acne_detector import AcneDetector

        self._acne_detector = AcneDetector(self._paths.acne_model)

        return self._acne_detector

    def _ensure_skin_classifier(self) -> SkinClassifier:
        self.load()

        if self._skin_classifier is not None:
            return self._skin_classifier

        self._release_acne_detector()

        from .skin_classifier import SkinClassifier

        self._skin_classifier = SkinClassifier(
            self._paths.skin_model,
            self._paths.face_landmarker,
        )

        return self._skin_classifier

    def detect_acne(
        self,
        image: RGBImage,
    ) -> tuple[RGBImage, dict[str, int]]:
        """Run acne detection on one RGB image."""

        return self._ensure_acne_detector().detect(image)

    def classify_skin(
        self,
        images: tuple[RGBImage, RGBImage, RGBImage],
    ) -> SkinClassification:
        """Classify skin using three facial views."""

        return self._ensure_skin_classifier().classify(images)

    def _release_acne_detector(self) -> None:
        self._acne_detector = None

    def _release_skin_classifier(self) -> None:
        classifier = self._skin_classifier
        self._skin_classifier = None

        if classifier is not None:
            try:
                classifier.close()
            except Exception:
                logger.exception("Failed to close skin classifier resources.")

    def release(self) -> None:
        """Release active inference resources."""

        self._release_skin_classifier()
        self._release_acne_detector()
        self._validated = False

        gc.collect()
