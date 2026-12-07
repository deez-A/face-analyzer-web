from __future__ import annotations

from typing import Protocol

from .image_types import RGBImage
from .models import SkinClassification


class AnalysisInputError(RuntimeError):
    pass


class AnalysisRuntime(Protocol):
    def load(self) -> None: ...

    def detect_acne(self, image: RGBImage) -> tuple[RGBImage, dict[str, int]]: ...

    def classify_skin(
        self, images: tuple[RGBImage, RGBImage, RGBImage]
    ) -> SkinClassification: ...

    def release(self) -> None: ...


# Unavailable Runtime ############


class UnavailableAnalysisRuntime:
    def __init__(self, message: str) -> None:
        self._message = message

    def load(self) -> None:
        raise RuntimeError(self._message)

    def detect_acne(self, image: RGBImage) -> tuple[RGBImage, dict[str, int]]:
        raise RuntimeError(self._message)

    def classify_skin(
        self, images: tuple[RGBImage, RGBImage, RGBImage]
    ) -> SkinClassification:
        raise RuntimeError(self._message)

    def release(self) -> None:
        pass
