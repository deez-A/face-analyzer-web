from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypedDict

from .image_types import CaptureView, RGBImage


class AnalysisState(str, Enum):
    EMPTY = "empty"
    ANALYZING = "analyzing"
    READY = "ready"
    ERROR = "error"


class RecommendationSectionView(TypedDict):
    title: str
    items: list[str]
    note: str


@dataclass(frozen=True, slots=True)
class RecommendationResult:
    summary: str
    sections: list[RecommendationSectionView]


@dataclass(frozen=True, slots=True)
class SkinClassification:
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    detected_images: tuple[RGBImage, RGBImage, RGBImage]
    counts: dict[str, int]
    severity: str
    skin: SkinClassification
    initially_selected_view: CaptureView
    product: RecommendationResult
    lifestyle: RecommendationResult
