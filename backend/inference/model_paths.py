from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AnalysisModelPaths:
    acne_model: Path
    skin_model: Path
    face_landmarker: Path

    @classmethod
    def from_directory(cls, directory: Path) -> AnalysisModelPaths:
        return cls(
            acne_model=directory / "best.pt",
            skin_model=directory / "best_skintype_skenario3.pth",
            face_landmarker=directory / "face_landmarker.task",
        )

    def required_files(self) -> tuple[Path, Path, Path]:
        return self.acne_model, self.skin_model, self.face_landmarker

    def validate(self) -> None:
        missing = [path for path in self.required_files() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Required model file not found: {missing[0]}")
