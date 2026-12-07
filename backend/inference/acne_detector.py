from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO

from .acne_config import ACNE_CONFIDENCE_THRESHOLD, ACNE_IMAGE_SIZE, ACNE_IOU_THRESHOLD
from .image_types import RGBImage


@dataclass(frozen=True, slots=True)
class AcneDetection:
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class AcneDetectionDetails:
    annotated_image: RGBImage
    counts: dict[str, int]
    detections: tuple[AcneDetection, ...]


class AcneDetector:
    def __init__(self, model_path: Path) -> None:
        self._model = YOLO(str(model_path))

    def detect(self, image_rgb: RGBImage) -> tuple[RGBImage, dict[str, int]]:
        annotated, counts, _ = self._detect(image_rgb, include_details=False)
        return annotated, counts

    def detect_with_details(self, image_rgb: RGBImage) -> AcneDetectionDetails:
        annotated, counts, detections = self._detect(image_rgb, include_details=True)
        return AcneDetectionDetails(annotated, counts, detections)

    def _detect(
        self, image_rgb: RGBImage, include_details: bool
    ) -> tuple[RGBImage, dict[str, int], tuple[AcneDetection, ...]]:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = self._model(
            image_bgr,
            imgsz=ACNE_IMAGE_SIZE,
            conf=ACNE_CONFIDENCE_THRESHOLD,
            iou=ACNE_IOU_THRESHOLD,
            verbose=False,
        )
        result = results[0]

        annotated = image_rgb.copy()
        counts: defaultdict[str, int] = defaultdict(int)
        detections: list[AcneDetection] | None = [] if include_details else None

        if result.boxes is None or len(result.boxes) == 0:
            return annotated, dict(counts), ()

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()

        height, width = annotated.shape[:2]
        font_scale = max(0.55, min(width, height) / 700)
        text_thickness = max(1, int(min(width, height) / 450))
        box_thickness = max(1, int(min(width, height) / 400))

        color_map = {
            "nodules": (255, 0, 0),
            "papules": (255, 180, 0),
            "pustules": (0, 180, 0),
        }

        for box, class_id_value, confidence in zip(boxes, classes, confidences):
            x1, y1, x2, y2 = map(int, box)
            class_id = int(class_id_value)
            name = str(self._model.names[class_id])
            confidence_value = float(confidence)
            counts[name] += 1

            if detections is not None:
                detections.append(
                    AcneDetection(
                        name,
                        confidence_value,
                        (float(x1), float(y1), float(x2), float(y2)),
                    )
                )

            label = f"{class_id}: {confidence_value:.2f}"
            color = color_map.get(name, (255, 0, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
            )
            padding = 4
            label_x1 = x1
            label_y1 = y1 - text_height - baseline - padding * 2
            label_x2 = x1 + text_width + padding * 2
            label_y2 = y1

            if label_y1 < 0:
                label_y1 = y1
                label_y2 = y1 + text_height + baseline + padding * 2

            if label_x2 > width:
                label_x1 = max(0, width - text_width - padding * 2)
                label_x2 = width

            cv2.rectangle(
                annotated, (label_x1, label_y1), (label_x2, label_y2), color, -1
            )
            cv2.putText(
                annotated,
                label,
                (label_x1 + padding, label_y2 - baseline - padding),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                text_thickness,
                cv2.LINE_AA,
            )

        return (
            annotated,
            dict(counts),
            tuple(detections) if detections is not None else (),
        )
