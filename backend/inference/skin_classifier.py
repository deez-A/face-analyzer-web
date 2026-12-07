from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from torchvision import transforms

from .image_types import RGBImage
from .models import SkinClassification
from .runtime import AnalysisInputError
from .skin_config import (
    CLASS_NAMES,
    IMG_SIZE,
    INFERENCE_BATCH_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    ROI_INDICES,
    TEXTURE_FEATURE_DIM,
)
from .skin_model import EfficientNetClassifier, load_skin_model_state


@dataclass(frozen=True, slots=True)
class SkinPatchDetails:
    view_index: int
    roi_name: str
    texture_features: tuple[float, ...]
    probabilities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SkinClassificationDetails:
    classification: SkinClassification
    probabilities: tuple[float, ...]
    patches: tuple[SkinPatchDetails, ...]


# Texture #######################


def texture_analysis(patch_bgr: RGBImage) -> np.ndarray:
    if patch_bgr is None or patch_bgr.size == 0:
        return np.zeros(TEXTURE_FEATURE_DIM, dtype=np.float32)

    patch_bgr = cv2.resize(patch_bgr, (128, 128))
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    brightness = np.mean(gray) / 255.0
    contrast = np.std(gray) / 255.0
    sharpness = np.var(cv2.Laplacian(gray_eq, cv2.CV_64F)) / 1000.0
    lbp_mean = np.mean(local_binary_pattern(gray_eq, P=8, R=1, method="uniform")) / 10.0

    glcm = graycomatrix(
        gray_eq, distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    )
    glcm_contrast = graycoprops(glcm, "contrast")[0, 0] / 1000.0
    glcm_homogeneity = graycoprops(glcm, "homogeneity")[0, 0]

    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    highlight_ratio = np.mean(hsv[:, :, 2] > 220)

    features = np.array(
        [
            brightness,
            contrast,
            sharpness,
            lbp_mean,
            glcm_contrast,
            glcm_homogeneity,
            highlight_ratio,
        ],
        dtype=np.float32,
    )

    return np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)


# Classifier ####################


class SkinClassifier:
    def __init__(self, model_path: Path, face_landmarker_path: Path) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._transform = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
            ]
        )

        self._model = EfficientNetClassifier(
            num_classes=3, texture_dim=TEXTURE_FEATURE_DIM
        ).to(self._device)
        load_skin_model_state(self._model, model_path, self._device)
        self._model.eval()

        base_options = mp.tasks.BaseOptions(model_asset_path=str(face_landmarker_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
        )
        self._face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        )

    def close(self) -> None:
        self._face_landmarker.close()

    def _detect_face(self, image_bgr: np.ndarray):
        if image_bgr is None:
            return None

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb)
        )
        results = self._face_landmarker.detect(mp_image)
        return results.face_landmarks[0] if results.face_landmarks else None

    def _get_landmarks_bgr(self, image_bgr: np.ndarray) -> np.ndarray | None:
        landmarks = self._detect_face(image_bgr)

        if landmarks is None:
            return None

        height, width = image_bgr.shape[:2]
        return np.array(
            [(int(point.x * width), int(point.y * height)) for point in landmarks],
            dtype=np.float32,
        )

    @staticmethod
    def _rotate_image(
        image: np.ndarray, angle: float, center: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(
            (float(center[0]), float(center[1])), float(angle), 1.0
        )
        rotated = cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, matrix

    @staticmethod
    def _transform_landmarks(landmarks: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        ones = np.ones((landmarks.shape[0], 1), dtype=np.float32)
        points = np.hstack([landmarks, ones])
        return matrix.dot(points.T).T.astype(np.float32)

    def _align_face(
        self, image_bgr: np.ndarray, landmarks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        left_eye = np.mean(landmarks[[33, 133, 159, 145]], axis=0)
        right_eye = np.mean(landmarks[[362, 263, 386, 374]], axis=0)
        angle = math.degrees(
            math.atan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
        )
        center = (
            (left_eye[0] + right_eye[0]) / 2.0,
            (left_eye[1] + right_eye[1]) / 2.0,
        )
        aligned, matrix = self._rotate_image(image_bgr, angle, center)
        return aligned, self._transform_landmarks(landmarks, matrix)

    @staticmethod
    def _crop_face(
        image_bgr: np.ndarray,
        landmarks: np.ndarray,
        point_indices: list[int],
        margin_ratio: float = 0.25,
        min_size: int = 40,
    ) -> np.ndarray | None:
        height, width = image_bgr.shape[:2]
        points = landmarks[point_indices]
        x_min, y_min = np.min(points, axis=0)
        x_max, y_max = np.max(points, axis=0)
        margin_x = int((x_max - x_min) * margin_ratio)
        margin_y = int((y_max - y_min) * margin_ratio)
        x_min = int(max(0, x_min - margin_x))
        y_min = int(max(0, y_min - margin_y))
        x_max = int(min(width, x_max + margin_x))
        y_max = int(min(height, y_max + margin_y))
        crop = image_bgr[y_min:y_max, x_min:x_max]

        if crop.size == 0 or crop.shape[0] < min_size or crop.shape[1] < min_size:
            return None

        return cv2.resize(crop, (IMG_SIZE, IMG_SIZE))

    @staticmethod
    def _is_valid_skin_patch(
        patch_bgr: np.ndarray,
        min_mean: float = 35,
        max_mean: float = 210,
        min_std: float = 10,
        max_white_ratio: float = 0.25,
        max_black_ratio: float = 0.30,
    ) -> bool:
        if patch_bgr is None or patch_bgr.size == 0:
            return False

        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        mean_intensity = float(np.mean(gray))
        std_intensity = float(np.std(gray))
        white_ratio = float(np.mean(gray > 240))
        black_ratio = float(np.mean(gray < 20))

        return (
            min_mean <= mean_intensity <= max_mean
            and std_intensity >= min_std
            and white_ratio <= max_white_ratio
            and black_ratio <= max_black_ratio
        )

    def _extract_roi_patches(
        self, image_bgr: np.ndarray, landmarks: np.ndarray
    ) -> list[tuple[str, np.ndarray]]:
        patches: list[tuple[str, np.ndarray]] = []

        for roi_name, indices in ROI_INDICES.items():
            patch = self._crop_face(image_bgr, landmarks, indices)
            if patch is not None and self._is_valid_skin_patch(patch):
                patches.append((roi_name, patch))

        return patches

    @staticmethod
    def _view_name(view_index: int) -> str:
        names = ("left", "front", "right")
        return names[view_index] if 0 <= view_index < len(names) else "capture"

    def _preprocess_skin_image(
        self, image_rgb: RGBImage, view_index: int
    ) -> list[tuple[str, np.ndarray]]:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        view_name = self._view_name(view_index)
        landmarks = self._get_landmarks_bgr(image_bgr)

        if landmarks is None:
            raise AnalysisInputError(
                f"No face was detected in the {view_name} capture. Retake that view and try again."
            )

        aligned, _ = self._align_face(image_bgr, landmarks)
        aligned_landmarks = self._get_landmarks_bgr(aligned)

        if aligned_landmarks is None:
            raise AnalysisInputError(
                f"The face in the {view_name} capture could not be aligned reliably. Retake that view and try again."
            )

        patches = self._extract_roi_patches(aligned, aligned_landmarks)

        if not patches:
            raise AnalysisInputError(
                f"No valid skin regions were found in the {view_name} capture. Improve lighting and retake that view."
            )

        return patches

    def classify(
        self, images: tuple[RGBImage, RGBImage, RGBImage]
    ) -> SkinClassification:
        classification, _, _ = self._classify(images, include_details=False)
        return classification

    def classify_with_details(
        self, images: tuple[RGBImage, RGBImage, RGBImage]
    ) -> SkinClassificationDetails:
        classification, final_probabilities, patch_details = self._classify(
            images, include_details=True
        )
        return SkinClassificationDetails(
            classification=classification,
            probabilities=tuple(float(value) for value in final_probabilities),
            patches=patch_details,
        )

    def _classify(
        self,
        images: tuple[RGBImage, RGBImage, RGBImage],
        include_details: bool,
    ) -> tuple[SkinClassification, np.ndarray, tuple[SkinPatchDetails, ...]]:
        probabilities_per_patch: list[np.ndarray] = []
        patch_details: list[SkinPatchDetails] | None = [] if include_details else None
        prepared_patches: list[tuple[int, str, np.ndarray]] = []

        for view_index, image_rgb in enumerate(images):
            for roi_name, patch_bgr in self._preprocess_skin_image(
                image_rgb, view_index
            ):
                prepared_patches.append((view_index, roi_name, patch_bgr))

        prepared_inputs: list[tuple[int, str, np.ndarray, torch.Tensor]] = []

        for view_index, roi_name, patch_bgr in prepared_patches:
            texture_features = texture_analysis(patch_bgr)
            patch_rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
            image_tensor = self._transform(Image.fromarray(patch_rgb))
            prepared_inputs.append(
                (view_index, roi_name, texture_features, image_tensor)
            )

        with torch.inference_mode():
            for start in range(0, len(prepared_inputs), INFERENCE_BATCH_SIZE):
                batch = prepared_inputs[start : start + INFERENCE_BATCH_SIZE]
                image_batch = torch.stack([item[3] for item in batch]).to(self._device)
                texture_batch = torch.from_numpy(
                    np.stack([item[2] for item in batch])
                ).to(self._device)
                batch_probabilities = (
                    F.softmax(self._model(image_batch, texture_batch), dim=1)
                    .cpu()
                    .numpy()
                )

                for (view_index, roi_name, texture_features, _), probabilities in zip(
                    batch, batch_probabilities, strict=True
                ):
                    if patch_details is not None:
                        patch_details.append(
                            SkinPatchDetails(
                                view_index=view_index,
                                roi_name=roi_name,
                                texture_features=tuple(
                                    float(value) for value in texture_features
                                ),
                                probabilities=tuple(
                                    float(value) for value in probabilities
                                ),
                            )
                        )

                    probabilities_per_patch.append(probabilities)

        if not probabilities_per_patch:
            raise AnalysisInputError(
                "No valid skin regions were available for analysis. Retake the captures and try again."
            )

        final_probabilities = np.mean(probabilities_per_patch, axis=0)

        prediction_index = int(np.argmax(final_probabilities))
        classification = SkinClassification(
            CLASS_NAMES[prediction_index].title(),
            float(final_probabilities[prediction_index]),
        )
        return classification, final_probabilities, tuple(patch_details or ())
