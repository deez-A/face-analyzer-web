from __future__ import annotations

IMG_SIZE = 224
TEXTURE_FEATURE_DIM = 7
INFERENCE_BATCH_SIZE = 4
CLASS_NAMES = ("dry", "normal", "oily")
NORMALIZATION_MEAN = (0.485, 0.456, 0.406)
NORMALIZATION_STD = (0.229, 0.224, 0.225)
TEXTURE_FEATURE_NAMES = (
    "brightness",
    "contrast",
    "sharpness",
    "lbpMean",
    "glcmContrast",
    "glcmHomogeneity",
    "highlightRatio",
)

ROI_INDICES: dict[str, list[int]] = {
    "forehead": [10, 67, 69, 104, 109, 151, 299, 297, 337, 338],
    "nose": [1, 2, 4, 5, 6, 45, 98, 168, 197, 327, 275],
    "left_cheek": [50, 101, 117, 118, 119, 123, 187, 203, 205, 206],
    "right_cheek": [280, 330, 346, 347, 348, 352, 411, 423, 425, 426],
}
