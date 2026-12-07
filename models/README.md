# Model Artifacts

The application uses three model artifacts from the
original facial skin analysis research application.

Binary model files are excluded from version control.

## Model Inventory

| File | Purpose | Size (MiB) |
| --- | --- | --- |
| best.pt | YOLOv8 acne lesion detection | 49.63 |
| best_skintype_skenario3.pth | Hybrid EfficientNet-B0 skin classification | 50.22 |
| face_landmarker.task | MediaPipe facial landmark detection | 3.58 |

## SHA-256 Checksums

### best.pt

    6f79cf69ac4916f74cc5e8159d1f5dc96b9f8d6c68ec111cb89d839a6d7a3acc

### best_skintype_skenario3.pth

    24082123824533730fbea9c13b9869db3783c17629bddf21b2781ae3540f275c

### face_landmarker.task

    64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff


## Setup

Place the authorized model files directly in this
directory before attempting real inference.

Verify their SHA-256 checksums before loading.

Only load model artifacts obtained from trusted sources.

## Model Characteristics

### Acne Detector

- Architecture: YOLOv8.
- Classes: nodules, papules, pustules.

### Skin Classifier

- Architecture: Hybrid EfficientNet-B0.
- Image input: 224 x 224 RGB.
- Texture input: 7 features.
- Parameters: 4,345,759.
- Classes: dry, normal, oily.

### Face Landmarker

- Framework: MediaPipe.
- Purpose: Facial landmarks and ROI extraction.

## Distribution and Limitations

Model weights are not distributed through this repository.

Redistribution rights require review before publication.

The models have passed synthetic execution tests but
are not validated for clinical diagnosis.
