# System Architecture

## Overview

Face Analyzer Web uses a modular layered architecture
that separates application orchestration, AI inference,
recommendation logic, and web communication.

The core analysis pipeline operates independently of
desktop and web frameworks.

## Architecture Diagram

```mermaid
flowchart TD
    UI["Browser Frontend - Planned"]
    API["FastAPI - Planned"]
    PIPE["AnalysisPipeline"]
    RT["CPUAnalysisRuntime"]
    ACNE["YOLOv8 Acne Detector"]
    SKIN["SkinClassifier"]
    MP["MediaPipe"]
    EFF["Hybrid EfficientNet-B0"]
    REC["RecommendationService"]
    SAFE["SafetyRuleEngine"]
    DATA["Static Recommendation JSON"]
    LLM["Ollama - Planned"]
    EV["EvidenceRetriever"]

    UI --> API
    API --> PIPE
    PIPE --> RT
    PIPE --> REC
    RT --> ACNE
    RT --> SKIN
    SKIN --> MP
    SKIN --> EFF
    REC --> SAFE
    REC --> DATA
    REC -.-> LLM
    LLM -.-> EV
    EV --> EVIDENCE["Medical Evidence JSON"]
```

## Component Responsibilities

| Component | Responsibility |
| --- | --- |
| AnalysisPipeline | Input validation and analysis orchestration |
| AnalysisRuntime | Shared inference interface |
| CPUAnalysisRuntime | Lazy model initialization and resource management |
| AcneDetector | Acne lesion detection |
| SkinClassifier | Facial ROI extraction and skin classification |
| RecommendationService | Static recommendation generation |
| SafetyRuleEngine | Mandatory safety messages and referral decisions |
| EvidenceRetriever | Metadata-based evidence retrieval |

## Analysis Workflow

1. Validate three RGB images.
2. Validate required model artifacts.
3. Classify skin using the facial images.
4. Release the inactive skin classifier when switching models.
5. Execute acne detection on all three views.
6. Aggregate supported lesion counts.
7. Estimate system-defined acne severity.
8. Generate product and lifestyle recommendations.
9. Return a structured AnalysisResult.
10. Release runtime resources through a finally block.

## Model Architecture

### Acne Detection

- YOLOv8 object detection.
- Classes: nodules, papules, pustules.

### Skin Classification

- EfficientNet-B0 image feature extractor.
- Image input: 224 x 224 RGB.
- Texture input: 7 handcrafted features.
- Image embedding: 1280 features.
- Texture embedding: 32 features.
- Combined embedding: 1312 features.
- Output classes: dry, normal, oily.
- Parameters: 4,345,759.

### Facial Landmark Detection

MediaPipe Face Landmarker supports facial landmark
localization and region-of-interest extraction.

## Engineering Decisions

| Decision | Rationale | Trade-off |
| --- | --- | --- |
| Preserve trained models | Reduce migration risk | Existing model limitations remain |
| Separate GUI and inference | Improve testability | Additional interfaces required |
| Lazy sequential model loading | Control memory pressure | First-call latency |
| Static recommendations first | Independent of LLM availability | Less language flexibility |
| Dependency injection | Enable isolated testing | Additional abstractions |
| Local model artifacts | Avoid premature redistribution | Additional setup required |
| Lightweight web stack | Reduce MVP complexity | Fewer built-in frontend abstractions |

## Desktop-to-Web Migration

| Original Component | Migrated Component |
| --- | --- |
| Qt analysis worker | AnalysisPipeline |
| DesktopAnalysisRuntime | CPUAnalysisRuntime |
| Capture data types | image_types.py |
| Original trained models | Preserved local artifacts |
| Static recommendation engine | Refactored recommendation package |
| OpenAI provider | Planned Ollama replacement |
| QML frontend | Planned browser frontend |

User accounts, persistent history, and PDF reports
are outside the initial web MVP scope.

## Known Technical Limitations

- Potential duplicate lesion counts across facial views.
- Explicit CPU device configuration remains pending.
- OpenCV distribution overlap requires review.
- Concurrent request protection is not implemented.
- Peak process memory remains unmeasured.
- Medical evidence traceability requires review.
- Low-confidence prediction handling requires improvement.
- Static recommendations do not dynamically retrieve evidence.
- Full blocked-topic enforcement remains unverified.

The API, frontend, and Ollama integration are planned,
not completed capabilities.

## ADR: Independent Still-Image Landmark Processing

### Context

The original desktop skin classifier used MediaPipe VIDEO
mode for processing multiple facial photographs.

Repeated analysis of identical photographs produced
variable skin classification confidence.

### Decision

Use MediaPipe IMAGE mode for independent still-image
landmark detection in the web application.

Remove video timestamps and temporal tracking state
from the skin classification workflow.

### Evidence

A controlled five-run comparison showed that IMAGE mode
eliminated observed texture feature and probability
variation for the benchmark image set.

The integrated pipeline confidence range decreased
from approximately 0.03089827 to 5.96e-8.

### Consequences

- Improved observed prediction repeatability.
- No dependency on video frame timestamps.
- Existing trained model weights remain unchanged.
- Existing ROI extraction and texture algorithms retained.
- Permanent regression testing protects repeatability.
- Broader model accuracy evaluation remains necessary.
