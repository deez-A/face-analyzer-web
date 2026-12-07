# Face Analyzer Web

An AI-powered facial skin analysis web application combining
computer vision, deep learning, and evidence-grounded
recommendations using local Large Language Models (LLMs).

## Project Status

Under active development - v0.1.0

This project is being developed as part of a seven-day
AI engineering portfolio sprint.

## Background

Face Analyzer Web is an evolution of my Biomedical Engineering
final research project. The original desktop application
integrates computer vision, facial texture analysis,
deep learning, and automated skincare recommendations.

This project aims to transform the existing research prototype
into a modular, accessible, and reproducible web application.

## Project Objectives

- Migrate the desktop application to a web-based platform.
- Preserve the original trained machine learning models.
- Develop a modular REST API using FastAPI.
- Integrate local LLM inference using Ollama.
- Implement evidence-grounded educational recommendations.
- Establish automated testing and reproducible dependencies.
- Deploy a publicly accessible portfolio demonstration.

## Planned Features

- Three-view facial image analysis
- Facial landmark detection
- Skin type classification
- Acne lesion detection
- Acne severity estimation
- Facial texture feature extraction
- Annotated image visualization
- Evidence-grounded recommendations
- Local LLM integration with deterministic fallback
- Responsive web interface

## Technology Stack

| Component | Technology |
|-----------|------------|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python 3.12, FastAPI, Uvicorn |
| Object Detection | YOLOv8 |
| Classification | EfficientNet-B0 |
| Facial Landmarks | MediaPipe |
| Image Processing | OpenCV, NumPy |
| Texture Analysis | GLCM, LBP |
| Large Language Model | Ollama |
| LLM Candidates | DeepSeek-R1 1.5B, TinyLlama |
| Testing | Pytest |
| Dependency Management | uv |
| Version Control | Git, GitHub |
| Planned Deployment | Vercel |

## Project Structure

    face-analyzer-web/
    |-- backend/       # API and AI inference services
    |-- frontend/      # Web application interface
    |-- models/        # Model artifact documentation
    |-- tests/         # Automated testing
    |-- docs/          # Engineering documentation
    |-- scripts/       # Development automation
    |-- .env.example   # Configuration template
    |-- .gitignore
    |-- README.md

## Development Roadmap

- [x] Development environment verification
- [x] Project scaffolding
- [x] Repository initialization
- [x] Environment configuration
- [x] GitHub connectivity
- [ ] Dependency migration
- [ ] Computer vision pipeline refactoring
- [ ] REST API development
- [ ] Ollama integration
- [ ] Frontend development
- [ ] End-to-end integration
- [ ] Testing and evaluation
- [ ] Public deployment
- [ ] Portfolio release

## Engineering Documentation

- [Product Requirements Document](docs/PRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [API Specification](docs/API.md)
- [Model Evaluation](docs/EVALUATION.md)
- [Deployment Guide](docs/DEPLOYMENT.md)

Documentation is currently being developed.

## Installation and Usage

Installation instructions will be provided after the
development environment and inference pipeline have
been validated.

## Privacy and Safety

Facial images are sensitive personal data. The application
is designed to avoid permanent image storage by default.

This application is an educational research prototype.
It is not a clinically validated medical diagnostic tool
and does not replace professional medical advice.

## Author

Disa Fajar Aidha

Biomedical Engineering Graduate

Interests: Artificial Intelligence, Machine Learning,
Computer Vision, and Software Engineering.

GitHub: https://github.com/deez-A

## License

Pending review of research ownership, model licensing,
and third-party dependencies.

## Core Backend Development Status

Face Analyzer Web is a web adaptation of a biomedical
engineering research application that combines computer
vision, deep learning, and structured skincare
recommendations.

### Project Objectives

- Preserve the original trained AI models.
- Migrate desktop inference into a modular web backend.
- Enable CPU-based facial image analysis.
- Provide deterministic educational recommendations.
- Integrate an optional local LLM.
- Deliver a reproducible and testable portfolio project.

### Current Implementation

- YOLOv8 acne lesion detection.
- Hybrid EfficientNet-B0 skin type classification.
- MediaPipe facial landmark detection.
- Three-view analysis orchestration.
- System-defined acne severity estimation.
- Static product and lifestyle recommendations.
- Structured evidence retrieval and safety rules.
- Automated unit and integration tests.

### Verification

| Metric | Result |
| --- | --- |
| Model artifact verification | 3/3 passed |
| Static recommendation profiles | 15/15 passed |
| Automated tests | 75/75 passed |
| Real-image baseline | Passed (single image set) |
| Clinical validation | Not established |

### Local Development

Install the project dependencies:

    uv sync --locked

Run the automated tests:

    uv run python -m pytest tests/ -q

Run code-quality checks:

    uv run ruff check backend tests
    uv run ruff format --check backend tests

Real inference requires the authorized model artifacts
and recommendation JSON resources, which are excluded
from version control.

### Technical Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [Testing and Evaluation](docs/EVALUATION.md)
- [Model Artifacts](models/README.md)

### Limitations

This application is an educational research prototype
and is not a clinical diagnostic device.

Lesion counts may include duplicate detections across
overlapping facial views. Prediction confidence is not
established as a calibrated probability of correctness.

The API, browser frontend, and Ollama integration are
under development.
