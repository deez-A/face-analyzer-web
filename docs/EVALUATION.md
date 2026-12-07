# Testing and Evaluation

## Objective

Verify model compatibility, functional behavior,
robustness, and preliminary runtime performance.

This evaluation does not establish clinical accuracy.

## Development Environment

- OS: Windows
- CPU: AMD Ryzen 5 5625U
- RAM: 8 GB
- Python: 3.12.14
- PyTorch: 2.13.0+cpu
- Torchvision: 0.28.0+cpu
- Dependency management: uv

## Model Verification

| Model | Integrity | Loading | Synthetic Execution |
| --- | --- | --- | --- |
| YOLOv8 | Passed | Passed | Passed |
| EfficientNet-B0 | Passed | Passed | Passed |
| MediaPipe | Passed | Passed | Passed |

## Initial Model Performance

| Model | Load Time (s) | First Inference (s) |
| --- | --- | --- |
| YOLOv8 | 0.313 | 4.924 |
| EfficientNet-B0 | 0.502 | 0.080 |
| MediaPipe | 0.445 | 0.015 |

These are single-run measurements using synthetic
inputs and different workloads.

## Runtime Performance

Sequential acne detection with model instance reuse:

| Execution | Elapsed Time (s) |
| --- | --- |
| First call | 9.202 |
| Second call | 0.634 |
| Third call | 0.551 |

- Mean warm-call latency: 0.5925 seconds.
- Total duration: 10.387 seconds.
- First-call to mean warm-call ratio: 15.53.

The first call includes initialization overhead.

These measurements are preliminary and are not
representative production benchmarks.

## Automated Tests

| Test Module | Passed |
| --- | --- |
| test_severity.py | 20 |
| test_inference.py | 19 |
| test_recommendations.py | 35 |
| Total | 74 |

Recorded test execution:

- Passed: 74
- Failed: 0
- Skipped: 0
- Duration: 0.53 seconds

The test pass rate is not equivalent to code
coverage or machine learning prediction accuracy.

## Recommendation Verification

- Evidence records: 16.
- Static recommendation profiles: 15/15.
- Safety decisions: 5/5 severity categories.
- Professional referral messages verified.

## Robustness Verification

- Invalid image collection rejection.
- Invalid image dimensions and pixel types.
- Non-facial image rejection.
- Invalid severity count rejection.
- Resource cleanup after inference failure.
- Correct lesion aggregation.
- Deterministic view selection.

## Pending Evaluation

- Real-image end-to-end inference.
- Desktop-versus-web regression comparison.
- Peak process memory consumption.
- Repeated analysis latency.
- Model accuracy and confidence calibration.
- Recommendation content safety.
- API and frontend integration.
- Ollama output validation and fallback.

## Conclusion

The migrated application has passed initial model
compatibility and functional software verification.

Clinical validity, representative model accuracy,
real-image performance, and production readiness
remain unverified.

## Real-Image Inference Benchmark

A private three-view facial image set was used to evaluate
the complete local inference pipeline.

All images were processed at their original resolution.

The benchmark measures pipeline execution time and
process RSS sampled at 50-millisecond intervals.

### MediaPipe Running Mode Investigation

Repeated inference initially produced variable skin
classification confidence despite identical input images,
unchanged model weights, and evaluation mode being enabled.

Source inspection identified the use of MediaPipe VIDEO
mode for independent still photographs.

A controlled A/B experiment compared VIDEO and IMAGE
running modes using five executions per configuration.

| Metric | VIDEO | IMAGE |
| --- | --- | --- |
| Successful executions | 5/5 | 5/5 |
| Confidence range | 0.04765224 | 0.0 |
| Probability drift | 0.04765224 | 0.0 |
| Texture feature repeatability | Variable | Identical |
| Accepted ROI patches | 12 | 12 |
| Mean classification time | 1.0046 s | 0.8598 s |
| Mean repeated classification time | 0.9370 s | 0.8379 s |

The IMAGE configuration eliminated observed confidence
variation in this experiment.

The measured mean classification latency decreased
by approximately 14.4 percent.

Timing results are preliminary because the experiment
used one image set and a fixed execution order.

### Corrective Implementation

- Changed MediaPipe running mode from VIDEO to IMAGE.
- Replaced detect_for_video() with detect().
- Removed dynamic timestamp and tracking state logic.
- Preserved trained weights and classification architecture.
- Added a permanent repeatability regression test.

### Integrated Regression Benchmark

The complete analysis pipeline was executed three times
before and after the corrective implementation.

| Metric | Before | After |
| --- | --- | --- |
| Successful executions | 3/3 | 3/3 |
| First-request latency | 13.9826 s | 13.3278 s |
| Mean pipeline latency | 7.1648 s | 7.0544 s |
| Mean repeated-request latency | 3.7560 s | 3.9177 s |
| Maximum sampled RSS | 966.95 MiB | 970.05 MiB |
| Confidence range | 0.03089827 | 5.96046448e-8 |
| Lesion count consistency | 100% | 100% |
| Skin label consistency | 100% | 100% |

The corrected confidence range satisfies the
engineering repeatability tolerance of 1e-5.

Observed lesion counts, skin labels, severity categories,
and selected facial views remained unchanged.

The primary benefit is prediction repeatability rather
than statistically established performance improvement.

### Updated Automated Testing

| Test Module | Passed |
| --- | --- |
| test_severity.py | 20 |
| test_inference.py | 19 |
| test_recommendations.py | 35 |
| test_skin_repeatability.py | 1 |
| Total | 75 |

Recorded complete test execution:

- Passed: 75
- Failed: 0
- Skipped: 0
- Duration: 14.42 seconds

### Remaining Limitations

- Evaluation used one private facial image set.
- Clinical accuracy has not been established.
- Direct desktop-to-web regression remains pending.
- Sampled RSS does not establish long-term memory stability.
- Annotated image outputs require web-size optimization.
- Pipeline timing excludes image decoding and transmission.
- Private photographs and benchmark reports are not published.
