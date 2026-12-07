"""Local end-to-end benchmark for Face Analyzer Web."""

from __future__ import annotations

import argparse
import json
import platform
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from PIL import Image, ImageOps

from backend.inference.cpu_runtime import CPUAnalysisRuntime
from backend.inference.model_paths import AnalysisModelPaths
from backend.inference.pipeline import AnalysisPipeline
from backend.recommendations.factory import (
    create_recommendation_service,
)

ROOT = Path(__file__).resolve().parents[1]

MIB = 1024**2

VIEWS = ("left", "front", "right")


class MemoryMonitor:
    """Sample process RSS during an operation."""

    def __init__(self, interval=0.05):
        self.process = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

        self.start_rss = self.process.memory_info().rss
        self.peak_rss = self.start_rss
        self.end_rss = self.start_rss

    def _sample(self):
        rss = self.process.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)

    def _monitor(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True,
        )

        self.thread.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        self._sample()

        self.end_rss = self.process.memory_info().rss

    def to_dict(self):
        return {
            "start_rss_mib": round(self.start_rss / MIB, 2),
            "sampled_peak_rss_mib": round(self.peak_rss / MIB, 2),
            "end_rss_mib": round(self.end_rss / MIB, 2),
            "peak_increase_mib": round(
                (self.peak_rss - self.start_rss) / MIB,
                2,
            ),
            "sampling_interval_seconds": self.interval,
        }


def load_images(case_dir):
    """Decode local facial photographs as RGB arrays."""

    images = []

    for view in VIEWS:
        path = case_dir / f"{view}.jpg"

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as source:
            corrected = ImageOps.exif_transpose(source)

            image = np.array(
                corrected.convert("RGB"),
                dtype=np.uint8,
            )

        image = np.ascontiguousarray(image)

        images.append(image)

        print(f"[PASS] {view}: shape={image.shape}, dtype={image.dtype}")

    return tuple(images)


def main():
    parser = argparse.ArgumentParser(description="Benchmark local facial analysis.")

    parser.add_argument(
        "--case",
        default="case_001",
        choices=["case_001"],
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1.")

    case_dir = ROOT / "local_data" / "baseline" / args.case

    output_dir = ROOT / "local_data" / "baseline" / "results" / args.case

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("FACE ANALYZER WEB - BASELINE BENCHMARK")
    print("=" * 65)

    decode_start = perf_counter()
    images = load_images(case_dir)
    decode_seconds = perf_counter() - decode_start

    model_paths = AnalysisModelPaths.from_directory(ROOT / "models")

    model_paths.validate()

    runtime = CPUAnalysisRuntime(model_paths)

    recommendations = create_recommendation_service()

    pipeline = AnalysisPipeline(
        runtime=runtime,
        recommendations=recommendations,
    )

    records = []

    for index in range(args.runs):
        print(f"\nANALYSIS RUN {index + 1}")

        with MemoryMonitor() as monitor:
            start = perf_counter()

            result = pipeline.analyze(images)

            elapsed = perf_counter() - start

        memory = monitor.to_dict()

        record = {
            "run": index + 1,
            "analysis_seconds": round(elapsed, 4),
            "memory": memory,
            "skin": asdict(result.skin),
            "counts": dict(result.counts),
            "total_detections": sum(result.counts.values()),
            "severity": result.severity,
            "selected_view": (result.initially_selected_view.name),
            "product": asdict(result.product),
            "lifestyle": asdict(result.lifestyle),
        }

        records.append(record)

        print("[PASS] Analysis completed.")
        print("Skin type:", result.skin.label)
        print(
            "Skin confidence:",
            round(result.skin.confidence, 4),
        )
        print("Lesion counts:", result.counts)
        print("Severity:", result.severity)
        print(
            "Selected view:",
            result.initially_selected_view.name,
        )
        print(f"Analysis time: {elapsed:.3f} s")
        print(
            "Peak sampled RSS:",
            memory["sampled_peak_rss_mib"],
            "MiB",
        )

        if index == 0:
            for view, image in zip(
                VIEWS,
                result.detected_images,
            ):
                output_path = output_dir / f"annotated_{view}.png"

                Image.fromarray(image).save(output_path)

            print("[PASS] Annotated images saved locally.")

        del result

    times = [record["analysis_seconds"] for record in records]

    report = {
        "case": args.case,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": psutil.cpu_count(),
            "system_ram_mib": round(
                psutil.virtual_memory().total / MIB,
                2,
            ),
        },
        "image_shapes": [list(image.shape) for image in images],
        "decode_seconds": round(decode_seconds, 4),
        "summary": {
            "runs": len(records),
            "first_analysis_seconds": times[0],
            "mean_analysis_seconds": round(sum(times) / len(times), 4),
            "minimum_analysis_seconds": min(times),
            "maximum_analysis_seconds": max(times),
            "max_sampled_rss_mib": max(
                record["memory"]["sampled_peak_rss_mib"] for record in records
            ),
            "counts_consistent": all(
                record["counts"] == records[0]["counts"] for record in records
            ),
            "skin_labels_consistent": all(
                record["skin"]["label"] == records[0]["skin"]["label"]
                for record in records
            ),
        },
        "runs": records,
    }

    report_path = output_dir / "benchmark.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            report["summary"],
            indent=2,
        )
    )

    print("\n[PASS] Benchmark report saved.")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
