"""Verify the Face Analyzer development environment."""

import importlib
import sys
from importlib.metadata import version

PACKAGES = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "pydantic-settings": "pydantic_settings",
    "python-dotenv": "dotenv",
    "python-multipart": "python_multipart",
    "httpx": "httpx",
    "pytest": "pytest",
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
    "mediapipe": "mediapipe",
    "numpy": "numpy",
    "opencv-python": "cv2",
    "opencv-contrib-python": "cv2",
    "pillow": "PIL",
    "scikit-image": "skimage",
    "scipy": "scipy",
}

def main():
    print("=" * 65)
    print("FACE ANALYZER - ENVIRONMENT VERIFICATION")
    print("=" * 65)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")
    print(f"Isolated environment: {sys.prefix != sys.base_prefix}")
    print()

    passed = 0
    failed = 0

    for distribution, module_name in PACKAGES.items():
        try:
            importlib.import_module(module_name)
            installed_version = version(distribution)

            print(f"[PASS] {distribution}: {installed_version}")
            passed += 1

        except Exception as error:
            print(f"[FAIL] {distribution}: {error}")
            failed += 1

    print()
    print("=" * 65)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total : {passed + failed}")
    print("=" * 65)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())