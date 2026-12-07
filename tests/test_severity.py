"""Tests for system-defined acne severity thresholds."""

import pytest

from backend.inference.severity import lesion_severity


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (0, "None"),
        (1, "Mild"),
        (3, "Mild"),
        (5, "Mild"),
        (6, "Moderate"),
        (12, "Moderate"),
        (20, "Moderate"),
        (21, "Severe"),
        (35, "Severe"),
        (50, "Severe"),
        (51, "Very Severe"),
        (100, "Very Severe"),
    ],
)
def test_severity_classification(total, expected):
    assert lesion_severity(total) == expected


@pytest.mark.parametrize("total", [-1, -10, -100])
def test_negative_count_rejected(total):
    with pytest.raises(ValueError):
        lesion_severity(total)


@pytest.mark.parametrize(
    "total",
    [None, "5", 5.5, True, False],
)
def test_invalid_count_type_rejected(total):
    with pytest.raises(TypeError):
        lesion_severity(total)
