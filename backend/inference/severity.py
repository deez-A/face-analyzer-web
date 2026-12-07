"""System-defined acne severity estimation."""

from __future__ import annotations


def lesion_severity(total: int) -> str:
    """Estimate severity from the summed number of detections."""

    if type(total) is not int:
        raise TypeError("Lesion count must be an integer.")

    if total < 0:
        raise ValueError("Lesion count cannot be negative.")

    if total == 0:
        return "None"

    if total <= 5:
        return "Mild"

    if total <= 20:
        return "Moderate"

    if total <= 50:
        return "Severe"

    return "Very Severe"
