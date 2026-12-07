"""Shared image types and facial view definitions."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    RGBImage = NDArray[np.uint8]
else:
    RGBImage = Any


class CaptureView(IntEnum):
    LEFT = 0
    FRONT = 1
    RIGHT = 2
