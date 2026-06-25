"""Read the student/exam identity QR code from a sheet.

Uses OpenCV's built-in QRCodeDetector so there is no system-level zbar dependency.
The generator encodes a JSON payload {"exam": ..., "student": ...}; this returns it
parsed, tolerating a plain-string payload too.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Identity:
    student_id: Optional[str] = None
    exam_id: Optional[str] = None
    raw: Optional[str] = None


def _decode(image: np.ndarray) -> str:
    """Try to decode a QR, retrying upscaled (the detector is unreliable at small sizes)."""
    detector = cv2.QRCodeDetector()
    for scale in (1, 2, 3):
        img = image if scale == 1 else cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        data, _, _ = detector.detectAndDecode(img)
        if data:
            return data
    return ""


def read_identity(image: np.ndarray) -> Identity:
    """Decode the QR code on a sheet (raw photo or warped page)."""
    data = _decode(image)
    if not data:
        return Identity()

    try:
        payload = json.loads(data)
        return Identity(
            student_id=payload.get("student") or None,
            exam_id=payload.get("exam") or None,
            raw=data,
        )
    except (json.JSONDecodeError, AttributeError):
        # Non-JSON QR -> treat the whole string as the student id.
        return Identity(student_id=data, raw=data)
