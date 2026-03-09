import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class Measurement:
    """Pixel-level spring dimensions from min-area rectangle analysis."""
    width_px: float    # shorter dimension (OD candidate)
    height_px: float   # longer dimension  (height candidate)
    angle: float = 0.0


def measure_spring(roi):
    """Measure spring dimensions from a cropped ROI image.

    Uses Otsu threshold → largest contour → min-area rectangle.
    Returns the two principal dimensions (shorter as width_px,
    longer as height_px).  The pipeline / inspector decides which
    physical property each maps to.

    Returns:
        Measurement or None if the ROI cannot be measured.
    """
    if roi is None or roi.size == 0:
        return None

    h, w = roi.shape[:2]
    if h < 20 or w < 20:
        return None

    try:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            return None

        rect = cv2.minAreaRect(contour)
        _, (w, h), angle = rect
    except cv2.error:
        return None

    # Normalise so width_px is always the shorter side
    if w > h:
        w, h = h, w
        angle += 90

    return Measurement(width_px=w, height_px=h, angle=angle)
