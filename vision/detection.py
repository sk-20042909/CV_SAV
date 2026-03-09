from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    """A single detected object in a frame."""
    bbox: tuple            # (x, y, w, h) — top-left corner + size
    confidence: float
    contour: Optional[np.ndarray] = field(default=None, repr=False)
    label: str = "spring"


class ContourDetector:
    """Detect spring-like objects using OpenCV contour analysis.

    Works without any trained model — suitable as a first-pass detector
    on clean inspection backgrounds.
    """

    def __init__(self, settings=None):
        det = settings.get("detection", {}) if settings else {}
        self.min_area = det.get("min_area", 500)
        self.max_area = det.get("max_area", 200000)
        self.blur_kernel = det.get("blur_kernel", 5)

    def detect(self, frame):
        """Find spring-like contours in a BGR frame.

        Returns:
            List of Detection objects, sorted largest-first.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        k = self.blur_kernel
        blurred = cv2.GaussianBlur(gray, (k, k), 0)

        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2,
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            confidence = min(circularity + 0.2, 1.0)

            detections.append(Detection(
                bbox=(x, y, w, h),
                confidence=confidence,
                contour=cnt,
                label="spring",
            ))

        detections.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        return detections


class YoloDetector:
    """Detect springs using an Ultralytics YOLO .pt model.

    Falls back gracefully if the weight file is missing.
    """

    def __init__(self, settings=None):
        det = settings.get("detection", {}) if settings else {}
        self.model_path = det.get("yolo_model", "models/yolo/spring_detector.pt")
        self.min_confidence = det.get("min_confidence", 0.5)
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO  # type: ignore[import-unresolved]
            self.model = YOLO(self.model_path)
            print(f"YOLO model loaded: {self.model_path}")
        except Exception as e:
            print(f"Warning: Could not load YOLO model: {e}")
            self.model = None

    def detect(self, frame):
        if self.model is None:
            return []

        results = self.model(frame, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < self.min_confidence:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                cls_id = int(box.cls[0])
                label = result.names.get(cls_id, "spring")

                detections.append(Detection(
                    bbox=bbox, confidence=conf, label=label,
                ))

        return detections


def create_detector(settings):
    """Factory: return the configured detector, with YOLO→contour fallback."""
    mode = settings.get("detection", {}).get("mode", "contour")

    if mode == "yolo":
        detector = YoloDetector(settings)
        if detector.model is not None:
            return detector
        print("YOLO unavailable — falling back to contour detector.")

    return ContourDetector(settings)
